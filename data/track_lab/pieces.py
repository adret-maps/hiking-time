"""
The hikes cut into ~100 m walking pieces with what the time model needs
around each (TRACK_CONSENSUS_2026-10, phase 2: rests, fatigue, SAC and
surface factors). Reads work/tracks.csv and, when the hike was matched,
work/matched/<id>.npz (match_trails.py). Writes, under work/:

  pieces.csv     per piece: DEM grade, speed, moving hours and DEM descent
                 walked before it, DEM elevation at its end (`elev`), the terrain's
                 own slope at its middle (`hill`, m per m), the OSM way under it (-1: no way holds
                 60 % of it; empty: hike not matched)
  hike_time.csv  per hike: moving time by the lab's rule and by the app's
                 (restSteps / movingTotals port), the span from the first to
                 the last moving step, the recording gaps inside it and
                 those walked through (ends GAP_STOP_M apart)

Pieces are cut exactly as analyze.py cuts grade_speed.csv.

Usage:
    python data/track_lab/pieces.py [--workers 4]
"""

import argparse
import csv
import math
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracklib as tl  # noqa: E402
from analyze import sample_dem  # noqa: E402

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
MATCHED = WORK / "matched"
PIECES = WORK / "pieces.csv"
HIKE_TIME = WORK / "hike_time.csv"

PIECE_M = 100
HILL_STEP_M = 25
WAY_SHARE = 0.6
LAB_GAP_S = 300  # tracklib.moving_mask max_gap_s
GAP_STOP_M = 200
# track.ts: GAP_MS, REST_RADIUS_M, REST_MIN_MS, MOVING_MIN_MPS.
APP_GAP_S = 180
APP_REST_RADIUS_M = 10
APP_REST_MIN_S = 60
APP_MOVING_MIN_MPS = 0.2

PIECE_COLS = ["track_id", "source", "class", "region", "dem_src", "grade", "speed_kmh", "mov_h", "desc_m", "way_id", "elev", "hill"]
HIKE_COLS = ["track_id", "source", "class", "region", "moving_lab_h", "moving_app_h", "span_h", "gaps_h", "max_gap_h", "walked_gaps_h", "matched"]


def app_moving_s(seg):
    """movingTotals over restSteps (track.ts) on raw fixes: no accuracy in
    a GPX, so the rest radius is REST_RADIUS_M (and the slow walks rests.ts
    tells from rests under a poor fix do not arise); no Kalman distances."""
    t, lat, lon = seg[:, 3], seg[:, 0], seg[:, 1]
    n = len(seg)
    run_start = np.concatenate([[True], np.diff(t) > APP_GAP_S])
    rest = np.zeros(n, dtype=bool)
    a = 0
    while a < n:
        j = a + 1
        while j < n and not run_start[j] and tl.haversine_m(lat[a], lon[a], lat[j], lon[j]) <= APP_REST_RADIUS_M:
            j += 1
        if j - 1 > a and t[j - 1] - t[a] >= APP_REST_MIN_S:
            rest[a + 1 : j] = True
            a = j if (j >= n or run_start[j]) else j - 1
        else:
            a += 1
    step = np.where(rest[1:], 0.0, np.diff(tl.cumdist(seg)))
    dt = np.diff(t)
    ok = ~run_start[1:] & (dt > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        moving = ok & (step / np.where(dt > 0, dt, 1) >= APP_MOVING_MIN_MPS)
    return float(dt[moving].sum())


def piece_way(ways, rs_d, lo, hi):
    """The way holding WAY_SHARE of the 20 m points in [lo, hi), else -1."""
    a, b = np.searchsorted(rs_d, lo), np.searchsorted(rs_d, hi)
    w = ways[a:b]
    if w.size == 0:
        return -1
    vals, counts = np.unique(w, return_counts=True)
    k = counts.argmax()
    return int(vals[k]) if vals[k] >= 0 and counts[k] >= WAY_SHARE * w.size else -1


def hill_slope(lat, lon, h=HILL_STEP_M):
    """Slope of the terrain itself (m per m, any direction) at each point:
    central differences on the DEM HILL_STEP_M east, west, north and south.
    With the piece's own grade it gives the cross slope (Wood et al. 2023)."""
    dlat = h / 111320.0
    dlon = h / (111320.0 * np.cos(np.radians(lat)))
    e_n, e_s = sample_dem(lat + dlat, lon), sample_dem(lat - dlat, lon)
    e_e, e_w = sample_dem(lat, lon + dlon), sample_dem(lat, lon - dlon)
    return np.hypot((e_e - e_w) / (2 * h), (e_n - e_s) / (2 * h))


def process(row):
    """Cut one hike (a tracks.csv row) into pieces; returns (hike row, piece rows).

    A failure is printed to stderr and gives (None, []).
    """
    try:
        return _process(row)
    except Exception:
        print(f"{row['track_id']}: {traceback.format_exc(limit=2)}", file=sys.stderr, flush=True)
        return None, []


def _process(row):
    tid = row["track_id"]
    tr = tl.read_gpx(row["file"], row["source"])
    segs = [s[np.isfinite(s[:, 3]) & np.isfinite(s[:, 0])] for s in tr.segments]
    segs = [s[np.argsort(s[:, 3], kind="stable")] for s in segs if len(s) >= 10]
    npz = MATCHED / f"{tid}.npz"
    match = dict(np.load(npz)) if npz.exists() else None
    base = {k: row[k] for k in ("track_id", "source", "class", "region", "dem_src")}

    pieces = []
    mov_before = desc_before = 0.0
    mov_lab = mov_app = 0.0
    moving_t = []  # start and end time of each moving step
    for i, s in enumerate(segs):
        ok, dt, _ = tl.moving_mask(s)
        mov_app += app_moving_s(s)
        cm = np.concatenate([[0.0], np.cumsum(np.where(ok, dt, 0.0))])
        if ok.any():
            idx = np.flatnonzero(ok)
            moving_t += [s[idx[0], 3], s[idx[-1] + 1, 3]]
        d_seg = tl.cumdist(s)
        ways = match.get(f"w{i}") if match else None
        rs_d = match.get(f"d{i}") if match else None
        keep = np.concatenate([ok, [False]]) | np.concatenate([[False], ok])
        idx = np.flatnonzero(keep)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if idx.size else []
        for run in runs:
            if run.size < 5:
                continue
            r = s[run]
            d = d_seg[run] - d_seg[run[0]]
            if d[-1] < PIECE_M:
                continue
            cuts = np.arange(0, d[-1], float(PIECE_M))
            ti = np.interp(cuts, d, r[:, 3])
            mi = np.interp(cuts, d, cm[run])
            ei = sample_dem(np.interp(cuts, d, r[:, 0]), np.interp(cuts, d, r[:, 1]))
            hill = hill_slope(np.interp(cuts + PIECE_M / 2, d, r[:, 0]), np.interp(cuts + PIECE_M / 2, d, r[:, 1]))
            for a in range(len(cuts) - 1):
                dtp = ti[a + 1] - ti[a]
                if dtp <= 0 or not (np.isfinite(ei[a]) and np.isfinite(ei[a + 1])):
                    continue
                de = ei[a + 1] - ei[a]
                if ways is None:
                    way = ""
                else:
                    lo = d_seg[run[0]] + cuts[a]
                    way = piece_way(ways, rs_d, lo, lo + PIECE_M)
                pieces.append({**base, "grade": round(de / PIECE_M, 4), "speed_kmh": round(PIECE_M / dtp * 3.6, 3), "mov_h": round((mov_before + mi[a]) / 3600, 3), "desc_m": round(desc_before, 1), "way_id": way, "elev": round(float(ei[a + 1])), "hill": round(float(hill[a]), 3) if np.isfinite(hill[a]) else ""})
                desc_before += max(0.0, -de)
        mov_before += cm[-1]
        mov_lab += cm[-1]

    # Recording gaps (inside a segment or between two) within the moving
    # span; one whose ends lie GAP_STOP_M apart or more was walked (signal
    # lost), not a stop.
    gaps, walked_gaps = [], []
    if moving_t:
        t0, t1 = min(moving_t), max(moving_t)
        allp = np.vstack(segs)
        allp = allp[np.argsort(allp[:, 3], kind="stable")]
        allp = allp[(allp[:, 3] >= t0) & (allp[:, 3] <= t1)]
        dt = np.diff(allp[:, 3])
        big = np.flatnonzero(dt > LAB_GAP_S)
        apart = tl.haversine_m(allp[big, 0], allp[big, 1], allp[big + 1, 0], allp[big + 1, 1]) >= GAP_STOP_M
        gaps, walked_gaps = dt[big], dt[big][apart]
    hike = {
        **{k: row[k] for k in ("track_id", "source", "class", "region")},
        "moving_lab_h": round(mov_lab / 3600, 4),
        "moving_app_h": round(mov_app / 3600, 4),
        "span_h": round((max(moving_t) - min(moving_t)) / 3600, 4) if moving_t else math.nan,
        "gaps_h": round(float(np.sum(gaps)) / 3600, 4) if len(gaps) else 0.0,
        "max_gap_h": round(float(np.max(gaps)) / 3600, 4) if len(gaps) else 0.0,
        "walked_gaps_h": round(float(np.sum(walked_gaps)) / 3600, 4) if len(walked_gaps) else 0.0,
        "matched": match is not None,
    }
    return hike, pieces


def main():
    """CLI entry point: write pieces.csv and hike_time.csv for every hike, in parallel."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    with (WORK / "tracks.csv").open() as f:
        hikes = [r for r in csv.DictReader(f) if r.get("hike") == "True"]
    print(f"{len(hikes)} hikes", flush=True)
    with PIECES.open("w", newline="") as pf, HIKE_TIME.open("w", newline="") as hf, Pool(args.workers) as pool:
        pw = csv.DictWriter(pf, fieldnames=PIECE_COLS)
        hw = csv.DictWriter(hf, fieldnames=HIKE_COLS)
        pw.writeheader()
        hw.writeheader()
        for i, (hike, pieces) in enumerate(pool.imap_unordered(process, hikes, chunksize=4)):
            if hike:
                hw.writerow(hike)
                pw.writerows(pieces)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(hikes)}", flush=True)


if __name__ == "__main__":
    main()
