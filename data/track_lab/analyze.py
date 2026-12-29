"""
Score the app's climb and walking-time models against recorded hikes
(TRACK_CONSENSUS_2026-10, phase 2).

Per recording: read it, keep the hikes, tell where its
elevation comes from (barometer, GPS, a DEM, a planned route), and compute
the app's numbers on it next to the reference. Writes, under work/:

  tracks.csv        one row per file: features, class, gains, times
  grade_speed.csv   ~100 m moving pieces of every hike: grade, speed
  report.md         the summary (rebuilt from the two CSVs every run)

Incremental: a file already in tracks.csv is not read again
(--refresh redoes all). Reference climb = baro_reference_gain on tracks
classed `baro`; DEM numbers run the production parameters
(tracklib.dem_gain) plus a step x threshold sweep.

Usage:
    python data/track_lab/analyze.py [--workers 6] [--refresh] [--report-only]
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

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
TRACKS = WORK / "tracks.csv"
GRADES = WORK / "grade_speed.csv"
REPORT = WORK / "report.md"

SWEEP_STEPS = (10, 20, 30, 50)
SWEEP_THRESHOLDS = (0, 1, 2, 3, 5)
BARO_CREATORS = ("etrex 3", "etrex 32", "gpsmap 6", "gpsmap 7", "oregon", "montana", "fenix", "epix", "edge", "instinct", "enduro", "suunto 9", "ambit", "vertical", "coros vertix", "inreach")

_dem = None


def dem():
    """The process-wide Dem sampler, opened on first use."""
    global _dem
    if _dem is None:
        _dem = tl.Dem()
    return _dem


def sample_dem(lat, lon, chunk=1500, srcs=None):
    """DEM under every point, read in runs of consecutive points (a long
    track's bbox would be one huge window). `srcs` collects which DEM
    answered."""
    out = np.empty(len(lat))
    for a in range(0, len(lat), chunk):
        out[a : a + chunk] = dem().sample(lat[a : a + chunk], lon[a : a + chunk])
        if srcs is not None:
            srcs.add(dem().last_src)
    return out


def region_of(lat, lon):
    """The crawl region holding the track's middle point (else "other")."""
    from crawl_osm import REGIONS

    for name, (x0, y0, x1, y1) in REGIONS.items():
        if x0 <= lon <= x1 and y0 <= lat <= y1:
            return name
    return "other"


def rolling_median(x, k):
    """Median filter over a window of 2k+1 samples, the ends padded with the edge value."""
    from scipy.ndimage import median_filter

    return median_filter(x, size=2 * k + 1, mode="nearest")


def classify(f):
    """Where the elevation comes from. Explicit labels first (pressure
    extension, a barometric device), then the signal."""
    c = f["creator"].lower()
    if not f["timed"]:
        return "planned"
    if "komoot" in c and f["zero_frac"] > 0.3:
        return "planned"
    if f["ele_frac"] < 0.9:
        return "none"
    if f["has_pressure_ext"] or any(k in c for k in BARO_CREATORS):
        label = "baro"
    elif f["dem_rms"] < 1.5 and abs(f["offset_med"]) < 3:
        label = "dem"
    elif f["noise_rms"] < 0.6 and f["zero_frac"] < 0.6:
        # Smooth but unlabelled: a barometer, or a DEM other than ours
        # (Garmin Connect corrections, komoot). Not a reference until the
        # labelled set shows how to tell them apart.
        label = "smooth"
    else:
        label = "gps"
    return label


def process(path_and_source):
    """Analyse one (path, source) pair; returns (track row, grade/speed pieces).

    A file that fails to parse yields an error row and no pieces instead of raising.
    """
    path, source = path_and_source
    try:
        return _process(Path(path), source)
    except Exception:
        return {"file": str(path), "source": source, "error": traceback.format_exc(limit=2).replace("\n", " | ")}, []


def _process(path, source):
    tr = tl.read_gpx(path, source)
    row = {"file": str(path), "source": source, "track_id": tr.track_id, "creator": tr.creator, "has_pressure_ext": tr.has_pressure_ext, "legacy_pressure": tr.legacy_pressure}
    segs = [s[np.isfinite(s[:, 3]) & np.isfinite(s[:, 0])] for s in tr.segments]
    segs = [s[np.argsort(s[:, 3], kind="stable")] for s in segs if len(s) >= 10]
    pts = tr.points()
    row["pts"] = len(pts)
    row["timed"] = bool(segs) and sum(len(s) for s in segs) > 0.8 * len(pts)
    if not row["timed"] or len(pts) < 50:
        row["class"] = "planned" if len(pts) >= 50 else "tiny"
        return row, []

    allp = np.vstack(segs)
    dt_all = np.concatenate([np.diff(s[:, 3]) for s in segs])
    row["dt_med"] = float(np.median(dt_all)) if dt_all.size else math.nan
    ele = allp[:, 2]
    row["ele_frac"] = float(np.isfinite(ele).mean())
    de = np.concatenate([np.diff(s[:, 2]) for s in segs])
    de = de[np.isfinite(de)]
    row["zero_frac"] = float((de == 0).mean()) if de.size else 1.0

    # Moving time and distance.
    mov_t = mov_d = tot_t = 0.0
    moving_segs = []
    for s in segs:
        ok, dt, dd = tl.moving_mask(s)
        mov_t += dt[ok].sum()
        mov_d += dd[ok].sum()
        tot_t += dt[(dt > 0) & (dt <= 300)].sum()
        keep = np.concatenate([ok, [False]]) | np.concatenate([[False], ok])
        # Runs of moving points become their own pieces.
        idx = np.flatnonzero(keep)
        if idx.size:
            breaks = np.flatnonzero(np.diff(idx) > 1)
            for run in np.split(idx, breaks + 1):
                if run.size >= 5:
                    moving_segs.append(s[run])
    row["moving_h"] = mov_t / 3600
    row["moving_km"] = mov_d / 1000
    row["elapsed_h"] = tot_t / 3600
    row["v_kmh"] = (mov_d / mov_t * 3.6) if mov_t > 0 else math.nan

    srcs = set()
    d_all = sample_dem(allp[:, 0], allp[:, 1], srcs=srcs)
    row["dem_src"] = srcs.pop() if len(srcs) == 1 else "mixed"
    mid = allp[len(allp) // 2]
    row["region"] = region_of(mid[0], mid[1])
    row["dem_frac"] = float(np.isfinite(d_all).mean())
    row["dem_range"] = float(np.nanmax(d_all) - np.nanmin(d_all)) if np.isfinite(d_all).any() else math.nan
    row["hike"] = bool(row["moving_km"] >= 3 and row["moving_h"] >= 0.75 and 1.5 <= row["v_kmh"] <= 6.5 and row["dem_frac"] >= 0.95 and row["dem_range"] >= 100)

    if row["ele_frac"] >= 0.9:
        both = np.isfinite(ele) & np.isfinite(d_all)
        diff = ele[both] - d_all[both]
        row["offset_med"] = float(np.median(diff)) if diff.size else math.nan
        row["dem_rms"] = float(np.sqrt(np.mean((diff - row["offset_med"]) ** 2))) if diff.size else math.nan
        # Barometric drift is slow: residual after a linear trend in time.
        if diff.size > 10:
            tt = allp[both, 3]
            try:
                coef = np.polyfit(tt - tt[0], diff, 1)
                row["dem_rms_detrended"] = float(np.sqrt(np.mean((diff - np.polyval(coef, tt - tt[0])) ** 2)))
                row["drift_m_per_h"] = float(coef[0] * 3600)
            except (np.linalg.LinAlgError, ValueError):
                pass  # degenerate times (all equal, or non-finite): no drift figure
        k = max(1, int(round(15 / max(row["dt_med"], 0.5))))
        resid = []
        for s in segs:
            e = s[:, 2]
            if np.isfinite(e).all() and len(e) > 2 * k + 1:
                resid.append(e - rolling_median(e, k))
        row["noise_rms"] = float(np.sqrt(np.mean(np.concatenate(resid) ** 2))) if resid else math.nan
    else:
        row.update(offset_med=math.nan, dem_rms=math.nan, noise_rms=math.nan)
    row["class"] = classify(row)
    row["datum"] = "ellipsoid?" if 35 <= row.get("offset_med", 0) <= 60 else ""
    if not row["hike"]:
        return row, []

    # Gains.
    if row["class"] in ("baro", "smooth", "gps", "dem"):
        up, dn = tl.recording_gain(segs)
        row["rec_gain_up"], row["rec_gain_down"] = up, dn
        u, d = tl.hysteresis(ele, 0)
        row["raw_gain_up"] = u
    g = tl.dem_gain(dem(), segs)
    if g:
        row["dem_rec_up"], row["dem_rec_down"] = g
    g = tl.dem_gain(dem(), segs, step_m=tl.PLAN_STEP_M, threshold=tl.TRAIL_NOISE_M, max_points=None, apart_m=0)
    if g:
        row["dem_plan_up"], row["dem_plan_down"] = g
    if row["class"] in ("baro", "smooth"):
        for thr in (1, 2, 3):
            u, d = tl.baro_reference_gain(segs, threshold=thr)
            row[f"baro_ref{thr}_up"], row[f"baro_ref{thr}_down"] = u, d
        for step in SWEEP_STEPS:
            for thr in SWEEP_THRESHOLDS:
                g = tl.dem_gain(dem(), segs, step_m=step, threshold=thr, max_points=None, round_m=False, apart_m=0)
                if g:
                    row[f"sw_{step}_{thr}"] = g[0]

    # Time: the app's moving minutes on the DEM profile of the walked line.
    pred = 0.0
    for s in moving_segs:
        rs = tl.resample(s, tl.RECORD_STEP_M)
        if rs is None or len(rs) < 2:
            continue
        e = tl.fill_gaps(np.round(sample_dem(rs[:, 0], rs[:, 1])))
        if e is None:
            continue
        pred += tl.predicted_minutes(rs[:, 2], e)
    row["pred_min_nofatigue"] = pred
    row["actual_min"] = mov_t / 60
    if pred > 0 and mov_t > 0:
        row["pace_fit_kmh"] = tl.DEFAULT_PACE_KMH * pred / (mov_t / 60)

    # Grade x speed pieces (~100 m of moving walk each).
    pieces = []
    use_baro = row["class"] == "baro"
    for s in moving_segs:
        d = tl.cumdist(s)
        if d[-1] < 100:
            continue
        cuts = np.arange(0, d[-1], 100.0)
        ti = np.interp(cuts, d, s[:, 3])
        if use_baro:
            ei = np.interp(cuts, d, rolling_median(s[:, 2], 5))
            src = "baro"
        else:
            lat = np.interp(cuts, d, s[:, 0])
            lon = np.interp(cuts, d, s[:, 1])
            ei = sample_dem(lat, lon)
            src = "dem"
        for a in range(len(cuts) - 1):
            dt = ti[a + 1] - ti[a]
            if dt <= 0 or not (np.isfinite(ei[a]) and np.isfinite(ei[a + 1])):
                continue
            pieces.append((tr.track_id, source, row["class"], src, round((ei[a + 1] - ei[a]) / 100, 4), round(100 / dt * 3.6, 3)))
    return row, pieces


def inputs():
    """Only the three public sources used in the paper."""
    for src, directory in (("osm", "osm"), ("dump2013", "dump2013/anon"), ("hikr", "hikr/anon")):
        for path in sorted((ROOT / "raw" / directory).glob("*.gpx.gz")):
            yield str(path), src


def load_rows():
    """The rows of tracks.csv without an error (those are retried); empty when the file is absent.
    """
    if not TRACKS.exists():
        return []
    with TRACKS.open() as f:
        # Rows that errored are retried on the next run.
        return [r for r in csv.DictReader(f) if not r.get("error")]


def write_rows(rows):
    """Write rows to tracks.csv with the union of their keys as columns, in first-seen order."""
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with TRACKS.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main():
    """CLI entry point: analyse the files not yet in tracks.csv in parallel, then rebuild the
    report.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    if not args.report_only:
        rows = [] if args.refresh else load_rows()
        done = {r["file"] for r in rows}
        todo = [x for x in inputs() if x[0] not in done]
        if args.refresh and GRADES.exists():
            GRADES.unlink()
        new_grades = not GRADES.exists()
        print(f"{len(todo)} files to analyse ({len(done)} already done)", flush=True)
        with GRADES.open("a", newline="") as gf, Pool(args.workers) as pool:
            gw = csv.writer(gf)
            if new_grades:
                gw.writerow(["track_id", "source", "class", "grade_src", "grade", "speed_kmh"])
            for i, (row, pieces) in enumerate(pool.imap_unordered(process, todo, chunksize=4)):
                rows.append(row)
                gw.writerows(pieces)
                if (i + 1) % 200 == 0:
                    write_rows(rows)
                    print(f"  {i + 1}/{len(todo)}", flush=True)
        write_rows(rows)

    import report

    report.build(TRACKS, GRADES, REPORT)
    print(f"report: {REPORT}")


if __name__ == "__main__":
    main()
