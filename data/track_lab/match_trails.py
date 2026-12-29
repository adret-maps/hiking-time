"""
Map-match the hikes to the OSM path network (TRACK_CONSENSUS_2026-10,
phase 2: plan climb on the trail line, SAC / surface time factors).

Per hike in work/tracks.csv: each segment resampled every 20 m and sent to
the local Valhalla (`trace_attributes`, map_snap; Italy graph only, so hikes
abroad fail and are recorded as such). A segment Valhalla cannot snap is
split in halves until the pieces snap or get too short. Writes, under work/:

  matched/<track_id>.npz  per segment: the way id under each 20 m point (-1
                          unmatched) and the matched line (lat, lon), the line
                          a planned route or a trail would follow
  matched.csv             one row per hike: matched share, lengths
  way_tags.csv            the OSM tags the time model reads, per matched way
                          (from Valhalla's own extract, so ids agree)

Incremental: a hike with an npz is not sent again (--refresh redoes all).
The way tags are re-read every run (one osmium pass).

Usage:
    python data/track_lab/match_trails.py [--threads 6] [--refresh]
"""

import argparse
import csv
import json
import re
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracklib as tl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from lib.shell import run_cmd  # noqa: E402

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
MATCHED = WORK / "matched"
SUMMARY = WORK / "matched.csv"
WAY_TAGS = WORK / "way_tags.csv"
VALHALLA_URL = "http://localhost:8003/trace_attributes"
VALHALLA_PBF = tl.REPO / "valhalla" / "italy-latest.osm.pbf"

STEP_M = 20
MAX_POINTS = 4000  # per request, well under Valhalla's max_shape
MIN_SPLIT_POINTS = 50  # 1 km: shorter pieces that fail stay unmatched
TAG_KEYS = ("highway", "sac_scale", "cai_scale", "surface", "via_ferrata_scale", "tracktype")


def decode_polyline6(s):
    """Valhalla's encoded shape (precision 6) -> (lat, lon) array."""
    coords, idx, lat, lon = [], 0, 0, 0
    while idx < len(s):
        for which in (0, 1):
            shift = result = 0
            while True:
                b = ord(s[idx]) - 63
                idx += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if which == 0:
                lat += delta
            else:
                lon += delta
        coords.append((lat / 1e6, lon / 1e6))
    return np.array(coords, dtype=float).reshape(-1, 2)


def trace(latlon):
    """(way id per point, matched line) or None when Valhalla cannot snap."""
    body = {
        "shape": [{"lat": float(a), "lon": float(b)} for a, b in latlon],
        "costing": "pedestrian",
        "costing_options": {"pedestrian": {"max_hiking_difficulty": 6}},
        "shape_match": "map_snap",
        "filters": {"attributes": ["edge.way_id", "matched.edge_index", "matched.type", "shape"], "action": "include"},
        "trace_options": {"search_radius": 50, "gps_accuracy": 15, "breakage_distance": 3000, "interpolation_distance": 10},
    }
    req = urllib.request.Request(VALHALLA_URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.load(r)
    except urllib.error.HTTPError:
        return None
    edges = out.get("edges", [])
    ways = np.full(len(latlon), -1, dtype=np.int64)
    for i, m in enumerate(out.get("matched_points", [])):
        e = m.get("edge_index")
        if m.get("type") != "unmatched" and e is not None and e < len(edges):
            ways[i] = edges[e].get("way_id", -1)
    return ways, decode_polyline6(out.get("shape", ""))


def match_points(latlon):
    """Way ids for every point and the matched line parts, splitting what
    does not snap."""
    if len(latlon) <= MAX_POINTS:
        got = trace(latlon)
        if got is not None:
            return got[0], [got[1]]
        if len(latlon) < 2 * MIN_SPLIT_POINTS:
            return np.full(len(latlon), -1, dtype=np.int64), []
    h = len(latlon) // 2
    w1, p1 = match_points(latlon[:h])
    w2, p2 = match_points(latlon[h:])
    return np.concatenate([w1, w2]), p1 + p2


def match_hike(row):
    """Map-match one hike (a tracks.csv row) and save its way ids.

    Returns the matched.csv row: points, matched share, walked and matched kilometres.
    """
    tid = row["track_id"]
    tr = tl.read_gpx(row["file"], row["source"])
    segs = [s[np.isfinite(s[:, 3]) & np.isfinite(s[:, 0])] for s in tr.segments]
    segs = [s[np.argsort(s[:, 3], kind="stable")] for s in segs if len(s) >= 10]
    arrays, n_pts, n_ok, walked, matched = {}, 0, 0, 0.0, 0.0
    for i, s in enumerate(segs):
        rs = tl.resample(s, STEP_M)
        if rs is None or len(rs) < 2:
            continue
        ways, parts = match_points(rs[:, :2])
        arrays[f"d{i}"] = rs[:, 2]
        arrays[f"w{i}"] = ways
        for k, p in enumerate(parts):
            arrays[f"s{i}_{k}"] = p
            if len(p) >= 2:
                matched += tl.cumdist(np.column_stack([p, np.zeros((len(p), 2))]))[-1]
        n_pts += len(ways)
        n_ok += int((ways >= 0).sum())
        walked += rs[-1, 2]
    # Renamed into place: a killed run leaves no half-written file.
    part = MATCHED / f"{tid}.part"
    with part.open("wb") as f:
        np.savez_compressed(f, **arrays)
    part.replace(MATCHED / f"{tid}.npz")
    return {"track_id": tid, "points": n_pts, "matched_share": round(n_ok / n_pts, 4) if n_pts else 0, "walked_km": round(walked / 1000, 3), "matched_km": round(matched / 1000, 3)}


_UNESCAPE = re.compile(r"%([0-9a-fA-F]+)%")


def _opl_text(s):
    return _UNESCAPE.sub(lambda m: chr(int(m.group(1), 16)), s)


def read_way_tags(way_ids):
    """The time model's tags of the given ways, one osmium pass over the
    extract Valhalla was built from."""
    ids = WORK / "way_ids.txt"
    opl = WORK / "ways.opl"
    ids.write_text("".join(f"w{w}\n" for w in sorted(way_ids)))
    run_cmd(["osmium", "getid", "--overwrite", "-f", "opl", str(VALHALLA_PBF), "-i", str(ids), "-o", str(opl)], capture_stdout=False, capture_stderr=False)
    rows = []
    for line in opl.read_text().splitlines():
        fields = line.split(" ")
        tags = {}
        for f in fields:
            if f.startswith("T") and len(f) > 1:
                for kv in f[1:].split(","):
                    k, _, v = kv.partition("=")
                    tags[_opl_text(k)] = _opl_text(v)
        rows.append({"way_id": fields[0][1:], **{k: tags.get(k, "") for k in TAG_KEYS}})
    with WAY_TAGS.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["way_id", *TAG_KEYS])
        w.writeheader()
        w.writerows(rows)
    ids.unlink()
    opl.unlink()
    return len(rows)


def main():
    """CLI entry point: match the hikes not yet in matched/ against the local Valhalla."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    MATCHED.mkdir(parents=True, exist_ok=True)
    with (WORK / "tracks.csv").open() as f:
        hikes = [r for r in csv.DictReader(f) if r.get("hike") == "True"]
    # The graph is Italy's: hikes wholly on Copernicus (abroad) cannot match.
    hikes = [r for r in hikes if r.get("dem_src") in ("italy", "mixed") or (r.get("dem_src") == "cop30" and r.get("class") == "baro")]
    done = set() if args.refresh else {p.stem for p in MATCHED.glob("*.npz")}
    rows = []
    if SUMMARY.exists() and not args.refresh:
        with SUMMARY.open() as f:
            rows = [r for r in csv.DictReader(f) if r["track_id"] in done]
    # Matched by a run that stopped before the summary: matched again for its row.
    done = {r["track_id"] for r in rows}
    todo = [r for r in hikes if r["track_id"] not in done]
    print(f"{len(todo)} hikes to match ({len(hikes) - len(todo)} already done)", flush=True)
    with ThreadPoolExecutor(args.threads) as pool:
        for i, row in enumerate(pool.map(match_hike, todo)):
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    with SUMMARY.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["track_id", "points", "matched_share", "walked_km", "matched_km"])
        w.writeheader()
        w.writerows(rows)
    way_ids = set()
    for p in MATCHED.glob("*.npz"):
        with np.load(p) as z:
            for k in z.files:
                if k.startswith("w"):
                    way_ids.update(int(x) for x in np.unique(z[k]) if x >= 0)
    print(f"way tags: {read_way_tags(way_ids)} of {len(way_ids)} ways")


if __name__ == "__main__":
    main()
