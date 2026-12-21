"""Rebuild moving pieces from anonymised GPX. Private outputs stay in work/."""

import argparse
import csv
from multiprocessing import Pool

import numpy as np
import pandas as pd
import tracklib as tl
from analyze import sample_dem
from dwell import moving, runs
from pieces import MATCHED, WORK, piece_way
from time_model_bench import log


def cuts(s):
    """Return original offsets, coordinates and moving seconds at 100 m of moving distance."""
    mask = moving(s)
    d = tl.cumdist(s)
    walk = np.r_[0, np.cumsum(np.diff(d) * mask)]
    if walk[-1] < 100:
        return None
    clock = np.r_[0, np.cumsum(np.diff(s[:, 3]) * mask)]
    at = np.arange(0, walk[-1] + 1e-8, 100)
    return np.column_stack([np.interp(at, walk, v) for v in (d, s[:, 0], s[:, 1], clock)])


def process(row):
    """Cut one track into pieces matched to ways and return the piece rows."""
    tid, path, src = row
    tr = tl.read_gpx(path, src)
    npz = MATCHED / f"{tid}.npz"
    match = dict(np.load(npz)) if npz.exists() else {}
    output = []
    elapsed = 0.0
    for i, seg in enumerate(tr.segments):
        ways = match.get(f"w{i}")
        offsets = match.get(f"d{i}")
        # A map match is indexed on the original segment, not walking distance.
        valid = seg[np.isfinite(seg[:, [0, 1, 3]]).all(axis=1)]
        if len(valid) != len(seg) or (np.diff(seg[:, 3]) < 0).any():
            ways = None
        raw = tl.cumdist(seg) if ways is not None else None
        for s in runs(seg):
            c = cuts(s)
            if c is None:
                continue
            at, lat, lon, t = c.T
            dt = np.diff(t)
            if (dt < 45).mean() > 0.95 and len(dt) > 1000:
                return []
            elev = sample_dem(lat, lon)
            grades = np.diff(elev) / 100
            offset = raw[np.searchsorted(seg[:, 3], s[0, 3])] if ways is not None else 0
            for j in np.flatnonzero(np.isfinite(grades) & (dt > 0)):
                way = (
                    -1
                    if ways is None
                    else piece_way(ways, offsets, offset + at[j], offset + at[j + 1])
                )
                output.append(
                    (
                        tid,
                        round(float(grades[j]), 5),
                        round(360 / float(dt[j]), 5),
                        round(float(elapsed + t[j]) / 3600, 6),
                        int(round(elev[j + 1])),
                        way,
                    )
                )
            elapsed += t[-1]
    return output


def eligible(external):
    """Return the tracks eligible for piece extraction, using the external criteria if set."""
    g = pd.read_csv(WORK / "tracks.csv", dtype=str).drop_duplicates("track_id")
    g = g[g.source.isin(["osm", "dump2013", "hikr"])]
    if external:
        # Prespecified transfer test outside the old >=100 m relief inclusion criterion.
        g = g[
            (g.hike == "False")
            & (g.moving_km.astype(float) >= 3)
            & (g.moving_h.astype(float) >= 0.75)
            & g.v_kmh.astype(float).between(1.5, 6.5)
            & (g.dem_frac.astype(float) >= 0.95)
            & g.dem_range.astype(float).between(50, 100, inclusive="left")
        ]
    else:
        g = g[g.hike == "True"]
    return g


def main():
    """Extract pieces for the eligible tracks in parallel and write the pieces CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    g = eligible(args.external)
    name = "dwell_low" if args.external else "dwell"
    target = WORK / f"{name}.csv"
    tmp = target.with_suffix(".tmp")
    log("Traces", len(g))
    with tmp.open("w") as f, Pool(6) as pool:
        w = csv.writer(f)
        w.writerow(["track_id", "grade", "speed_kmh", "mov_h", "elev", "way_id"])
        jobs = zip(g.track_id, g.file, g.source, strict=True)
        for i, rows in enumerate(pool.imap(process, jobs, chunksize=8), 1):
            w.writerows(rows)
            if i % 2000 == 0:
                log(i)
    tmp.replace(target)


if __name__ == "__main__":
    main()
