"""Audit slow pieces against raw GPS displacement on one random c0 test hike per uploader."""

import json
from multiprocessing import get_context

import numpy as np
import pandas as pd
import time_model_bench as b
import tracklib as tl
from validation import OUTPUT


def movement(segments):
    """Reconstruct pieces.py cuts before DEM availability filtering. Return speed and moving fraction."""
    blocks = []
    for seg in segments:
        s = seg[np.isfinite(seg[:, 3]) & np.isfinite(seg[:, 0])]
        if len(s) < 10:
            continue
        s = s[np.argsort(s[:, 3], kind="stable")]
        ok, dt, _ = tl.moving_mask(s)
        moving = np.r_[0, np.cumsum(np.where(ok, dt, 0))]
        distance = tl.cumdist(s)
        idx = np.flatnonzero(np.r_[ok, False] | np.r_[False, ok])
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run) < 5:
                continue
            d = distance[run] - distance[run[0]]
            cuts = np.arange(0, d[-1], 100.0)
            elapsed = np.diff(np.interp(cuts, d, s[run, 3]))
            active = np.diff(np.interp(cuts, d, moving[run]))
            valid = elapsed > 0
            blocks.append(np.column_stack([360 / elapsed[valid], active[valid] / elapsed[valid]]))
    return np.vstack(blocks) if blocks else np.empty((0, 2))


def audit(item):
    """Check a trace against its stored speeds and return its slow-piece counts, or None on mismatch."""
    path, speeds, grades = item
    x = movement(tl.read_gpx(path).segments)
    # Reject the entire trace if any cut is missing, reordered or has a different speed.
    if len(x) != len(speeds) or not np.allclose(x[:, 0], speeds, atol=0.000501, rtol=0):
        return None
    good = (speeds > 0) & (speeds <= 8)
    slow = (speeds < 1.8) & (speeds * grades * 1000 < 300)
    return np.array(
        [
            [mask.sum(), (mask & (x[:, 1] >= 0.9)).sum(), (mask & (x[:, 1] < 0.5)).sum()]
            for mask in (
                good & ~slow,
                good & slow,
                good & slow & (grades < -0.2),
                good & slow & (grades > 0.2),
            )
        ]
    )


def main():
    """Audit one test recording per uploader and write the results."""
    _, h = b.load("c0")
    sample = h[h.test == 1].groupby("uid").sample(1, random_state=42)
    files = (
        pd.read_csv(b.WORK / "tracks.csv", usecols=["track_id", "file"])
        .drop_duplicates("track_id")
        .set_index("track_id")
        .file
    )
    g = pd.read_csv(b.WORK / "pieces.csv", usecols=["track_id", "grade", "speed_kmh"])
    jobs = [
        (files.loc[k], a.speed_kmh.to_numpy(), a.grade.to_numpy())
        for k, a in g[g.track_id.isin(sample.track_id)].groupby("track_id")
    ]
    with get_context("fork").Pool(3) as pool:
        rows = np.stack([r for r in pool.map(audit, jobs) if r is not None])
    out = dict(sample=len(sample), aligned=len(rows), groups={})
    for key, group in zip(
        ("kept", "removed", "removed_steep_down", "removed_steep_up"),
        rows.transpose(1, 0, 2),
        strict=True,
    ):
        hikers = int(np.sum(group[:, 0] > 0))
        if hikers >= 10:
            total, active, stopped = group.sum(axis=0).tolist()
            out["groups"][key] = dict(hikers=hikers, pieces=total, active90=active, below50=stopped)
    OUTPUT.with_name("motion.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
