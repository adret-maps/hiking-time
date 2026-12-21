"""Inject known pauses in real training trajectories and inspect unlabelled windows."""

import hashlib
import json

import numpy as np
import pandas as pd
import time_model_bench as b
import tracklib as tl
from dwell import moving, runs
from validation import OUTPUT


def audit():
    """Join tracks to uploaders and report how the dwell sample splits by source and uploader."""
    g = pd.read_csv(
        b.WORK / "tracks.csv", usecols=["track_id", "file", "source", "hike"], dtype=str
    )
    u = (
        pd.read_json(b.WORK / "uploaders.jsonl", lines=True, dtype=str)
        .drop_duplicates("hid")
        .set_index("hid")
        .uid
    )
    g["uid"] = g.track_id.map(u)
    g = g[(g.hike == "True") & g.source.isin(["osm", "dump2013", "hikr"]) & g.uid.notna()]
    g = g[g.uid.map(lambda k: int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == 0)]
    rng = np.random.default_rng(42)
    rows = []
    for path in g.groupby("uid").sample(1, random_state=42).sample(250, random_state=42).file:
        choices = [
            s for seg in tl.read_gpx(path).segments for s in runs(seg) if s[-1, 3] - s[0, 3] > 600
        ]
        if not choices:
            continue
        s = max(choices, key=len)
        i = len(s) // 2
        t = s[:, 3]
        mask = moving(s)
        a = np.diff(t)[mask].sum()
        # Known 3 min pause with 5 s fixes and bounded 2 m jitter, returning to the same point.
        pause = np.tile(s[i], (36, 1))
        pause[:, 3] += np.arange(1, 37) * 5
        pause[:-1, :2] += rng.uniform(-2, 2, (35, 2)) / 111195
        z = np.vstack([s[: i + 1], pause, s[i + 1 :]])
        z[i + 37 :, 3] += 180
        m = moving(z)
        added = np.diff(z[:, 3])[m].sum() - a
        rows.append([added, 5 * m[i : i + 36].sum(), 1 - a / (t[-1] - t[0])])
    x = np.array(rows)
    out = dict(
        hikers=len(x),
        median_abs_change_s=float(np.median(abs(x[:, 0]))),
        p90_abs_change_s=float(np.percentile(abs(x[:, 0]), 90)),
        mean_pause_removed_pct=float(100 * (1 - x[:, 1].mean() / 180)),
        median_excluded_pct=float(100 * np.median(x[:, 2])),
    )
    b.log(out)
    OUTPUT.with_name("dwell_audit.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    audit()
