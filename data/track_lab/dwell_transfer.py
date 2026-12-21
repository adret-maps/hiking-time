"""One anonymous hike per new OSM uploader. Only release a pooled score at n>=10."""

import csv
import json

import analyze
import dwell_pieces
import dwell_study as st
import numpy as np
import pandas as pd
from dwell_external import DEST
from dwell_score import compare
from time_model_bench import WORK, log


def main():
    """Score the frozen config on the external uploaders' recordings and write the results."""
    config = json.loads(st.FROZEN.read_text())
    known = {json.loads(s)["uid"] for s in (WORK / "uploaders.jsonl").read_text().splitlines()}
    users = []
    pieces = []
    with (DEST / "manifest.csv").open() as f:
        for tid, uid in csv.reader(f):
            if uid in known:
                continue
            path = DEST / f"{tid}.gpx.gz"
            row, _ = analyze.process((path, "osm"))
            if not row.get("hike"):
                continue
            raw = dwell_pieces.process((tid, path, "osm"))
            kept = [p for p in raw if 0 < p[2] <= 8]
            if len(kept) < 30 or len(kept) < 0.95 * len(raw):
                continue
            users.append((uid, len(pieces), len(pieces) + len(kept)))
            pieces.extend(kept)
            known.add(uid)
    if len(users) < 10:
        log("Insufficient independent eligibility for a public cell")
        return
    h = pd.DataFrame(users, columns=["uid", "a", "b"])
    g = pd.DataFrame(pieces, columns=["track", "s", "speed", "time", "elev", "way"])
    d = dict(
        s=g.s.clip(-0.6, 0.6).to_numpy(),
        t=0.1 / g.speed.to_numpy(),
        elev=g.elev.to_numpy(),
        cross=np.zeros(len(g)),
        blk=g.groupby("track").cumcount().to_numpy() // 10,
    )
    out = compare(d, h, config)
    log(out["hikers"], out["cells"]["candidate"])
    st.save("dwell_external", out)


if __name__ == "__main__":
    main()
