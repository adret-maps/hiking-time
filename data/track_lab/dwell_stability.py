"""Chronological rate stability and composition of the rebuilt sample."""

import json

import dwell_study as st
import numpy as np
import pandas as pd
import time_model_bench as b

if __name__ == "__main__":
    st.initialise("score")
    config = json.loads(st.FROZEN.read_text())
    model, mu = st.predictor(config)
    rates = []
    for _, history in st.cohort:
        path = []
        for n in st.DEPTHS[1:]:
            pool = b.sl(st.data, [st.ranges[j] for j in history[:n]])
            path.append(b.fit_personal(model, pool, mu, prior_sd=np.array(config["sd"])))
        rates.append(path)
    ratios = 100 * np.abs(np.exp(np.diff(np.array(rates), axis=1)) - 1)
    tracks = (
        pd.read_csv(b.WORK / "tracks.csv", usecols=["track_id", "source"])
        .drop_duplicates("track_id")
        .set_index("track_id")
    )
    g = st.hikes.join(tracks, on="track_id")
    out = dict(
        median_change=np.median(ratios, axis=0).tolist(),
        p90_change=np.percentile(ratios, 90, axis=0).tolist(),
        sources=g.groupby("source")
        .agg(hikes=("uid", "size"), uploaders=("uid", "nunique"), pieces=("n", "sum"))
        .to_dict("index"),
    )
    st.save("dwell_stability", out)
    b.log(out)
