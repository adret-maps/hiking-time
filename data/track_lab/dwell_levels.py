"""Paired tails for reference rates and the app's steady default on the new target."""

import json

import dwell_study as st
import numpy as np
import time_model_bench as b
from dwell_score import OLD
from validation import interval, scores


def main():
    """Compute test-hike rate ratios for each model level and write them."""
    d, h, _ = st.load()
    h = h[h.test == 2]
    z = b.sl(d, list(zip(h.a, h.b, strict=True)))
    a = np.r_[0, h.n.cumsum().to_numpy()[:-1]]
    times = np.add.reduceat(z["t"], a)
    rates = {
        key: np.add.reduceat(st.predictor(c)[0](z), a) / times
        for key, c in [("previous", OLD), ("candidate", json.loads(st.FROZEN.read_text()))]
    }
    users, idx = np.unique(h.uid, return_inverse=True)
    counts = np.bincount(idx)
    rng = np.random.default_rng(12)
    draws = rng.integers(len(users), size=(1000, len(users)))
    out = {}
    for key, k in [("fit", 1), ("steady", 1.09)]:
        out[key] = scores(h.uid, {name: r * k for name, r in rates.items()})
        diff = 100 * ((rates["candidate"] * k < 0.8).astype(float) - (rates["previous"] * k < 0.8))
        impact = np.bincount(idx, diff)
        out[key].update(
            under20_delta=float(diff.mean()),
            ci=interval(impact[draws].sum(1) / counts[draws].sum(1)),
        )
        b.log(key, out[key])
    st.save("dwell_levels", out)


if __name__ == "__main__":
    main()
