"""One-feature corrections on top of the development fit. All context is route-derived."""

import json

import dwell_study as st
import numpy as np
import pandas as pd
import time_model_bench as b
from validation import scores


def main():
    """Score the frozen model by way tags and trail grade and write the feature tables."""
    data, h, g = st.load()
    config = json.loads((st.LOCAL / "dwell_grid.json").read_text())["fits"]["k5"]
    model, _ = st.predictor(config)
    base = model(data)
    ways = pd.read_csv(b.WORK / "way_tags.csv").drop_duplicates("way_id").set_index("way_id")
    sac = g.way_id.map(ways.sac_scale).fillna(
        g.way_id.map(ways.cai_scale).map(
            {
                "T": "hiking",
                "E": "mountain_hiking",
                "EE": "demanding_mountain_hiking",
                "EEA": "alpine_hiking",
            }
        )
    )
    surface = g.way_id.map(ways.surface)
    idx = np.repeat(h.index.to_numpy(), h.n)
    train = (h.test == 0).to_numpy()[idx]
    dev = h.test == 1
    time = data["t"]
    total = np.bincount(idx, time)
    prediction = np.bincount(idx, base)
    labels = {
        "difficulty": sac.map(
            {
                "hiking": "T1",
                "mountain_hiking": "T2",
                "demanding_mountain_hiking": "T3",
                "alpine_hiking": "T4plus",
                "demanding_alpine_hiking": "T4plus",
                "difficult_alpine_hiking": "T4plus",
            }
        ),
        "surface": surface.map(
            {
                k: v
                for v, keys in [
                    ("hard", "asphalt concrete paved paving_stones"),
                    ("rock", "rock stone scree bare_rock rocks"),
                    ("natural", "ground dirt grass earth unpaved"),
                    ("gravel", "gravel fine_gravel compacted"),
                ]
                for k in keys.split()
            }
        ),
        "progress": pd.Series(
            np.where(pd.Series(base).groupby(idx).cumsum() - base >= 3, "after3h", "early")
        ),
        "altitude": pd.Series(
            np.where(data["elev"] >= 2500, "high", np.where(data["elev"] >= 1500, "mid", "low"))
        ),
    }
    out = {}
    for name, label in labels.items():
        labels_train = label[train].dropna().unique()
        corrected = base.copy()
        factors = {}
        covered = np.zeros(len(base), bool)
        for key in labels_train:
            mask = label.eq(key).fillna(False).to_numpy(bool)
            fit = mask & train
            u = g.uid[fit].nunique()
            if u < 10:
                continue
            # Normalize each training hike by its own overall pace before pooling.
            factor = float(
                (time[fit] * prediction[idx[fit]] / total[idx[fit]]).sum() / base[fit].sum()
            )
            corrected[mask] *= factor
            covered |= mask
            factors[key] = dict(factor=factor, uploaders=u, pieces=int(fit.sum()))
        corrected = np.bincount(idx, corrected)
        out[name] = dict(factors=factors, coverage=float(covered[dev.to_numpy()[idx]].mean()))
        subset = np.bincount(idx, covered) > 0
        if name == "progress":
            subset = np.bincount(idx, (label == "after3h")) > 0
        if name == "altitude":
            subset = np.bincount(idx, (label == "high")) > 0
        for key, m in [("all", dev), ("subset", dev & subset)]:
            if h.uid[m].nunique() >= 10:
                out[name][key] = scores(
                    h.uid[m],
                    dict(original=prediction[m] / total[m], adjusted=corrected[m] / total[m]),
                )
        b.log(name, factors, out[name].get("subset", {}).get("cells", {}).get("adjusted"))
    st.save("dwell_features", out)


if __name__ == "__main__":
    main()
