"""Route-only and diagnostic gradient boosting benchmarks for Draft 3."""

import json

import dwell_study as st
import numpy as np
import pandas as pd
import sklearn
import time_model_bench as b
from sklearn.ensemble import HistGradientBoostingRegressor
from validation import scores


def features(d, h, g):
    """Build per-piece features (grade, height, neighbouring grades, distance) and the piece index."""
    idx = np.repeat(h.index.to_numpy(), h.n)
    s = d["s"]
    x = pd.DataFrame({"grade": s, "height": d["elev"]})
    grouped = x.groupby(idx).grade
    x["before"] = grouped.shift(1)
    x["after"] = grouped.shift(-1)
    x["distance"] = h.n.to_numpy()[idx] * 0.1
    x["position"] = (np.arange(len(s)) - h.a.to_numpy()[idx]) / h.n.to_numpy()[idx]
    for name, sign in [("up", 1), ("down", -1)]:
        dz = np.maximum(0, sign * s) * 100
        x[name] = np.bincount(idx, dz)[idx]
        x[name + "_so_far"] = pd.Series(dz).groupby(idx).cumsum() - dz
    tags = pd.read_csv(b.WORK / "way_tags.csv").drop_duplicates("way_id").set_index("way_id")
    for col in ["sac_scale", "surface", "highway"]:
        x[col] = g.way_id.map(tags[col]).astype("category")
    return x, idx


def main():
    """Fit a boosted correction on top of the frozen model and compare it on the test hikes."""
    d, h, g = st.load()
    config = json.loads(st.FROZEN.read_text())
    model, _ = st.predictor(config)
    x, idx = features(d, h, g)
    train = (h.test != 2).to_numpy()[idx]
    test = h.test == 2
    total = np.bincount(idx, d["t"])
    baseline = np.bincount(idx, model(d)) / total
    out = {"sklearn": sklearn.__version__}
    predictions = {"blend": baseline}
    for key in ["grade", "geometry", "tags", "oracle"]:
        inputs = (
            x[["grade"]]
            if key == "grade"
            else x.select_dtypes("number")
            if key == "geometry"
            else x.copy()
        )
        fit = train.copy()
        if key == "oracle":
            inputs["vf"] = h.vf.to_numpy()[idx]
            fit &= inputs.vf.notna().to_numpy()
        reg = HistGradientBoostingRegressor(
            max_iter=200,
            max_leaf_nodes=31,
            learning_rate=0.07,
            min_samples_leaf=200,
            early_stopping=False,
            random_state=42,
            categorical_features="from_dtype",
        )
        reg.fit(inputs[fit], np.log(d["t"][fit]))
        r = np.bincount(idx, np.exp(reg.predict(inputs))) / total
        scale = float(np.median(1 / r[np.unique(idx[fit])]))
        out[key + "_scale"] = scale
        predictions[key] = r * scale
        b.log(key, scale)
    oracle = predictions.pop("oracle")
    out["population"] = scores(h.uid[test], {name: r[test] for name, r in predictions.items()})
    m = test & h.vf.notna()
    vf = h.vf.fillna(config["vref"]).to_numpy()[idx]
    p = np.array(config["p"])
    z = b.blend(p, d["s"], d["elev"], 0, vf, *b.pop_rates(p, vf, config["vref"]))
    out["oracle"] = scores(
        h.uid[m],
        dict(
            blend=(np.bincount(idx, z) / total)[m],
            trees=oracle[m],
            naismith=(np.bincount(idx, b.naismith_pieces(d["s"])) / total)[m],
            naismith_flat=(np.bincount(idx, b.naismith_pieces(d["s"], vf)) / total)[m],
        ),
    )
    # Compare one common multiplicative correction for both models with identical history.
    cases = st.chronology(h[test])["chronological"]
    users = [h.at[i, "uid"] for i, _ in cases]
    st.data = d
    st.ranges = {i: (a, c) for i, a, c in h[["a", "b"]].itertuples()}
    full = st.curve(config, cases)
    parts = {"blend": model(d)}
    for key in ("naismith", "langmuir", "tobler93", "rees", "swiss"):
        parts[key] = b.BASELINES[key][0](d["s"])
        predictions[key] = np.bincount(idx, parts[key]) / total
    predictions["din"] = (
        b.din_time(
            0.1 * h.n.to_numpy(),
            np.bincount(idx, np.maximum(0, d["s"]) * 100),
            np.bincount(idx, np.maximum(0, -d["s"]) * 100),
        )
        / total
    )
    # Give each published rule the population scale factor the trees receive.
    rules = ("tobler93", "naismith", "langmuir", "rees", "swiss", "din")
    out["rule_scales"] = {
        key: float(np.median(1 / predictions[key][~test])) for key in ("blend", *rules)
    }
    out["scaled_rules"] = scores(
        h.uid[test],
        dict(
            blend=baseline[test],
            **{key: predictions[key][test] * out["rule_scales"][key] for key in rules},
        ),
    )
    out["cancellation"] = {}
    for key, z in parts.items():
        err = z - d["t"]
        up = np.bincount(idx, err * (d["s"] >= 0.03))[test]
        rest = np.bincount(idx, err * (d["s"] < 0.03))[test]
        out["cancellation"][key] = dict(
            opposed_pct=float(100 * np.mean((up > 0) & (rest < 0))),
            separate=float(100 * np.median((abs(up) + abs(rest)) / total[test])),
            combined=float(100 * np.median(abs(up + rest) / total[test])),
        )
    for j, n in enumerate(st.DEPTHS):
        ratios = {
            key: [r[i] * np.median(1 / r[history[:n]]) if n else r[i] for i, history in cases]
            for key, r in predictions.items()
        }
        out[str(n)] = scores(users, dict(personal=full[:, j], **ratios))
    st.save("dwell_boost", out)


if __name__ == "__main__":
    main()
