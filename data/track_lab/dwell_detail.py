"""Preprint diagnostics on the frozen target, plus a separate Italy-DEM refit."""

import json

import dwell_study as st
import numpy as np
import pandas as pd
import time_model_bench as b
from dwell_prior import estimate
from validation import bootstrap, interval, scores

PROGRESS = np.array([0.05, 0.2, 0.4, 0.6, 0.8])


def remaining(pred, real):
    """Predicted minutes to checkpoint, observed/predicted, and ratio on the unwalked suffix."""
    p, t = np.cumsum(pred) * 60, np.cumsum(real) * 60
    j = np.minimum(np.searchsorted(p, PROGRESS * p[-1]), len(p) - 2)
    return np.column_stack((p[j], t[j] / p[j], (p[-1] - p[j]) / (t[-1] - t[j])))


def live(config, h):
    """Score the frozen model on test and non-test hikes with and without previous hikes."""
    model, mu = st.predictor(config)
    result = {}
    for previous in (False, True):
        sets = []
        for test in (False, True):
            subset = h[(h.test == 2) == test]
            cases = (
                st.chronology(subset)["chronological"]
                if previous
                else [(i, []) for i in subset.index]
            )
            users = [h.at[i, "uid"] for i, _ in cases]
            rows = []
            for i, ids in cases:
                x = b.sl(st.data, [st.ranges[i]])
                q = mu
                if previous:
                    pool = b.sl(st.data, [st.ranges[j] for j in ids])
                    q = b.fit_personal(model, pool, mu, prior_sd=np.array(config["sd"]))
                rows.append(remaining(model(x, None, q), x["t"]))
            sets.append(np.array(rows))

        def corrected(rows, k):
            done, pace, base = rows.transpose(2, 0, 1)
            return base * (1 + done / (done + k) * (pace - 1))

        k = min(range(5, 601, 5), key=lambda k: np.abs(corrected(sets[0], k) - 1).mean())
        adj = corrected(sets[1], k)
        result[str(10 if previous else 0)] = dict(
            k=k,
            progress={
                str(int(f * 100)): scores(
                    users, dict(unchanged=sets[1][:, j, 2], updated=adj[:, j])
                )
                for j, f in enumerate(PROGRESS)
            },
        )
    return result


def repeat(d, h):
    """Report day-floor repeatability for the original, forward-only and strict matching rules."""
    out = {}
    for name, args in [
        ("both", {}),
        ("forward", dict(reverse=False)),
        ("strict", dict(reverse=False, tolerance=15, length_tol=0.02)),
    ]:
        n, u, v = b.day_floor(d, h, details=True, **args)
        if len(set(u)) >= 10:
            out[name] = dict(
                routes=n,
                hikers=len(set(u)),
                hikes=len(u),
                median=float(np.median(v)),
                ci=interval(bootstrap(u, v)),
            )
    return out


def transfer(h, d, config):
    """Refit on non-test uploaders' Italy DEM recordings and score the held-out hikes."""
    # Refit on non-test uploaders' Italy DEM recordings only. Exclude all mixed histories.
    train = (h.test != 2) & (h.dem_src == "italy")
    original = st.hikes
    st.hikes = h.assign(test=np.where(train, 0, 2))
    try:
        local = st.fit("k5")
        count, sd = estimate(local)
        local["sd"] = sd.tolist()
    finally:
        st.hikes = original
    test = h[(h.test == 2) & (h.dem_src == "cop30")]
    cases = st.chronology(test)["chronological"]
    users = [test.at[i, "uid"] for i, _ in cases]
    out = dict(
        training=int(train.sum()), uploaders=h.uid[train].nunique(), prior_count=count, config=local
    )
    total = np.add.reduceat(d["t"], h.a)
    ratios = {
        k: np.add.reduceat(st.predictor(c)[0](d), h.a) / total
        for k, c in [("all", config), ("italy", local)]
    }
    out["population"] = scores(test.uid, {k: r[test.index] for k, r in ratios.items()})
    out["history"] = st.summary(users, st.curve(local, cases))
    return out


def diagnostics(h, d, config):
    """Compare the blend against reference formulas on the test hikes, by grade and altitude."""
    test = h.test == 2
    idx = np.repeat(h.index.to_numpy(), h.n)
    keep = test.to_numpy()[idx]
    pred = st.predictor(config)[0](d)
    no_alt = pred / (1 + config["p"][7] * np.maximum(0, d["elev"] - 1500) / 1000)
    times = {"blend": pred, "no_alt": no_alt}
    for key in ("naismith", "tobler93", "rees", "langmuir", "swiss"):
        times[key] = b.BASELINES[key][0](d["s"])
    out = {}
    for key, edges in [
        ("s", [-0.4, -0.3, -0.2, -0.1, -0.03, 0.03, 0.1, 0.2, 0.3, 0.4]),
        ("elev", [500, 1000, 1500, 2000, 2500, 3000]),
    ]:
        group = np.digitize(d[key][keep], edges)
        actual = np.bincount(group, d["t"][keep])
        n = [h.uid.iloc[np.unique(idx[keep][group == j])].nunique() for j in range(len(edges) + 1)]
        if min(n) < 10:
            raise ValueError("Sparse band")
        out[key] = dict(
            edges=edges,
            hikers=n,
            pieces=np.bincount(group).tolist(),
            ratio={
                name: (actual / np.bincount(group, z[keep])).tolist() for name, z in times.items()
            },
        )
    total = np.add.reduceat(d["t"], h.a)
    ratios = {k: np.add.reduceat(z, h.a) / total for k, z in times.items()}
    ratios["din"] = (
        b.din_time(
            0.1 * h.n.to_numpy(),
            np.add.reduceat(np.maximum(0, d["s"]) * 100, h.a),
            np.add.reduceat(np.maximum(0, -d["s"]) * 100, h.a),
        )
        / total
    )
    out["signed"] = {key: float(np.median(r[test])) for key, r in ratios.items()}
    cutoffs = [5, 10, 15, 20, 25, 30, 40, 50, 60]
    out["tails"] = dict(cutoffs=cutoffs, short={}, absolute={})
    for key, r in ratios.items():
        out["tails"]["short"][key] = [float(np.mean(r[test] < 1 - c / 100) * 100) for c in cutoffs]
        out["tails"]["absolute"][key] = [
            float(np.mean(np.abs(r[test] - 1) > c / 100) * 100) for c in cutoffs
        ]
    out["groups"] = {}
    for key in ["source", "dem_src", "region"]:
        out["groups"][key] = {}
        for name, sub in h.groupby(key):
            hold = sub[sub.test == 2]
            if hold.uid.nunique() < 10:
                continue
            i = hold.index
            out["groups"][key][name] = dict(
                hikes=len(sub),
                hikers=sub.uid.nunique(),
                pieces=int(sub.n.sum()),
                result=scores(
                    hold.uid, {k: ratios[k][i] for k in ["blend", "tobler93", "naismith"]}
                ),
            )
    out["pop"] = scores(h.uid[test], {k: r[test] for k, r in ratios.items()})
    out["description"] = {
        name: np.percentile(v, [25, 50, 75]).tolist()
        for name, v in [
            ("km", 0.1 * h.n),
            ("hours", total),
            ("up", np.add.reduceat(np.maximum(0, d["s"]) * 100, h.a)),
        ]
    }
    return out


def cleaning(h, d):
    """Compare ratios under the previous and dwell cleaning on the hikes present in both."""
    old, oh = b.load("c0")
    prior = oh[oh.test == 1].set_index("track_id")
    sample = h[(h.test == 2) & h.track_id.isin(prior.index)]
    cuts = [0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.2, 4.8, 5.4, 6.0, 7.0, 8.001]
    out = dict(hikes=len(sample), hikers=sample.uid.nunique(), edges=cuts)
    for k, data, sub in [("previous", old, prior.loc[sample.track_id]), ("dwell", d, sample)]:
        x = b.sl(data, list(zip(sub.a, sub.b, strict=True)))
        speed = 0.1 / x["t"]
        out[k] = dict(hours=float(x["t"].sum()), pieces=len(speed))
        for band, mask in [("all", speed > 0), ("down", x["s"] < -0.2), ("up", x["s"] > 0.2)]:
            out[k][band] = np.histogram(speed[mask], bins=cuts)[0].tolist()
    return out


def main():
    """Run the detailed dwell analyses and write their results."""
    st.initialise("score")
    config = json.loads(st.FROZEN.read_text())
    meta = (
        pd.read_csv(b.WORK / "tracks.csv", usecols=["track_id", "region", "source", "dem_src"])
        .drop_duplicates("track_id")
        .set_index("track_id")
    )
    h = st.hikes.join(meta, on="track_id")
    d = st.data
    out = diagnostics(h, d, config)
    out["repeat"] = repeat(d, h)
    st.save("dwell_diagnostics", out)
    st.save("dwell_geography", transfer(h, d, config))
    st.save("dwell_progress", live(config, h))
    st.save("dwell_cleaning", cleaning(h, d))


if __name__ == "__main__":
    main()
