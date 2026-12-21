"""Score frozen estimates. All methods use identical target moving times and route pieces."""

import argparse
import json

import dwell_study as st
import numpy as np
import time_model_bench as b
from validation import DEPTHS, scores

OLD = dict(
    rule="blend",
    p=[4.898, 472.844, 0.21, 959.903, -0.208, 0.07, -0.526, 0.078, 0, 0, -0.05, 0.05],
    sd=b.PRIOR_SD.tolist(),
    vref=3.707,
)


def compare(d, h, config):
    """Return per-hike ratios of predicted to recorded time for the candidate and previous models."""
    z = b.sl(d, list(zip(h.a, h.b, strict=True)))
    starts = np.r_[0, (h.b - h.a).cumsum().to_numpy()[:-1]]
    times = np.add.reduceat(z["t"], starts)
    ratios = {}
    for key, c in [("candidate", config), ("previous", OLD)]:
        model, _ = st.predictor(c)
        ratios[key] = np.add.reduceat(model(z), starts) / times
    for key in ["naismith", "langmuir", "tobler93", "rees", "swiss", "din_hike"]:
        total = b.BASELINES[key][1]
        ratios[key] = [total(d["s"][a:e]) for a, e in zip(h.a, h.b, strict=True)] / times
    return scores(h.uid, ratios)


def histories(config):
    """Score the history groups (first pair, one previous, chronological) for a config."""
    out = {}
    for key in ("first_pair", "one_previous", "chronological"):
        cases = st.groups[key]
        depths = DEPTHS if key == "chronological" else (0, 1)
        users = [st.sample.at[i, "uid"] for i, _ in cases]
        r = st.curve(config, cases, depths)
        out[key] = st.summary(users, r, depths)
        if key != "chronological":
            continue
        old = st.curve(OLD, cases)
        scalar = st.curve(config, cases, mode="scalar")
        original = st.curve(dict(config, sd=b.PRIOR_SD.tolist()), cases)
        for j, n in enumerate(depths):
            out["paired_" + str(n)] = scores(
                users,
                dict(
                    candidate=r[:, j],
                    previous=old[:, j],
                    scalar=scalar[:, j],
                    original_sd=original[:, j],
                ),
            )
    return out


def matched(config):
    """Compare models on histories that survive both cleaning protocols."""
    # Compare changing the training target too, on histories surviving both cleaning protocols.
    old, oh = b.load("c1")
    index = oh[oh.test == 1].set_index("track_id")
    ranges = {
        i: (index.at[t, "a"], index.at[t, "b"])
        for i, t in st.sample.track_id.items()
        if t in index.index
    }
    cases = st.chronology(st.sample.loc[list(ranges)])["chronological"]
    users = [st.sample.at[i, "uid"] for i, _ in cases]
    r = st.curve(config, cases)
    model, mu = st.predictor(OLD)
    rows = []
    for target, history in cases:
        x = b.sl(st.data, [st.ranges[target]])
        preds = [model(x).sum()]
        for n in DEPTHS[1:]:
            pool = b.sl(old, [ranges[i] for i in history[:n]])
            q = b.fit_personal(model, pool, mu)
            preds.append(model(x, None, q).sum())
        rows.append(np.array(preds) / x["t"].sum())
    return {
        n: scores(users, dict(candidate=r[:, j], previous_c1=np.array(rows)[:, j]))
        for j, n in enumerate(DEPTHS)
    }


def main():
    """Score the frozen config on the chosen sample and write the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--low", action="store_true")
    args = parser.parse_args()
    config = json.loads(st.FROZEN.read_text())
    st.initialise("low" if args.low else "score")
    out = {"all": compare(st.data, st.sample, config)}
    b.log(out["all"]["cells"]["candidate"])
    if not args.low:
        _, out["grade"] = st.diagnostics(config)
        for name, flag in [
            ("high", st.pieces.elev >= 2500),
            ("steep_down", st.pieces.grade < -0.2),
        ]:
            ids = st.pieces[flag].groupby("track_id").size()
            out[name] = compare(
                st.data, st.sample[st.sample.track_id.isin(ids[ids >= 10].index)], config
            )
        out.update(histories(config))
        out["matched"] = matched(config)
    st.save("dwell_low" if args.low else "dwell_test", out)


if __name__ == "__main__":
    main()
