"""Fixed-track cleaning sensitivity and direct population fits without target-derived flat speed."""

import json
from multiprocessing import get_context

import numpy as np
import pandas as pd
import time_model_bench as b
from scipy.optimize import least_squares
from validation import OUTPUT, scores

THRESHOLDS = {
    "base": (1.8, 300),
    "slow": (1.2, 300),
    "lower_climb": (1.8, 200),
    "strict": (2.1, 350),
    "no_piece_filter": (0, 0),
}


def keep(speed, grade, horizontal, vertical):
    """Return a mask of pieces at most 8 km/h that pass the horizontal or vertical speed threshold."""
    return (speed <= 8) & ((speed >= horizontal) | (grade.clip(lower=0) * speed * 1000 >= vertical))


def pieces(frame, threshold, ids):
    """Filter the frame by the threshold and return the piece arrays aligned to ids."""
    sub = frame[keep(frame.speed_kmh, frame.grade, *threshold)]
    index = ids.get_indexer(sub.track_id)
    if np.any(index < 0) or np.any(np.diff(index) < 0) or len(np.unique(index)) != len(ids):
        raise ValueError("Track order or coverage mismatch")
    bid = sub.groupby("track_id", sort=False).cumcount().to_numpy() // b.BLOCK
    return dict(
        s=sub.grade.clip(-b.CLIP, b.CLIP).to_numpy(),
        t=0.1 / sub.speed_kmh.to_numpy(),
        elev=sub.elev.to_numpy(),
        cross=0,
        index=index,
        bid=np.cumsum(np.r_[False, (np.diff(index) != 0) | (np.diff(bid) != 0)]),
    )


def fit(task):
    """Fit one (threshold name, rule) task on the training pieces and return its parameters."""
    name, rule = task
    x = pieces(train_frame, THRESHOLDS[name], train_ids)

    # Estimate population flat, climb and descent rates jointly, without the oracle.
    # Work in log rates. Wide limits let additive rules trade flat speed against climb.
    def predict(q, z):
        p = np.array(b.P0)
        p[6:8] = q[3:5]
        if rule == "blend":
            p[0] = q[5]
        return b.blend(p, z["s"], z["elev"], 0, *np.exp(q[:3]), rule)

    q0 = [*np.log([3.7, 500, 950]), 0, 0]
    lo = [*np.log([1, 75, 100]), -1, -0.1]
    hi = [*np.log([10, 10000, 20000]), 3, 0.4]
    if rule == "blend":
        q0.append(4)
        lo.append(1)
        hi.append(15)
    result = least_squares(
        lambda q: b.block_log_resid(predict(q, x), x),
        q0,
        bounds=(lo, hi),
        loss="soft_l1",
        f_scale=0.2,
    )
    if not result.success:
        raise RuntimeError(result.message)
    q = result.x
    rates = np.r_[np.exp(q[:3]), q[3:]].round(5).tolist()
    b.log(name, rule, rates)
    predictions = {
        key: np.bincount(z["index"], predict(q, z)) / np.bincount(z["index"], z["t"])
        for key, z in targets.items()
        if key == "base" or rule == "blend"
    }
    return name, rule, rates, predictions


def main():
    """Fit every threshold and rule, score the test hikes and write the results."""
    global train_frame, train_ids, targets
    data, h = b.load("c0")
    train, test = h[h.test == 0], h[h.test == 1]
    train_ids = pd.Index(train.track_id)
    g = pd.read_csv(
        b.WORK / "pieces.csv", usecols=["track_id", "speed_kmh", "grade", "elev", "mov_h"]
    )
    g = g[g.speed_kmh > 0].sort_values(["track_id", "mov_h"])
    train_frame = g[g.track_id.isin(train_ids)]
    frame = g[g.track_id.isin(test.track_id)]
    targets = {k: pieces(frame, pair, pd.Index(test.track_id)) for k, pair in THRESHOLDS.items()}
    original = b.sl(data, list(zip(test.a, test.b, strict=True)))
    for field in ("s", "t", "elev"):
        np.testing.assert_array_equal(original[field], targets["base"][field])
    jobs = [(k, "blend") for k in targets] + [("base", r) for r in ("sum", "maximum", "din")]
    out = dict(fits={}, retained={}, by_target={}, subgroups={})
    with get_context("fork").Pool(3) as pool:
        runs = pool.map(fit, jobs)
    for name, rule, rates, _ in runs:
        out["fits"][name + "_" + rule] = rates
    for key, z in targets.items():
        out["retained"][key] = dict(
            pieces=len(z["t"]),
            hours=round(float(z["t"].sum()), 1),
            steep_down=int((z["s"] < -0.2).sum()),
            steep_up=int((z["s"] > 0.2).sum()),
        )
        out["by_target"][key] = scores(
            test.uid, {name: pred[key] for name, rule, _, pred in runs if rule == "blend"}
        )
    shapes = {rule: pred["base"] for name, rule, _, pred in runs if name == "base"}
    out["shapes"] = scores(test.uid, shapes)
    for name, mask in {
        **{src: test.src.str.startswith(src + "/") for src in ("osm", "dump2013", "hikr")},
        "high": test.zmax >= 2500,
        "steep": test.up_km >= 100,
    }.items():
        out["subgroups"][name] = scores(test.uid[mask], {k: v[mask] for k, v in shapes.items()})
    OUTPUT.with_name("sensitivity.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
