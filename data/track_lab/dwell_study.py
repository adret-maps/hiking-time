"""Model selection on development uploaders. Score frozen settings separately."""

import hashlib
import json
from multiprocessing import get_context

import numpy as np
import pandas as pd
import time_model_bench as b
from validation import DEPTHS, OUTPUT, plans, scores

ROOT = b.ROOT.parents[1] / "research/walking-time/data"
# Study analyses use the deposited model by default. Local refits stay private.
LOCAL = OUTPUT.parent
FROZEN = LOCAL / "dwell_model.json"
if not FROZEN.exists():
    FROZEN = ROOT / "dwell_model.json"
GRID = ["k1", "k1.5", "k2", "k3", "k4", "k5", "k8", "max", "free"]


def load(low=False):
    """Load the dwell pieces, hikes and group table; the low-speed set if low is true."""
    g = pd.read_csv(b.WORK / ("dwell_low.csv" if low else "dwell.csv"))
    users = (
        pd.read_json(b.WORK / "uploaders.jsonl", lines=True, dtype=str)
        .drop_duplicates("hid")
        .set_index("hid")
        .uid
    )
    g["uid"] = g.track_id.map(users)
    g = g[g.uid.notna() & (g.speed_kmh > 0)]
    if low:
        seen = pd.read_csv(b.WORK / "pieces.csv", usecols=["track_id"]).track_id.unique()
        g = g[~g.uid.isin(users.reindex(seen).dropna())]
    fast = (g.speed_kmh > 8).groupby(g.track_id).transform("mean")
    g = b.drop_duplicates(g[(fast <= 0.05) & (g.speed_kmh <= 8)].sort_values(["track_id", "mov_h"]))
    g = g[g.groupby("track_id").track_id.transform("size") >= 30].reset_index(drop=True)
    s = g.grade.clip(-0.6, 0.6).to_numpy()
    d = dict(
        s=s,
        t=0.1 / g.speed_kmh.to_numpy(),
        elev=g.elev.to_numpy(),
        cross=np.zeros(len(g)),
        blk=g.groupby("track_id").cumcount().to_numpy() // 10,
    )
    flat = np.abs(s) < 0.03
    g["flat"] = flat
    g["ft"] = flat * d["t"]
    h = (
        g.groupby("track_id", sort=False)
        .agg(uid=("uid", "first"), n=("uid", "size"), nf=("flat", "sum"), ft=("ft", "sum"))
        .reset_index()
    )
    h["b"] = h.n.cumsum()
    h["a"] = h.b - h.n
    h["vf"] = (0.1 * h.nf / h.ft).where(h.nf >= 5)
    split = h.uid.map(lambda k: int(hashlib.md5(k.encode()).hexdigest(), 16) % 6)
    h["test"] = np.where(split % 2 == 1, 2, (split == 0).astype(int))
    if low:
        h["test"] = 2
    b.log("split", h.groupby("test").uid.agg(["size", "nunique"]).to_dict())
    return d, h, g


def chronology(h):
    """Build the hike groups ordered by recording day for each user."""
    # Store only start/end UTC day numbers locally. Use recording times, never file dates.
    from validation import dates

    files = (
        pd.read_csv(b.WORK / "tracks.csv", usecols=["track_id", "file"])
        .drop_duplicates("track_id")
        .set_index("track_id")
        .file
    )
    return plans(h, {i: dates(files.get(t, "")) for i, t in h.track_id.items()})


def fit(key):
    """Fit the model variant named by key and return its config."""
    free = b.BASE + [7]
    fixed = {}
    if key in GRID[:-1]:
        free = free[1:]
        fixed[0] = float(key[1:]) if key != "max" else 5
    elif key == "no_alt":
        free = b.BASE
    elif key == "no_bonus":
        fixed[5] = 0
    elif key == "fit_bonus":
        free = free + [5]
    rule = "maximum" if key == "max" else "blend"
    _, v, p, _, _ = b.fit_population(data, hikes, (free, fixed), rule)
    return dict(rule=rule, p=p.tolist(), vref=v, sd=b.PRIOR_SD.tolist())


def predictor(config):
    """Return the prediction function for a config and its mean log user rates."""
    p = np.array(config["p"])
    mu = np.log([config["vref"], p[1], p[3]])

    def model(x, vf=None, user=mu):
        return b.blend(p, x["s"], x["elev"], 0, *np.exp(user), config["rule"])

    return model, mu


def curve(config, cases, depths=DEPTHS, mode="full"):
    """Return per-case ratios of predicted to recorded time at each history depth."""
    model, mu = predictor(config)
    sd = np.array(config["sd"])
    rows = []
    for i, history in cases:
        x = b.sl(data, [ranges[i]])
        preds = [model(x).sum()]
        for n in depths[1:]:
            pool = b.sl(data, [ranges[j] for j in history[:n]])
            q = b.fit_personal(model, pool, mu, mode, sd)
            preds.append(model(x, None, q).sum())
        rows.append(np.array(preds) / x["t"].sum())
    return np.array(rows)


def diagnostics(config):
    """Return ratio of recorded to predicted time overall and by grade band."""
    z = b.sl(data, [ranges[i] for i in sample.index])
    model, _ = predictor(config)
    pred = model(z)
    starts = np.r_[0, sample.n.cumsum().to_numpy()[:-1]]
    ratio = np.add.reduceat(pred, starts) / np.add.reduceat(z["t"], starts)
    bands = np.digitize(z["s"], [-0.3, -0.2, -0.1, -0.03, 0.03, 0.1, 0.2, 0.3])
    bias = np.bincount(bands, z["t"]) / np.bincount(bands, pred)
    return ratio, bias.round(4).tolist()


def trial(key):
    """Fit one variant and return its config with its curve and diagnostics."""
    config = fit(key)
    r = curve(config, cohort)
    pop, bias = diagnostics(config)
    b.log(key, np.median(abs(r - 1), axis=0).round(4), np.median(abs(pop - 1)))
    return key, config, r, pop, bias


def summary(users, r, depths=DEPTHS):
    """Score per-depth ratios with the shared validation scores."""
    return scores(users, dict(zip(depths, r.T, strict=True)))


def initialise(stage):
    """Load the data for a stage and set the module-level sample, ranges and groups."""
    global data, hikes, pieces, sample, ranges, cohort, groups
    data, hikes, pieces = load(stage == "low")
    sample = hikes[hikes.test == (1 if stage == "develop" else 2)]
    ranges = {i: (a, c) for i, a, c in hikes[["a", "b"]].itertuples()}
    groups = chronology(sample)
    cohort = groups["chronological"]
    b.log("chronological", len(cohort))


def develop():
    """Fit all variants in parallel and write the development grid."""
    with get_context("fork").Pool(4) as pool:
        trials = pool.map(trial, GRID + ["no_alt", "no_bonus", "fit_bonus"])
    users = [sample.at[i, "uid"] for i, _ in cohort]
    out = {
        "fits": {},
        "curves": {},
        "grade": {},
        "population": scores(sample.uid, {k: v for k, _, _, v, _ in trials}),
    }
    for key, c, r, _, bands in trials:
        out["fits"][key] = c
        out["curves"][key] = summary(users, r)
        out["grade"][key] = bands
    for j, n in enumerate(DEPTHS):
        out[f"paired_{n}"] = scores(users, {key: r[:, j] for key, _, r, _, _ in trials})
    save("dwell_grid", out)


def save(name, out):
    """Write out as indented JSON to name.json under work/."""
    (LOCAL / f"{name}.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    initialise("develop")
    develop()
