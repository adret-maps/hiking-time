"""Estimate prior widths from training histories, then compare them on development histories."""

import json
from multiprocessing import get_context

import dwell_study as study
import numpy as np
import time_model_bench as b
from validation import scores


def estimate(config):
    """Estimate per-uploader log rates from training hikes and return their population spread."""
    model, mu = study.predictor(config)
    rates = []
    for _, h in study.hikes[study.hikes.test == 0].groupby("uid"):
        if len(h) < 5:
            continue
        x = b.sl(study.data, [study.ranges[i] for i in h.index])
        if min(np.sum(abs(x["s"]) < 0.03), np.sum(x["s"] > 0.15), np.sum(x["s"] < -0.15)) < 20:
            continue
        rates.append(b.fit_personal(model, x, mu, "unpenalised"))
    # Robust marginal dispersion of per-uploader log rates.
    if len(rates) < 10:
        raise ValueError("Insufficient histories")
    return len(rates), 1.4826 * np.median(abs(rates - np.median(rates, axis=0)), axis=0)


def run(item):
    """Evaluate the curve for one (key, sd) prior setting and return the key with the result."""
    key, sd = item
    return key, study.curve(
        dict(config, sd=sd), study.cohort, mode="unpenalised" if key == "none" else "full"
    )


if __name__ == "__main__":
    study.initialise("develop")
    config = json.loads((study.LOCAL / "dwell_grid.json").read_text())["fits"]["k5"]
    n, learned = estimate(config)
    variants = {
        "original": b.PRIOR_SD,
        "learned": learned,
        "wider": 2 * b.PRIOR_SD,
        "narrower": 0.5 * b.PRIOR_SD,
        "none": b.PRIOR_SD,
    }
    with get_context("fork").Pool(4) as pool:
        results = dict(pool.map(run, variants.items()))
    users = [study.sample.at[i, "uid"] for i, _ in study.cohort]
    out = {"training_uploaders": n, "learned": learned.tolist()}
    for j, k in enumerate(study.DEPTHS):
        out[k] = scores(users, {key: r[:, j] for key, r in results.items()})
        b.log(k, [(key, c["median"], c["p90"]) for key, c in out[k]["cells"].items()])
    study.save("dwell_prior", out)
