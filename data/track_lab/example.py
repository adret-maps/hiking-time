"""Estimate a synthetic 6 km outing before and after a slower earlier walk."""

import json

import numpy as np
from dwell_study import ROOT, predictor
from time_model_bench import fit_personal


def route(grades):
    slopes = np.repeat(grades, 10)
    return dict(s=slopes, elev=1200 + np.cumsum(100 * slopes))


def example():
    config = json.loads((ROOT / "dwell_model.json").read_text())
    model, mu = predictor(config)
    target = route([0, 0.12, 0.25, -0.25, -0.12, 0])
    earlier = route([0.01, 0.20, -0.20, -0.01])
    # Each entry is one 100 m piece. Group ten pieces per kilometre.
    earlier["bid"] = np.repeat(np.arange(4), 10)
    earlier["t"] = np.repeat([119, 195, 115, 116], 10) / 3600
    personal = fit_personal(model, earlier, mu, prior_sd=np.array(config["sd"]))
    return model(target).sum() * 60, model(target, user=personal).sum() * 60


if __name__ == "__main__":
    before, after = example()
    print(f"Population estimate {before:.1f} minutes")
    print(f"With one synthetic earlier walk {after:.1f} minutes")
