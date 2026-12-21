"""Refit the paper's k=5 model locally and score distinct uploaders on a new sample."""

import json

import dwell_study as study
from dwell_prior import estimate
from dwell_score import compare
from time_model_bench import WORK
from validation import DEPTHS


def main():
    study.initialise("score")
    h = study.hikes
    h.loc[h.test == 1, "test"] = 0
    training = h[h.test == 0]
    if min(training.uid.nunique(), study.sample.uid.nunique()) < 10:
        raise ValueError("Need at least ten uploaders in each partition")
    config = study.fit("k5")
    n, sd = estimate(config)
    config.update(
        sd=sd.tolist(),
        prior_uploaders=n,
        training_uploaders=int(training.uid.nunique()),
    )
    out = {"model": config, "all": compare(study.data, study.sample, config)}
    for key, depths in (("first_pair", (0, 1)), ("chronological", DEPTHS)):
        cases = study.groups[key]
        users = [study.sample.at[i, "uid"] for i, _ in cases]
        if len(set(users)) >= 10:
            out[key] = study.summary(users, study.curve(config, cases, depths), depths)
    path = WORK / "refit.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for group, result in out.items():
        if group != "model":
            medians = {k: c["median"] for k, c in result["cells"].items()}
            print(group, result["targets"], "targets, median errors (%)", medians)


if __name__ == "__main__":
    main()
