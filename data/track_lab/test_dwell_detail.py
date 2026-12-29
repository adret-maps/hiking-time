"""Regression checks on the manuscript aggregates and live-update checkpoints."""

import json

import numpy as np
from dwell_detail import remaining
from dwell_study import ROOT


def read(key):
    return json.loads((ROOT / f"dwell_{key}.json").read_text())


def test_remaining_uses_predicted_progress_and_excludes_prefix():
    # A slow opening piece must affect the correction, not the unwalked time.
    p = np.ones(10) / 60
    t = p.copy()
    t[0] *= 3
    r = remaining(p, t)
    np.testing.assert_allclose(r[0], [1, 3, 1])
    np.testing.assert_allclose(r[-1], [8, 1.25, 1])
    assert np.isfinite(remaining(p[:2], t[:2])).all()


def test_independent_recomputations_agree():
    diagnostic, tree, test = map(read, ["diagnostics", "boost", "test"])
    for k in ("blend", "naismith", "langmuir", "tobler93", "rees", "swiss", "din"):
        expected = test["all"]["cells"][
            "candidate" if k == "blend" else "din_hike" if k == "din" else k
        ]
        assert diagnostic["pop"]["cells"][k]["median"] == expected["median"]
        assert round(diagnostic["tails"]["short"][k][3], 3) == expected["under20"]
        if k != "din":
            item = tree["cancellation"][k]
            assert item["separate"] >= item["combined"]
            assert round(item["combined"], 3) == expected["median"]
    for n, cell in test["chronological"]["cells"].items():
        assert tree[n]["targets"] == test["chronological"]["targets"]
        assert tree[n]["cells"]["personal"]["median"] == cell["median"]


def test_scaled_rules_and_history_checks_share_the_frozen_targets():
    diagnostic, tree, test = map(read, ["diagnostics", "boost", "test"])
    assert tree["scaled_rules"]["targets"] == test["all"]["targets"]
    frozen = test["all"]["cells"]["candidate"]["median"]
    assert tree["scaled_rules"]["cells"]["blend"]["median"] == frozen
    for key, group in diagnostic["history_checks"].items():
        borrowed = group["other_uploaders"]
        assert borrowed["targets"] == test[key]["targets"]
        assert borrowed["cells"]["0"]["median"] == test[key]["cells"]["0"]["median"]
        assert group["no_similar"]["targets"] <= group["no_repeats"]["targets"]


def test_coverage_and_histograms():
    diagnostic = read("diagnostics")
    for key in ("source", "dem_src"):
        groups = diagnostic["groups"][key].values()
        assert sum(g["result"]["targets"] for g in groups) == diagnostic["pop"]["targets"]
        assert sum(g["pieces"] for g in groups) == 1498292
    duration = diagnostic["groups"]["duration"].values()
    assert sum(g["result"]["targets"] for g in duration) == diagnostic["pop"]["targets"]
    assert sum(diagnostic["s"]["pieces"]) == sum(diagnostic["elev"]["pieces"])
    for groups in diagnostic["groups"].values():
        assert all(g["result"]["hikers"] >= 10 for g in groups.values())
    clean = read("cleaning")
    for k in ("previous", "dwell"):
        assert sum(clean[k]["all"]) == clean[k]["pieces"]
    assert sum(clean["previous"]["down"][:3]) == 0 < sum(clean["dwell"]["down"][:3])
