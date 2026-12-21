"""Small synthetic checks, independent of the private lab snapshot."""

import gzip
from datetime import date

import numpy as np
import pandas as pd
import pytest
import time_model_bench as b
from validation import dates, plans, scores
from validation_motion import movement
from validation_sensitivity import keep, pieces


def test_nested_histories_exclude_overlap_and_future():
    h = pd.DataFrame({"uid": ["a"] * 15 + ["b"] * 2})
    spans = {i: (i, i) for i in h.index}
    spans[13] = (13, 14)
    spans[11] = None
    cases = plans(h, spans)
    assert cases["first_pair"] == [(1, [0]), (16, [15])]
    for i, history in cases["chronological"]:
        assert len(set(history)) == 10
        assert all(spans[j][1] < spans[i][0] and h.at[i, "uid"] == h.at[j, "uid"] for j in history)
        assert [j for k, j in cases["one_previous"] if k == i] == [history[:1]]
    assert dict(cases["chronological"])[14] == [12, 10, 9, 8, 7, 6, 5, 4, 3, 2]
    for i, history in cases["random"]:
        assert i not in history and len(set(history)) == 10


def test_dates(tmp_path):
    path = tmp_path / "trace.gz"
    path.write_bytes(
        gzip.compress(b"<time>2025-01-03T00:01:00Z</time><time>2025-01-02T23:59:00Z</time>")
    )
    assert dates(path) == (date(2025, 1, 2), date(2025, 1, 3))
    path.write_bytes(gzip.compress(b"<time>1970-01-01T00:00:00Z</time>"))
    assert dates(path) is None


def test_paired_intervals_and_suppression():
    users = np.repeat(np.arange(10), 2)
    cell = scores(users, {"a": np.full(20, 0.7), "b": np.full(20, 0.9)})["cells"]["b"]
    assert cell["gain_ci"] == [20, 20]
    assert cell["under20"] == 0
    with pytest.raises(ValueError):
        scores(users[:10], {"a": np.ones(10)})


def test_rest_and_blocks():
    v = pd.Series([1.0, 1.8, 1.0, 8.0, 8.1])
    assert keep(v, pd.Series([-0.3, 0, 0.3, 0, 0]), 1.8, 300).tolist() == [
        False,
        True,
        True,
        True,
        False,
    ]
    frame = pd.DataFrame(dict(track_id=["a"] * 11 + ["b"], speed_kmh=3.0, grade=0.1, elev=10))
    x = pieces(frame, (1.8, 300), pd.Index(["a", "b"]))
    assert x["bid"].tolist() == [0] * 10 + [1, 2]


def test_combination_and_repeat_scaling():
    p = np.array(b.P0)
    p[5] = 0
    args = (p, np.array([0.1]), 0, 0, 4, 400, 800)
    for rule, factor in [("sum", 2), ("din", 1.5), ("maximum", 1), ("blend", 2 ** (1 / 3))]:
        np.testing.assert_allclose(b.blend(*args, rule), [0.025 * factor])
    h = pd.DataFrame(dict(uid=["a", "a"], a=[0, 2], b=[2, 4]))
    d = dict(elev=np.array([0, 200, 200, 0]), t=np.array([1.0, 1.0, 2.0, 2.0]))
    assert b.day_floor(d, h, reverse=False) is None
    assert b.day_floor(d, h)[2] == pytest.approx(100 * (2 ** (1 / np.sqrt(2)) - 1))


def test_slow_continuous_walk():
    # 3 m every 10 seconds, below the piece threshold but moving throughout.
    seg = np.zeros((81, 4))
    seg[:, 0] = np.arange(81) * 3 / 111195
    seg[:, 3] = np.arange(81) * 10
    x = movement([seg])
    np.testing.assert_allclose(x[:, 0], [1.08, 1.08], atol=0.01)
    np.testing.assert_allclose(x[:, 1], 1)


def test_personal_fit_preserves_full_model_and_scalar_constraint():
    p = np.array(b.P0)
    mu = np.log([4.0, 500.0, 900.0])
    x = dict(s=np.repeat([0.0, 0.3, -0.3], 10), bid=np.repeat(np.arange(3), 10))

    def model(z, vf, user):
        return b.blend(p, z["s"], 0, 0, *np.exp(user))

    x["t"] = model(x, None, mu)
    np.testing.assert_allclose(b.fit_personal(model, x, mu), mu)
    x["t"] *= np.repeat([1.1, 1.4, 0.9], 10)
    shift = b.fit_personal(model, x, mu, "scalar") - mu
    np.testing.assert_allclose(shift, np.repeat(shift[0], 3))
    assert np.ptp(b.fit_personal(model, x, mu) - mu) > 0.1
    free = b.fit_personal(model, x, mu, "unpenalised")
    np.testing.assert_allclose(model(x, None, free), x["t"], atol=1e-7)
