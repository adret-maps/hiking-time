"""Known motion and stops in synthetic local metre coordinates."""

import numpy as np
import pytest
from dwell import moving, runs


def trace(t, x, y=0):
    return np.column_stack([np.broadcast_to(y, len(t)) / 111195, x / 111195, np.zeros(len(t)), t])


@pytest.mark.parametrize("speed", [0.2, 0.3, 0.45, 1.2])
def test_continuous(speed):
    t = np.arange(0, 301, 5)
    assert moving(trace(t, speed * t)).all()


def test_pause_jitter():
    t = np.arange(0, 481, 5)
    x = np.minimum(t, 120) + np.maximum(t - 360, 0)
    x = x + np.sin(t) * 2
    assert abs(moving(trace(t, x)).sum() * 5 - 240) <= 20


def test_switchback():
    t = np.arange(0, 301, 5)
    assert moving(trace(t, np.abs(t - 150) * 0.6)).all()


def test_gaps():
    t = np.array([0, 5, 10, 250, 255, 255, 260, 5, 10])
    assert [len(s) for s in runs(trace(t, t))] == [3, 2, 2, 2]


def test_long_stationary_run_and_invalid_fix():
    t = np.arange(0, 301, 5)
    s = trace(t, np.zeros_like(t))
    assert not moving(s).any()
    s[30, 1] = np.nan
    assert [len(r) for r in runs(s)] == [30, 30]


def test_cut_clock_excludes_pause():
    from dwell_pieces import cuts

    t = np.arange(0, 601, 5)
    x = np.minimum(t, 200) + np.maximum(t - 380, 0)
    s = trace(t, x)
    result = cuts(s)
    assert result is not None
    np.testing.assert_allclose(np.diff(result[:, 3]), 100, atol=0.01)
    assert len(result) >= 4
