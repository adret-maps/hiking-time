"""Detect compact stops on raw GPX fixes before accumulating walking time or distance."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

GAP = 180


def runs(seg):
    """Split at clock resets or gaps. Never interpolate across a recording break."""
    valid = np.isfinite(seg[:, [0, 1, 3]]).all(axis=1)
    dt = np.diff(seg[:, 3])
    for s in np.split(seg, np.flatnonzero((dt <= 0) | (dt > GAP) | ~valid[1:] | ~valid[:-1]) + 1):
        if len(s) >= 2:
            yield s


def moving(s):
    """Step mask for one gap-free run. Use the span on four axes to approximate diameter."""
    t = s[:, 3] - s[0, 3]
    if t[-1] < 60:
        return np.ones(len(t) - 1, dtype=bool)
    grid = np.arange(0, t[-1] + 0.001, 5)
    y = np.interp(grid, t, s[:, 0] - s[0, 0]) * 111195
    x = np.interp(grid, t, s[:, 1] - s[0, 1]) * (111195 * np.cos(np.radians(s[0, 0])))
    axes = (x, y, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2))
    changes = np.zeros(len(grid), dtype=int)
    for width, diameter in ((12, 10), (24, 16)):
        if len(grid) <= width:
            continue
        compact = np.ones(len(grid) - width, bool)
        for axis in axes:
            compact &= np.ptp(sliding_window_view(axis, width + 1), axis=1) <= diameter
        starts = np.flatnonzero(compact)
        pad = 1 if width == 24 else 0
        changes[starts + pad] += 1
        changes[starts + width - pad] -= 1
    mid = (t[:-1] + t[1:]) / 2
    return np.cumsum(changes)[(mid // 5).astype(int)] == 0
