"""The walking-time model, mirrored from shared/routing/walkingModel.ts.

Plan: docs/done/WALKING_TIME_MODEL_2026-12.md. The TypeScript module is the
source and documents the formula; this is its one Python mirror, used by the
trail pipeline (`trail_build.generate_optimized_profile`, the stored
`duration_fwd_min` / `duration_rev_min`) and the track lab (`tracklib`).
Both read shared/routing/fixtures/walkingModel.json in
data/tests/test_walking_model_parity.py: keep the constants and the piece
rule equal.

Rates are a dict {"flatKmh", "climbMh", "descentMh"}, as in the TS
`WalkingRates`.
"""

import numpy as np

WALKING_MODEL = {
    "pieceM": 100,
    "blendK": 4.898,
    "descentBonus": 0.07,
    "descentBonusGrade": -0.05,
    "descentBonusWidth": 0.05,
    "climbSteepness": -0.526,
    "altitudeFromM": 1500,
    "altitudePerKm": 0.078,
    "maxGrade": 0.6,
    "referenceFlatKmh": 3.707,
    "referenceClimbMh": 472.844,
    "climbVsFlat": 0.21,
    "referenceDescentMh": 959.903,
    "descentVsFlat": -0.208,
}


def rates_for_flat_speed(flat_kmh):
    """The population's rates for a hiker who walks the flat at flat_kmh."""
    m = WALKING_MODEL
    x = flat_kmh / m["referenceFlatKmh"]
    return {
        "flatKmh": flat_kmh,
        "climbMh": m["referenceClimbMh"] * x ** m["climbVsFlat"],
        "descentMh": m["referenceDescentMh"] * x ** m["descentVsFlat"],
    }


DEFAULT_WALKING_RATES = rates_for_flat_speed(WALKING_MODEL["referenceFlatKmh"])


# The hiker levels (D52, D59), mirrored from walkingModel.ts: the fitted
# model's hiker ("fit") with one factor on the whole time, slowest first.
# HIKER_SPREAD_LOG_SD is the spread of the flat, climb and descent rates
# between hikers (the calibration prior's width).
HIKER_SPREAD_LOG_SD = (0.12, 0.25, 0.35)
HIKER_LEVEL_TIME_FACTOR = {"relaxed": 1.18, "steady": 1.09, "fit": 1.0, "fast": 0.9}
DEFAULT_HIKER_LEVEL = "steady"


def rates_for_level(level):
    """The three rates of a hiker level (unrounded): the fit hiker's, each
    divided by the level's time factor."""
    f = HIKER_LEVEL_TIME_FACTOR[level]
    return {k: DEFAULT_WALKING_RATES[k] / f for k in ("flatKmh", "climbMh", "descentMh")}


def stretch_minutes(length_m, rise_m, elev_m, rates):
    """Minutes to walk length_m horizontal metres rising rise_m (negative: a
    descent), ending at elev_m metres. Scalars or numpy arrays; 0 where the
    length is not positive."""
    m = WALKING_MODEL
    length = np.asarray(length_m, dtype=float)
    ok = length > 0
    safe = np.where(ok, length, 1.0)
    s = np.clip(np.asarray(rise_m, dtype=float) / safe, -m["maxGrade"], m["maxGrade"])
    bonus = m["descentBonus"] * np.exp(-(((s - m["descentBonusGrade"]) / m["descentBonusWidth"]) ** 2))
    walk = safe / 1000 / rates["flatKmh"] * 60 * (1 - bonus)
    climb = np.where(
        s > 0,
        safe * s / rates["climbMh"] * 60 * (1 + m["climbSteepness"] * s),
        safe * -s / rates["descentMh"] * 60,
    )
    k = m["blendK"]
    blended = (walk**k + climb**k) ** (1 / k)
    above = np.maximum(0.0, np.asarray(elev_m, dtype=float) - m["altitudeFromM"]) / 1000
    out = np.where(ok, blended * (1 + m["altitudePerKm"] * above), 0.0)
    return float(out) if out.ndim == 0 else out


def profile_minutes(d, e, rates, factors=None):
    """Cumulative minutes from the first point to every point of a (d, e)
    profile, cut into equal pieces of about 100 m (their number is the
    length over 100 m, rounded, at least one) and spread back by distance.
    `factors[i]`, when given, multiplies the minutes of the segment ending at
    point i (via ferrata). Returns a numpy array; empty for no points."""
    d = np.asarray(d, dtype=float)
    e = np.asarray(e, dtype=float)
    if d.size == 0:
        return np.zeros(0)
    ds = d - d[0]
    total = ds[-1]
    if not total > 0:
        return np.zeros(d.size)
    pieces = max(1, int(np.floor(total / WALKING_MODEL["pieceM"] + 0.5)))
    bd = np.linspace(0.0, total, pieces + 1)
    be = np.interp(bd, ds, e)
    mins = stretch_minutes(np.full(pieces, total / pieces), np.diff(be), be[1:], rates)
    bc = np.concatenate([[0.0], np.cumsum(mins)])
    out = np.interp(ds, bd, bc)
    if factors is None:
        return out
    seg = np.diff(out) * np.asarray(factors, dtype=float)[1:]
    return np.concatenate([[0.0], np.cumsum(seg)])
