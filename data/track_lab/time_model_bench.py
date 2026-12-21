"""Fitting routines, reference walking rules and repeat-route diagnostics."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
CLIP = 0.6
PRIOR_SD = np.array(
    [0.12, 0.25, 0.35]
)  # log SD of flat, climb, descent rates between hikers
BLOCK = 10  # pieces per fitting block (1 km)
# Grade bands for real / predicted time by grade (the paper's Fig. 3).
GRADE_EDGES = [-0.4, -0.3, -0.2, -0.1, -0.03, 0.03, 0.1, 0.2, 0.3, 0.4]
ELEV_EDGES = [500, 1000, 1500, 2000, 2500, 3000]

# bc, bw: centre and width of the gentle-descent bonus (fixed at -0.05 and 0.05
# unless a variant frees them, WALKING_TIME_MODEL F2).
#        k    vu0   gu   vd0   gd   beta  eu    alt   alt_v cx    bc     bw
P0 = [3.0, 500, 0.2, 900, 0.0, 0.07, 0.0, 0.0, 0.0, 0.0, -0.05, 0.05]
LO = [1.5, 150, -1, 200, -1, 0.0, -1.0, -0.1, -0.1, -1.0, -0.15, 0.01]
HI = [6.0, 2000, 2, 3000, 2, 0.3, 2.0, 0.4, 0.6, 3.0, 0.05, 0.25]
NAMES = ["k", "vu0", "gu", "vd0", "gd", "beta", "eu", "alt", "alt_v", "cx", "bc", "bw"]
# The gentle-descent bonus (5) is held at 0.07, not fitted (WALKING_TIME_MODEL F2):
# fitted, it leaves gentle descents 7 % fast for a new user, which the per-hike
# fit cannot see; held, every grade band from -30 % to +30 % is within 5 %.
BASE = [0, 1, 2, 3, 4, 6]


def log(*a):
    """Timestamped progress line."""
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
def load(cleaning):
    """Pieces under a cleaning rule (c0: mixed-mode tracks and rests out; c1: also the pieces next to a rest;
    raw: neither, for the cleaning effect), as flat arrays plus a per-hike table."""
    g = pd.read_csv(
        WORK / "pieces.csv",
        usecols=[
            "track_id",
            "source",
            "dem_src",
            "grade",
            "speed_kmh",
            "mov_h",
            "elev",
            "hill",
        ],
    )
    up = (
        pd.DataFrame([json.loads(x) for x in open(WORK / "uploaders.jsonl")])
        .drop_duplicates("hid")
        .set_index("hid")
        .uid
    )
    g = g[g.speed_kmh > 0]
    # Mixed-mode tracks (bike, car, lift): more than 5 % of pieces above 8 km/h.
    fast = (g.speed_kmh > 8).groupby(g.track_id).mean()
    if cleaning != "raw":
        g = g[~g.track_id.isin(fast[fast > 0.05].index)]
    g = g.sort_values(["track_id", "mov_h"])
    # Rests: slower than 1.8 km/h and climbing less than 300 m/h.
    rest = (
        (g.speed_kmh < 1.8) & (g.grade.clip(lower=0) * g.speed_kmh * 1000 < 300)
    ) | (g.speed_kmh > 8)
    if cleaning == "raw":
        rest = pd.Series(False, index=g.index)
    if cleaning == "c1":
        # Wood et al. 2023: points next to a break are unreliable; drop the neighbours too.
        same_prev = g.track_id.eq(g.track_id.shift(1))
        same_next = g.track_id.eq(g.track_id.shift(-1))
        rest = (
            rest
            | (rest.shift(1, fill_value=False) & same_prev)
            | (rest.shift(-1, fill_value=False) & same_next)
        )
    g = g[~rest].copy()
    g["uid"] = g.track_id.map(up)
    g = drop_duplicates(g)
    n = g.groupby("track_id").size()
    g = g[g.track_id.isin(n[n >= 30].index) & g.uid.notna()].reset_index(drop=True)
    s = g.grade.clip(-CLIP, CLIP).to_numpy()
    hill = pd.to_numeric(g.hill, errors="coerce").to_numpy()
    hill = np.where(np.isfinite(hill), hill, np.abs(s))
    d = {
        "s": s,
        "t": (0.1 / g.speed_kmh).to_numpy(),
        "elev": g.elev.to_numpy(float),
        "cross": np.sqrt(np.maximum(0, hill**2 - s**2)),
        "blk": (g.groupby("track_id").cumcount() // BLOCK).to_numpy(),
    }
    tids = g.track_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, tids[1:] != tids[:-1]])
    ends = np.r_[starts[1:], len(tids)]
    hikes = pd.DataFrame(
        {
            "track_id": tids[starts],
            "a": starts,
            "b": ends,
            "uid": g.uid.to_numpy()[starts],
            "src": (g.source + "/" + g.dem_src.astype(str)).to_numpy()[starts],
        }
    )
    hikes["test"] = [
        int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in hikes.uid
    ]
    # Each hike's own flat speed, time-weighted (for the oracle score and the shape fit).
    flat = np.abs(s) < 0.03
    vf = []
    for a, b in zip(hikes.a, hikes.b, strict=False):
        m = flat[a:b]
        vf.append(m.sum() * 0.1 / d["t"][a:b][m].sum() if m.sum() >= 5 else np.nan)
    hikes["vf"] = vf
    # Route features for the range's subsets (D5: wider on long climbs and
    # above 2,500 m): ascent per km over the kept pieces, highest DEM point.
    up = np.maximum(g.grade.to_numpy(float), 0) * 100
    hikes["up_km"] = [
        up[a:b].sum() / ((b - a) * 0.1) for a, b in zip(hikes.a, hikes.b, strict=False)
    ]
    hikes["zmax"] = [
        float(np.nanmax(d["elev"][a:b])) for a, b in zip(hikes.a, hikes.b, strict=False)
    ]
    return d, hikes


def drop_duplicates(g):
    """One copy of each recording: the same track uploaded twice (to OSM and
    hikr, or twice in a dump) would leak a target into its own calibration
    and read as a perfect repeat. Exact copies are found anywhere (same
    piece count, total time and climb); near copies within one hiker (piece
    count within 1, time within 0.5 %, same climb within 2 %)."""
    st = g.groupby("track_id", sort=False).agg(
        n=("grade", "size"),
        t=("speed_kmh", lambda v: float((0.1 / v).sum())),
        up=("grade", lambda v: float(v.clip(lower=0).sum() * 100)),
        uid=("uid", "first"),
    )
    st["sig"] = (
        st.n.astype(str)
        + ":"
        + st.t.round(3).astype(str)
        + ":"
        + st.up.round(0).astype(str)
    )
    drop = set(st[st.sig.duplicated()].index)
    for _, h in st[st.uid.notna() & ~st.index.isin(drop)].groupby("uid"):
        h = h.sort_values("n")
        rows = list(h.itertuples())
        for i, a in enumerate(rows):
            if a.Index in drop:
                continue
            for b in rows[i + 1 :]:
                if b.n - a.n > 1:
                    break
                if (
                    b.Index not in drop
                    and abs(b.t - a.t) <= 0.005 * a.t
                    and abs(b.up - a.up) <= 0.02 * max(a.up, 1)
                ):
                    drop.add(b.Index)
    log(f"duplicates dropped: {len(drop)} of {len(st)} hikes")
    return g[~g.track_id.isin(drop)]


def tobler(s, vf, a=1.83, b=0.05):
    """Hours for a 100 m piece on Tobler's curve (the app's steepness 1.83) at flat speed vf."""
    return 0.1 / (vf * np.exp(-a * np.abs(s + b)) / np.exp(-a * b))


def blend(p, s, elev, cross, vf, vu, vd, rule="blend"):
    """Hours for a 100 m piece on the blend model (see the module docstring)."""
    k, _, _, _, _, beta, eu, alt, alt_v, cx, bc, bw = p
    above = np.maximum(0, elev - 1500) / 1000
    th = 0.1 / vf * (1 - beta * np.exp(-(((s - bc) / bw) ** 2))) * np.exp(cx * cross)
    tv = np.where(
        s > 0, 100 * s / (vu / (1 + alt_v * above)) * (1 + eu * s), -100 * s / vd
    )
    if rule == "blend":
        t = (th**k + tv**k) ** (1 / k)
    elif rule == "sum":
        t = th + tv
    elif rule == "maximum":
        t = np.maximum(th, tv)
    elif rule == "din":
        t = np.maximum(th, tv) + 0.5 * np.minimum(th, tv)
    else:
        raise ValueError(rule)
    return t * (1 + alt * above)


def _rise(s):
    """Ascent and descent in metres of 100 m pieces of grade s."""
    r = 100 * np.asarray(s, float)
    return np.maximum(r, 0), np.maximum(-r, 0)


def naismith_pieces(s, vf=5.0):
    """Naismith 1892: 5 km/h horizontal plus 1 h per 600 m ascent, descent ignored (hours per piece).
    vf replaces the horizontal speed only (the oracle), as the blend's oracle does."""
    up, _ = _rise(s)
    return 0.1 / vf + up / 600


def langmuir_pieces(s, vf=5.0):
    """Langmuir 1984: Naismith, minus 10 min per 300 m of descent on 5-12 degree
    descents, plus 10 min per 300 m on descents steeper than 12 degrees (by the piece's grade)."""
    s = np.asarray(s, float)
    _, down = _rise(s)
    deg = np.degrees(np.arctan(np.abs(s)))
    sign = np.where(s < 0, np.where(deg > 12, 1.0, np.where(deg >= 5, -1.0, 0.0)), 0.0)
    return naismith_pieces(s, vf) + sign * down / 300 * (10 / 60)


TOBLER93_FLAT = 6 * float(np.exp(-3.5 * 0.05))


def tobler93_pieces(s, vf=TOBLER93_FLAT):
    """Tobler 1993 original, on path: v = 6 exp(-3.5 |s + 0.05|) km/h, no off-path factor.
    A pure speed curve: vf (the oracle) scales the whole curve, as the app's tobler does."""
    return 0.1 / (
        6 * vf / TOBLER93_FLAT * np.exp(-3.5 * np.abs(np.asarray(s, float) + 0.05))
    )


REES_FLAT = 3.6 / 0.75  # km/h on the flat (pace 0.75 s/m)


def rees_pieces(s, vf=REES_FLAT, b=0.09):
    """Rees 2004, Eq. 1: pace 1/v = a + b m + c m^2 seconds per metre with m = dh/dx
    signed (negative downhill), a = 0.75, b = 0.09, c = 14.6, fitted by Rees (2003) on
    his own walks, moving time. Read in the paper (2026-12-16): the leastcostpath R
    package's |m| is not Rees's form. vf (the oracle) replaces the flat pace a only,
    as for Naismith (hours per 100 m piece)."""
    s = np.asarray(s, float)
    return 100 * (3.6 / vf + b * s + 14.6 * s**2) / 3600


def rees_b0_pieces(s, vf=REES_FLAT):
    """Rees with b = 0, which he found fits as well (and uses in his cost model, Eq. 2)."""
    return rees_pieces(s, vf, b=0.0)


# Swiss signpost formula (Schweizer Wanderwege, since 2006 the official rule for
# every yellow signpost; G. and S. Weber's fit to 150+ timed routes in the 1980s):
# minutes per horizontal km = sum C_i S^i, S the grade in tenths (10 dh/dx).
# Coefficients from swisstopo's map viewer (geoadmin/web-mapviewer,
# packages/geoadmin-elevation-profile/src/utils.ts, BSD-3-Clause, read
# 2026-12-16); checked against the time chart in ASTRA's handbook Signalisation
# Wanderwege (2013, p. 66: within 1 min at eight points) and Leuthaeusser 2013,
# who used the federation's own Excel tool: 14.27 min/km flat (4.2 km/h, as the
# handbook sets), zigzag optimum at 24.6 % (13.8 deg).
SWISS_C = np.array(
    [
        14.271,
        3.6991,
        2.5922,
        -1.4384,
        0.32105,
        0.81542,
        -0.090261,
        -0.20757,
        0.010192,
        0.028588,
        -0.00057466,
        -0.0021842,
        1.5176e-5,
        8.6894e-5,
        -1.3584e-7,
        -1.4026e-6,
    ]
)
SWISS_FLAT = 60 / SWISS_C[0]  # km/h


def swiss_pieces(s, vf=SWISS_FLAT):
    """Swiss signpost formula (hours per 100 m piece). Inside +-40 % the polynomial;
    outside, swisstopo's linear continuation (17 S up, -9 S down, min/km), as the
    polynomial diverges there. A pure speed curve: vf (the oracle) scales the whole
    curve, as for Tobler."""
    S = 10 * np.asarray(s, float)
    poly = np.polynomial.polynomial.polyval(np.clip(S, -4, 4), SWISS_C)
    mpk = np.where(np.abs(S) < 4, poly, np.where(S > 0, 17 * S, -9 * S))
    return 0.1 * mpk / 60 * SWISS_FLAT / vf


def din_time(dist_km, up_m, down_m, vf=4.0):
    """DIN 33466 / SAC rule on a section: t_h = dist / 4 km/h, t_v = up / 300 + down / 500 m/h,
    t = max + min / 2 (hours)."""
    th = dist_km / vf
    tv = up_m / 300 + down_m / 500
    return np.maximum(th, tv) + np.minimum(th, tv) / 2


def din_pieces(s, vf=4.0):
    """The DIN rule applied to each 100 m piece on its own."""
    up, down = _rise(s)
    return din_time(0.1, up, down, vf)


def din_hike(s, vf=4.0):
    """The DIN rule on the whole hike (total distance, ascent and descent): the rule is
    defined on a section, so this is its faithful use. Needs the hike's own pieces, hence
    no per-piece times (elevation-band table left empty)."""
    up, down = _rise(s)
    return float(din_time(0.1 * len(up), up.sum(), down.sum(), vf))


# key: (hours per piece or None, total hours of one hike's grades [, own flat speed]).
# The oracle passes the hiker's flat speed: it replaces the horizontal term only
# (Naismith, Langmuir, DIN) or scales the whole curve (Tobler, a pure speed curve).
BASELINES = {
    "naismith": (naismith_pieces, lambda s, *v: naismith_pieces(s, *v).sum()),
    "langmuir": (langmuir_pieces, lambda s, *v: langmuir_pieces(s, *v).sum()),
    "tobler93": (tobler93_pieces, lambda s, *v: tobler93_pieces(s, *v).sum()),
    "rees": (rees_pieces, lambda s, *v: rees_pieces(s, *v).sum()),
    "rees_b0": (rees_b0_pieces, lambda s, *v: rees_b0_pieces(s, *v).sum()),
    "swiss": (swiss_pieces, lambda s, *v: swiss_pieces(s, *v).sum()),
    "din_hike": (None, din_hike),
    "din_piece": (din_pieces, lambda s, *v: din_pieces(s, *v).sum()),
}


def pop_rates(p, vf, vref):
    """Population climb and descent rates for a hiker of flat speed vf."""
    return p[1] * (vf / vref) ** p[2], p[3] * (vf / vref) ** p[4]


def sl(d, idx_ranges):
    """Concatenate the arrays of several hikes."""
    parts = {
        k: np.concatenate([d[k][a:b] for a, b in idx_ranges])
        for k in ("s", "t", "elev", "cross", "blk")
    }
    hike_no = np.concatenate([np.full(b - a, i) for i, (a, b) in enumerate(idx_ranges)])
    parts["bid"] = np.unique(hike_no * 100000 + parts["blk"], return_inverse=True)[1]
    return parts


def block_log_resid(pred, x):
    """Log of predicted over real time per 1 km block: the fitting residual."""
    n = x["bid"].max() + 1
    return np.log(np.bincount(x["bid"], pred, n)) - np.log(
        np.bincount(x["bid"], x["t"], n)
    )


# ------------------------------------------------------------------ one variant
DATA = {}


def fit_population(d, hikes, free, rule="blend"):
    """Fit on training hikers only. Alternative combination rules share the same shape terms."""
    fixed = {}
    if isinstance(free, tuple):  # (free indices, {index: fixed value})
        free, fixed = free
    train = hikes[(hikes.test == 0) & hikes.vf.notna()]
    vref = float(train.vf.median())
    x_tr = sl(d, list(zip(train.a, train.b, strict=False)))
    vf_tr = np.concatenate(
        [np.full(b - a, v) for a, b, v in zip(train.a, train.b, train.vf, strict=False)]
    )

    if free is None:
        p = None

        def model(x, vf, user=None):
            return tobler(x["s"], vf)
    else:
        p = np.array(P0, float)
        for j, v in fixed.items():
            p[j] = v
        mask = np.zeros(len(P0), bool)
        mask[free] = True

        def resid(q):
            pp = p.copy()
            pp[mask] = q
            vu, vd = pop_rates(pp, vf_tr, vref)
            return block_log_resid(
                blend(pp, x_tr["s"], x_tr["elev"], x_tr["cross"], vf_tr, vu, vd, rule),
                x_tr,
            )

        q = least_squares(
            resid,
            p[mask],
            bounds=(np.array(LO)[mask], np.array(HI)[mask]),
            loss="soft_l1",
            f_scale=0.2,
            x_scale="jac",
        ).x
        p[mask] = q

        def model(x, vf, user=None):
            if user is not None:
                vf_, vu, vd = np.exp(user)
                return blend(p, x["s"], x["elev"], x["cross"], vf_, vu, vd, rule)
            vu, vd = pop_rates(p, vf, vref)
            return blend(p, x["s"], x["elev"], x["cross"], vf, vu, vd, rule)

    return model, vref, p, free, fixed


def fit_personal(model, pool_x, mu, mode="full", prior_sd=PRIOR_SD):
    """Fit log rates. Scalar shares a single log shift, unpenalised uses broad numerical bounds."""

    def residual(q):
        errors = block_log_resid(model(pool_x, None, q), pool_x)
        if mode == "unpenalised":
            return errors
        return np.r_[errors, 0.16 * (q - mu) / prior_sd]

    if mode == "scalar":
        return (
            mu
            + least_squares(
                lambda delta: residual(mu + delta), [0.0], loss="soft_l1", f_scale=0.2
            ).x
        )
    if mode not in ("full", "unpenalised"):
        raise ValueError(mode)
    bounds = (
        (mu - np.log(10), mu + np.log(10))
        if mode == "unpenalised"
        else (-np.inf, np.inf)
    )
    return least_squares(residual, mu, bounds=bounds, loss="soft_l1", f_scale=0.2).x


def day_floor(d, hikes, *, reverse=True, tolerance=30, length_tol=0.05, details=False):
    """Within-uploader repeatability on routes matched by length and elevation profile.

    Scaling by sqrt(n/(n-1)) corrects the variance of log deviations under
    independent equal-variance errors. The resulting median is descriptive.
    Keep the historical function and JSON field names for compatibility.
    """
    owners = []
    prof = {}
    for i, h in hikes[hikes.uid.notna()].iterrows():
        e = d["elev"][h.a : h.b]
        prof[i] = (
            h.b - h.a,
            np.interp(np.linspace(0, 1, 50), np.linspace(0, 1, len(e)), e),
            d["t"][h.a : h.b].sum(),
        )
    devs = []
    pairs = 0
    for uid, grp in hikes[hikes.uid.notna()].groupby("uid"):
        idx = list(grp.index)
        used = set()
        for a in idx:
            if a in used:
                continue
            same = [a]
            for b in idx:
                if b == a or b in used:
                    continue
                la, pa, _ = prof[a]
                lb, pb, _ = prof[b]
                if abs(la - lb) > length_tol * la:
                    continue
                if np.mean(np.abs(pa - pb)) < tolerance or (
                    reverse and np.mean(np.abs(pa - pb[::-1])) < tolerance
                ):
                    same.append(b)
            if len(same) >= 2:
                used.update(same)
                t = np.log([prof[j][2] for j in same])
                devs += list(
                    np.abs(t - t.mean()) * np.sqrt(len(same) / (len(same) - 1))
                )
                owners.extend([uid] * len(same))
                pairs += 1
    if not devs:
        return None
    devs = (np.exp(np.array(devs)) - 1) * 100
    if details:
        return pairs, owners, devs
    return pairs, len(devs), float(np.median(devs)), float(np.quantile(devs, 0.9))
