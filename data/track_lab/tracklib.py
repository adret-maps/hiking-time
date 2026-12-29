"""
Track lab building blocks (TRACK_CONSENSUS_2026-10): read recorded tracks,
sample the Italy DEM, and the app's gain and time algorithms ported to
Python so they can be scored offline against barometric recordings.

The ports name their source; when the app's code changes, change them too
(or the lab scores a model the app no longer runs).
"""

import bz2
import gzip
import io
import itertools
import math
import re
import sys
import tarfile
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from lib import walking_model  # noqa: E402  (the app's walking-time model, WALKING_TIME_MODEL_2026-12)
from lib.geo import haversine_m_np  # noqa: E402
from lib.shell import run_cmd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ITALY_DEM = REPO / "data" / "world" / "dem" / "italy_dem.tif"


# ---------------------------------------------------------------- reading


@dataclass
class Track:
    """One recorded track: its source, id, creator and one array per segment (lat, lon, ele, t)."""
    source: str
    track_id: str
    creator: str = ""
    has_pressure_ext: bool = False
    legacy_pressure: bool = False
    # One array per segment, columns: lat, lon, ele (nan), t (epoch s, nan).
    segments: list = field(default_factory=list)

    def points(self):
        """All segments stacked into one array; empty (0, 4) when there are none."""
        return np.vstack(self.segments) if self.segments else np.empty((0, 4))


_BAD_XML = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_TRKPT = re.compile(rb"<(?:\w+:)?(trkpt|rtept)\b([^>]*?)(/>|>(.*?)</(?:\w+:)?\1>)", re.S)
_LAT = re.compile(rb'lat\s*=\s*["\']([-0-9.eE+]+)')
_LON = re.compile(rb'lon\s*=\s*["\']([-0-9.eE+]+)')
_ELE = re.compile(rb"<(?:\w+:)?ele>\s*([-0-9.eE+]+)")
_TIME = re.compile(rb"<(?:\w+:)?time>\s*([^<]+)")
_PRESSURE = re.compile(rb"<(?:\w+:)?(?:AbsolutePressure|pressure|baro)>\s*[0-9]", re.I)
_SEG = re.compile(rb"<(?:\w+:)?trkseg\b")
_CREATOR = re.compile(rb'<(?:\w+:)?gpx\b[^>]*?creator\s*=\s*["\']([^"\']*)')


def _epoch(s):
    s = s.strip().decode("ascii", "ignore")
    if not s:
        return math.nan
    try:
        s = s.replace("Z", "+00:00")
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return math.nan


def gpx_blobs(data):
    """The GPX documents inside downloaded bytes (plain, gz, bz2, zip, tar)."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    elif data[:3] == b"BZh":
        data = bz2.decompress(data)
    if data[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return [z.read(n) for n in z.namelist() if n.lower().endswith(".gpx")]
    if b"ustar" in data[257:265]:
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            return [t.extractfile(m).read() for m in t.getmembers() if m.isfile() and m.name.lower().endswith(".gpx")]
    return [data]


def read_gpx(path, source="osm"):
    """Read a GPX file (plain or gzipped) into a Track; the file name stem becomes the track id."""
    path = Path(path)
    return read_gpx_bytes(path.read_bytes(), path.name.split(".")[0], source)


def read_gpx_bytes(data, tid, source="osm"):
    """All track segments of GPX bytes (regex scan: tolerant of the broken
    XML real uploads carry, and fast on 40 MB files)."""
    tr = Track(source=source, track_id=tid)
    for blob in gpx_blobs(data):
        blob = _BAD_XML.sub(b"", blob)
        head = blob[:4000]
        m = _CREATOR.search(head)
        if m and not tr.creator:
            tr.creator = m.group(1).decode("utf-8", "ignore")
        # Pressure values, not the schema: Garmin Desktop App declares the
        # PressureExtension namespace whatever the device had.
        # adret-pressure="2": values seen; "1": files anonymised before
        # 2026-10-18 on the schema alone (legacy_pressure).
        tr.legacy_pressure |= b'adret-pressure="1"' in head
        tr.has_pressure_ext |= b'adret-pressure="2"' in head or bool(_PRESSURE.search(blob, 0, 400000))
        # Split on <trkseg> so a pause in the file stays a pause.
        bounds = [m.start() for m in _SEG.finditer(blob)] or [0]
        bounds.append(len(blob))
        for a, b in itertools.pairwise(bounds):
            rows = []
            for m in _TRKPT.finditer(blob, a, b):
                attrs, body = m.group(2), m.group(4) or b""
                la, lo = _LAT.search(attrs), _LON.search(attrs)
                if not la or not lo:
                    continue
                e = _ELE.search(body)
                t = _TIME.search(body)
                rows.append((float(la.group(1)), float(lo.group(1)), float(e.group(1)) if e else math.nan, _epoch(t.group(1)) if t else math.nan))
            if len(rows) >= 2:
                tr.segments.append(np.array(rows, dtype=float))
    return tr


# ---------------------------------------------------------------- anonymising

PRIVACY_TRIM_M = 200


def trim_ends(tr, metres=PRIVACY_TRIM_M):
    """Drop the first and last `metres` of the whole track (where a home or
    a car usually is). Segments emptied by the trim go."""
    if not tr.segments:
        return tr
    lens = [cumdist(s) for s in tr.segments]
    offsets = np.cumsum([0.0] + [d[-1] for d in lens[:-1]])
    total = offsets[-1] + lens[-1][-1]
    out = []
    for seg, d, off in zip(tr.segments, lens, offsets, strict=True):
        g = d + off
        keep = (g >= metres) & (g <= total - metres)
        if keep.sum() >= 2:
            out.append(seg[keep])
    tr.segments = out
    return tr


def _iso(t):
    return datetime.fromtimestamp(t, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_anon_gpx(tr, path):
    """A minimal GPX: the creator (device type), a pressure flag, and per
    point lat, lon, ele, time. No names, descriptions, authors, links."""
    creator = re.sub(r'[<>"&]', "", tr.creator)[:80]
    out = [f'<?xml version="1.0" encoding="UTF-8"?>\n<gpx version="1.1" creator="{creator}" adret-pressure="{2 if tr.has_pressure_ext else (1 if tr.legacy_pressure else 0)}" xmlns="http://www.topografix.com/GPX/1/1">\n<trk>\n']
    for seg in tr.segments:
        out.append("<trkseg>\n")
        for la, lo, e, t in seg:
            ele = f"<ele>{e:.2f}</ele>" if np.isfinite(e) else ""
            tm = f"<time>{_iso(t)}</time>" if np.isfinite(t) else ""
            out.append(f'<trkpt lat="{la:.7f}" lon="{lo:.7f}">{ele}{tm}</trkpt>\n')
        out.append("</trkseg>\n")
    out.append("</trk>\n</gpx>\n")
    tmp = Path(str(path) + ".part")
    tmp.write_bytes(gzip.compress("".join(out).encode()))
    tmp.rename(path)


# ---------------------------------------------------------------- geometry


haversine_m = haversine_m_np  # (lat, lon) arrays; one implementation in lib.geo


def cumdist(seg):
    """Cumulative haversine distance in metres along a segment, starting at 0."""
    d = haversine_m(seg[:-1, 0], seg[:-1, 1], seg[1:, 0], seg[1:, 1])
    return np.concatenate([[0.0], np.cumsum(d)])


def resample(seg, step_m, max_points=None):
    """Points every `step_m` along the line (lat, lon, d), plus the end; the
    step grows to keep under `max_points` (resampleLineStringByDistance)."""
    d = cumdist(seg)
    total = d[-1]
    if total <= 0:
        return None
    if max_points:
        step_m = max(step_m, total / (max_points - 1))
    ds = np.arange(0, total, step_m)
    ds = np.append(ds, total)
    lat = np.interp(ds, d, seg[:, 0])
    lon = np.interp(ds, d, seg[:, 1])
    return np.column_stack([lat, lon, ds])


# ---------------------------------------------------------------- DEM


MAX_WINDOW_PX = 4_000_000


class _Raster:
    """Bilinear sampling of one raster (elevationMath.ts), one window per
    call; nan on nodata or outside."""

    def __init__(self, path):
        import rasterio

        self.src = rasterio.open(path)
        self.nodata = self.src.nodata
        self.inv = ~self.src.transform

    def sample(self, lat, lon):
        from rasterio.windows import Window

        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        out = np.full(lat.shape, np.nan)
        if lat.size == 0:
            return out
        col, row = self.inv * (lon, lat)
        col, row = np.asarray(col) - 0.5, np.asarray(row) - 0.5
        c0, r0 = int(np.floor(np.nanmin(col))), int(np.floor(np.nanmin(row)))
        c1, r1 = int(np.floor(np.nanmax(col))) + 2, int(np.floor(np.nanmax(row))) + 2
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, self.src.width), min(r1, self.src.height)
        if c1 - c0 < 2 or r1 - r0 < 2:
            return out
        # A long line's bbox at 10 m is gigabytes (it took WSL down once):
        # split the points until each window stays small.
        if (c1 - c0) * (r1 - r0) > MAX_WINDOW_PX and lat.size > 1:
            h = lat.size // 2
            return np.concatenate([self.sample(lat[:h], lon[:h]), self.sample(lat[h:], lon[h:])])
        a = self.src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(float)
        if self.nodata is not None:
            a[a == self.nodata] = np.nan
        x, y = col - c0, row - r0
        ok = (x >= 0) & (y >= 0) & (x < a.shape[1] - 1) & (y < a.shape[0] - 1)
        xi, yi = np.floor(x[ok]).astype(int), np.floor(y[ok]).astype(int)
        fx, fy = x[ok] - xi, y[ok] - yi
        v = a[yi, xi] * (1 - fx) * (1 - fy) + a[yi, xi + 1] * fx * (1 - fy) + a[yi + 1, xi] * (1 - fx) * fy + a[yi + 1, xi + 1] * fx * fy
        out[ok] = v
        return out


COP30_DIR = REPO / "data" / "elevation" / "raw" / "cop30_glo30_europe"
COP30_VRT = Path(__file__).resolve().parent / "work" / "cop30_europe.vrt"


def cop30_vrt():
    """One VRT over the Copernicus GLO-30 tiles (built once)."""
    if not COP30_VRT.exists():

        COP30_VRT.parent.mkdir(parents=True, exist_ok=True)
        tiles = sorted(str(p) for p in COP30_DIR.glob("*.tif"))
        lst = COP30_VRT.with_suffix(".txt")
        lst.write_text("\n".join(tiles))
        run_cmd(["gdalbuildvrt", "-q", "-input_file_list", str(lst), str(COP30_VRT)], capture_stdout=False, capture_stderr=False)
    return COP30_VRT


class Dem:
    """The API's elevation: the Italy DEM (10 m DTM) first, Copernicus
    GLO-30 (a 30 m DSM: tree tops in forest) where it has nothing.
    `last_src` says which answered the last call ("italy", "cop30", "mixed")."""

    def __init__(self):
        self.italy = _Raster(ITALY_DEM)
        self.cop = _Raster(cop30_vrt())
        self.last_src = ""

    def sample(self, lat, lon):
        """Elevation in metres at lat/lon arrays, NaN where neither DEM has data.

        Points inside the Italy DEM are read from it, the rest from Copernicus; `last_src` records
        which.
        """
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        b = self.italy.src.bounds
        inside = (lon > b.left) & (lon < b.right) & (lat > b.bottom) & (lat < b.top)
        out = np.full(lat.shape, np.nan)
        if inside.any():
            out[inside] = self.italy.sample(lat[inside], lon[inside])
        miss = ~np.isfinite(out)
        if miss.any():
            out[miss] = self.cop.sample(lat[miss], lon[miss])
        self.last_src = "italy" if not miss.any() else ("cop30" if miss.all() else "mixed")
        return out


# ---------------------------------------------------------------- gain


def hysteresis(ele, threshold, inclusive=False):
    """Climb and descent past a dead band: cumulativeGainLoss (trails, `>`,
    3 m) and ascentDescent (recordings, `>=`, 10 m)."""
    ele = np.asarray(ele, float)
    ele = ele[np.isfinite(ele)]
    up = down = 0.0
    if ele.size == 0:
        return up, down
    ref = ele[0]
    for e in ele:
        diff = e - ref
        if diff > threshold or (inclusive and diff >= threshold and threshold > 0):
            up += diff
            ref = e
        elif diff < -threshold or (inclusive and diff <= -threshold and threshold > 0):
            down -= diff
            ref = e
    return up, down


def fill_gaps(e):
    """fillElevationGaps: interior nan linear, ends held."""
    e = np.asarray(e, float)
    ok = np.isfinite(e)
    if not ok.any():
        return None
    idx = np.arange(e.size)
    return np.interp(idx, idx[ok], e[ok])


TRAIL_NOISE_M = 3  # trailPhysics.ts ELEV_NOISE_THRESHOLD_M
RECORD_STEP_M = 50  # climbRules.ts RECORDING_DEM_STEP_M (10 before 2026-10-18)
RECORD_BAND_M = 5  # climbRules.ts RECORDING_CLIMB_BAND_M (3 before 2026-10-18)
RECORD_APART_M = 40  # climbRules.ts RECORDING_DEM_APART_M (none before 2026-12-27)
RECORD_MAX_POINTS = 2000
PLAN_STEP_M = 50  # elevationSamplingController ELEVATION_STEP_M


def counted_samples(rs, apart_m):
    """climbRules.ts countedSamples: the indices of the first sample, each one
    `apart_m` or more from the last taken, and the end (the wander of a stop
    left out)."""
    keep = [0]
    for i in range(1, len(rs)):
        a, b = rs[keep[-1]], rs[i]
        if i == len(rs) - 1 or haversine_m(a[0], a[1], b[0], b[1]) >= apart_m:
            keep.append(i)
    return keep


def dem_gain(
    dem,
    segments,
    step_m=RECORD_STEP_M,
    threshold=RECORD_BAND_M,
    max_points=RECORD_MAX_POINTS,
    round_m=True,
    apart_m=RECORD_APART_M,
):
    """recordingClimb.demTrack: each segment resampled, sampled on the DEM
    (rounded to the metre, as the API answers), counted with the trails'
    hysteresis on the samples `apart_m` from each other (0: all of them, as a
    planned route's). (up, down) or None when a segment has no DEM."""
    up = down = 0.0
    any_ok = False
    for seg in segments:
        if len(seg) < 2:
            continue
        rs = resample(seg, step_m, max_points)
        if rs is None:
            continue
        e = fill_gaps(dem.sample(rs[:, 0], rs[:, 1]))
        if e is None:
            return None
        if round_m:
            e = np.round(e)
        if apart_m > 0:
            e = e[counted_samples(rs, apart_m)]
        u, d = hysteresis(e, threshold)
        up += u
        down += d
        any_ok = True
    return (up, down) if any_ok else None


ASCENT_THRESHOLD_M = 10  # track.ts
ELEVATION_HALF_WINDOW_M = 50  # track.ts


def recording_gain(segments):
    """track.ts trackStats on raw altitude: mean within 50 m (walked
    distance) of each point, then ascentDescent at 10 m (inclusive).
    Approximation: no fix filter, no Kalman smoothing of the distances and
    no `altitudeOutliers` (the app leaves out altitudes that cannot be real)."""
    alts = []
    for seg in segments:
        d = cumdist(seg)
        e = seg[:, 2]
        cs = np.concatenate([[0.0], np.cumsum(np.where(np.isfinite(e), e, 0.0))])
        cn = np.concatenate([[0], np.cumsum(np.isfinite(e))])
        lo = np.searchsorted(d, d - ELEVATION_HALF_WINDOW_M, "left")
        hi = np.searchsorted(d, d + ELEVATION_HALF_WINDOW_M, "right")
        n = cn[hi] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            alts.append((cs[hi] - cs[lo]) / n)
    if not alts:
        return None
    return hysteresis(np.concatenate(alts), ASCENT_THRESHOLD_M, inclusive=True)


def baro_reference_gain(seg_list, threshold=2.0, window_s=20):
    """The reference climb of a barometric track: altitude median-filtered
    over `window_s` (spikes, lap-button glitches), then a small dead band."""
    up = down = 0.0
    for seg in seg_list:
        e, t = seg[:, 2], seg[:, 3]
        ok = np.isfinite(e) & np.isfinite(t)
        if ok.sum() < 2:
            continue
        e, t = e[ok], t[ok]
        lo = np.searchsorted(t, t - window_s / 2, "left")
        hi = np.searchsorted(t, t + window_s / 2, "right")
        med = np.array([np.median(e[a:b]) for a, b in zip(lo, hi, strict=True)])
        u, d = hysteresis(med, threshold)
        up += u
        down += d
    return up, down


# ---------------------------------------------------------------- time


TOBLER_BASE_KMH = 6.0
FLAT_OVER_PEAK = math.exp(-1.83 * 0.05)
TOBLER_FLAT_KMH = TOBLER_BASE_KMH * FLAT_OVER_PEAK
DEFAULT_PACE_KMH = 3.8


TOBLER_STEEPNESS = 1.83  # shared/routing/tobler.ts (3.5 before 2026-10-18)


def tobler_mpm(slope, k=1.0, steepness=TOBLER_STEEPNESS):
    """calculateToblerSpeed: metres per minute."""
    s = np.clip(slope, -0.6, 0.6)
    return TOBLER_BASE_KMH * np.exp(-steepness * np.abs(s + 0.05)) * k * 1000 / 60


def predicted_minutes(d, e, pace_kmh=DEFAULT_PACE_KMH):
    """Moving minutes of a (d, e) profile: buildToblerProfile (k = 1: no
    grade or surface tags here) x paceMultFromKmh (walkTimes.ts: no fatigue)."""
    d, e = np.asarray(d, float), np.asarray(e, float)
    dx = np.maximum(0, np.diff(d))
    dy = np.diff(e)
    # tf uses the raw slope (the rounded `g` is for display only).
    slope = np.where(dx > 0.01, dy / np.where(dx > 0.01, dx, 1), 0)
    seg_min = dx / tobler_mpm(slope)
    pace_mult = TOBLER_FLAT_KMH / pace_kmh
    return float(np.sum(seg_min) * pace_mult)


def walking_minutes(d, e, rates=None):
    """Moving minutes of a (d, e) profile on the app's walking model
    (shared/routing/walkingModel.ts profileMinutes, 100 m pieces), at the
    given rates or the default hiker's."""
    r = rates or walking_model.DEFAULT_WALKING_RATES
    m = walking_model.profile_minutes(d, e, r)
    return float(m[-1]) if m.size else 0.0


def moving_mask(seg, window_s=60, min_speed=0.2, max_gap_s=300):
    """Per step: walking, not resting. A step is moving when the hiker gets
    at least `min_speed` m/s from it over the next `window_s` (REST_RADIUS
    spirit), and is not a recording gap."""
    t = seg[:, 3]
    d = cumdist(seg)
    n = len(seg)
    j = np.searchsorted(t, t + window_s, "left").clip(max=n - 1)
    span_t = t[j] - t
    span_d = haversine_m(seg[:, 0], seg[:, 1], seg[j, 0], seg[j, 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        fast = (span_t > 0) & (span_d / span_t >= min_speed)
    dt = np.diff(t)
    step_ok = (dt > 0) & (dt <= max_gap_s) & fast[:-1]
    return step_ok, dt, np.diff(d)
