"""
Geometry helpers mirroring shared/geo (docs/done/LOCATION_CHECKS_2026-10.md
D5): the same constants and formulas as shared/geo/distance.ts and
shared/geo/degPad.ts, checked against the same parity fixtures
(shared/geo/fixtures/parity.json, data/tests/test_geo_parity.py).

Positions are (lon, lat) tuples, the order of shared/geo and GeoJSON.
Spherical Earth of radius EARTH_RADIUS_M (about 0.5 % from the ellipsoid,
fine for trail scale).
"""

import math

# Mean Earth radius (IUGG), metres. Same value as shared/geo/constants.ts.
EARTH_RADIUS_M = 6_371_008.8
# Web Mercator sphere radius (EPSG:3857), metres.
WEB_MERCATOR_R = 6_378_137.0
# Metres per degree of latitude (and of longitude at the equator).
M_PER_DEG_LAT = 111_320.0
# deg_pad: latitude cap (the cosine near the pole blows up) and margin.
DEG_PAD_LAT_CAP = 89.0
DEG_PAD_MARGIN = 1.01


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in metres between two (lon, lat) points.
    Clamped so near-antipodal points cannot turn it into NaN."""
    d_lat = math.radians(b[1] - a[1])
    d_lon = math.radians(b[0] - a[0])
    h = (math.sin(d_lat / 2) ** 2
         + math.cos(math.radians(a[1])) * math.cos(math.radians(b[1]))
         * math.sin(d_lon / 2) ** 2)
    h = min(1.0, max(0.0, h))
    return EARTH_RADIUS_M * 2 * math.atan2(math.sqrt(h), math.sqrt(1 - h))


def haversine_m_np(lat1, lon1, lat2, lon2):
    """Vectorised haversine for numpy arrays (or scalars), arguments in
    (lat, lon) order as the track lab and GPX code carry them. Same sphere
    (EARTH_RADIUS_M) as haversine_m."""
    import numpy as np

    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def bearing_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Initial great-circle bearing from a to b, degrees clockwise from true
    north in [0, 360)."""
    p1 = math.radians(a[1])
    p2 = math.radians(b[1])
    d_l = math.radians(b[0] - a[0])
    y = math.sin(d_l) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(d_l)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def destination(frm: tuple[float, float], bearing: float,
                dist_m: float) -> tuple[float, float]:
    """The (lon, lat) dist_m metres from frm along the great circle leaving it
    at `bearing` degrees; longitude normalised to [-180, 180)."""
    d = dist_m / EARTH_RADIUS_M
    th = math.radians(bearing)
    p1 = math.radians(frm[1])
    l1 = math.radians(frm[0])
    sin_p2 = min(1.0, max(-1.0, math.sin(p1) * math.cos(d)
                          + math.cos(p1) * math.sin(d) * math.cos(th)))
    p2 = math.asin(sin_p2)
    l2 = l1 + math.atan2(math.sin(th) * math.sin(d) * math.cos(p1),
                         math.cos(d) - math.sin(p1) * sin_p2)
    lon = math.degrees(l2)
    if lon < -180 or lon >= 180:
        lon = (lon + 180) % 360 - 180
    return (lon, math.degrees(p2))


def m_per_deg_lon(lat_deg: float) -> float:
    """Metres per degree of longitude at lat_deg."""
    return M_PER_DEG_LAT * math.cos(math.radians(lat_deg))


def deg_pad(radius_m: float, max_abs_lat_deg: float) -> float:
    """Degrees that cover radius_m metres in every direction around any point
    at or below max_abs_lat_deg (the geometry's furthest-from-equator
    latitude). A neighbour can sit up to the radius further poleward, so that
    margin is added before taking the cosine (as poi_link.degree_tolerance
    does)."""
    lat = min(abs(max_abs_lat_deg) + radius_m / M_PER_DEG_LAT, DEG_PAD_LAT_CAP)
    return radius_m / m_per_deg_lon(lat) * DEG_PAD_MARGIN


def locate_fraction_sql(line_expr: str, point_expr: str) -> str:
    """The metre-proportional fraction (0..1) along `line_expr` of the point
    nearest `point_expr`, both EPSG:4326 SQL expressions; the same SQL as
    shared/geo/sqlGeo.ts locateFractionSql (D1). Located in EPSG:3857, which
    is conformal, so over a trail's small latitude span the fraction tracks
    metres; a fraction of the raw degree line does not (a degree of longitude
    is shorter than one of latitude away from the equator). Multiply by a
    geodesic length to get metres. Interpolate only trusted SQL."""
    return (f"ST_LineLocatePoint(ST_Transform({line_expr}, 3857), "
            f"ST_Transform({point_expr}, 3857))")


def deg_pad_sql(radius_expr: str, geom_expr: str) -> str:
    """deg_pad() as SQL, the same text as shared/geo/sqlGeo.ts degPadSql: the
    latitude-correct degree pad covering `radius_expr` metres around every
    point of `geom_expr` (EPSG:4326), from its bbox's furthest-from-equator
    latitude. Use as the distance of a plain-geometry ST_DWithin (index
    friendly) before an exact geography test. Interpolate only trusted SQL."""
    r = f"({radius_expr})::float8"
    lat = (f"greatest(abs(ST_YMin({geom_expr})), abs(ST_YMax({geom_expr})))"
           f" + {r} / {M_PER_DEG_LAT:g}")
    return (f"({r} / ({M_PER_DEG_LAT:g} * cos(radians(least({lat}, "
            f"{DEG_PAD_LAT_CAP:g})))) * {DEG_PAD_MARGIN:g})")


def within_metres_sql(geom_expr: str, point_expr: str, metres_expr: str) -> str:
    """"`geom_expr` is within `metres_expr` metres of the point `point_expr`",
    both EPSG:4326; the same SQL as shared/geo/sqlGeo.ts withinMetresSql. An
    index-usable degree prefilter on `geom_expr` (deg_pad_sql), then a metre
    test in EPSG:3857 on the candidates (a Mercator unit is cos(lat) metres on
    the ground, at the point's latitude). `point_expr` must be a point. Keep
    `geom_expr` a bare indexed column. Interpolate only trusted SQL."""
    return (f"ST_DWithin({geom_expr}, {point_expr}, "
            f"{deg_pad_sql(metres_expr, point_expr)})\n"
            f"      AND ST_DWithin(ST_Transform({geom_expr}, 3857), "
            f"ST_Transform({point_expr}, 3857), ({metres_expr})::float8 / "
            f"cos(radians(ST_Y({point_expr}))))")
