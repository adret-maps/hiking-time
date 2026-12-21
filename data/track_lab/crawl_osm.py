"""
Crawl OpenStreetMap public GPS traces over the Italian mountains and keep the
original files of the ones walked at hiking speed (TRACK_CONSENSUS D3).

Per tile (0.25 deg, the trackpoints API's area cap): page through
`/api/0.6/trackpoints` (newest first, 5000 points a page, no elevation),
group the points of identifiable traces by trace id, and estimate each
trace's speed from them. The candidates (enough points, hiking speed) are
then downloaded as uploaded (`/trace/<id>/data`): only the original keeps
the device's elevation, its `creator` and any pressure extension.

Anonymised on arrival (TRACK_CONSENSUS D4): a trace is stored as a minimal
GPX (creator, pressure flag, lat/lon/ele/time; no name, description, author
or link), its first and last 200 m trimmed, under a salted hash of its id
(`work/salt`, never leaves this box). Usernames are never written: only a
salted hash of each (`uid`, same salt), so a hiker's traces can be grouped
for the cross-hike calibration test (`work/uploaders.jsonl`: hid -> uid).

Resumable: a tile with `work/discovery/<tile>.json` is complete and skipped;
a trace whose hash has a file in `raw/osm/` is not fetched again. One
request at a time, at most one a second (OSM API usage policy).

Usage:
    python data/track_lab/crawl_osm.py [--regions aosta,piemonte_n]
        [--max-pages 80] [--discover-only] [--limit-tiles N]
        [--uploaders-pass]   # re-page finished tiles for hid -> uid only
"""

import argparse
import hashlib
import json
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import tracklib as tl  # noqa: E402

sys.path.insert(0, str(ROOT.parent / "pipelines"))
from lib.geo import haversine_m as _haversine_lonlat  # noqa: E402

RAW = ROOT / "raw" / "osm"
WORK = ROOT / "work"
DISCOVERY = WORK / "discovery"
META = WORK / "osm_traces.jsonl"
LOG = WORK / "crawl.log"
SALT = WORK / "salt"
UPLOADERS = WORK / "uploaders.jsonl"
DISCOVERY_UID = WORK / "discovery_uid"

API = "https://api.openstreetmap.org/api/0.6/trackpoints"
DATA = "https://www.openstreetmap.org/trace/{id}/data"
USER_AGENT = "AdretTrackResearch/0.1 (+https://adret.it)"
NS = "{http://www.topografix.com/GPX/1/0}"

TILE_DEG = 0.25
PAGE_POINTS = 5000
MIN_INTERVAL_S = 1.0
MAX_FILE_BYTES = 60 * 1024 * 1024

# Regions in crawl order (lon_min, lat_min, lon_max, lat_max): the
# founder's valleys first, then the rest of the Italian Alps, then other
# mountains (the algorithms must not be tuned to one country).
REGIONS = {
    "aosta": (6.75, 45.45, 7.95, 45.95),
    "piemonte_n": (7.75, 45.6, 8.6, 46.45),
    "piemonte_w": (6.75, 44.1, 7.75, 45.45),
    "lombardia": (8.6, 45.8, 10.6, 46.6),
    "trentino_aa": (10.4, 45.7, 12.5, 47.1),
    "dolomiti_est": (12.5, 46.0, 13.8, 46.7),
    "ch_alps": (6.8, 45.9, 10.4, 46.9),
    "fr_alps": (5.8, 44.2, 7.0, 46.3),
    "at_tirol": (10.2, 46.8, 13.0, 47.5),
    "de_bavaria": (10.2, 47.3, 13.1, 47.7),
    "at_east": (13.0, 46.5, 15.5, 47.8),
    "si_julian": (13.4, 46.15, 14.8, 46.5),
    "apennines_n": (9.5, 44.0, 11.5, 44.6),
    "apennines_c": (12.8, 41.7, 14.2, 42.9),
    "pyrenees": (-1.0, 42.4, 2.5, 43.0),
    "tatra": (19.6, 49.1, 20.4, 49.35),
}

ITALY = {"aosta", "piemonte_n", "piemonte_w", "lombardia", "trentino_aa", "dolomiti_est", "apennines_n", "apennines_c"}

# Candidate filter on the trackpoints sample: enough points in the tile and
# a mean speed over the sampled steps a walker keeps (stops under 5 min
# included, longer gaps not).
MIN_POINTS = 150
MIN_SPEED_MPS = 0.3
MAX_SPEED_MPS = 2.2
MAX_STEP_GAP_S = 300

_last_request = 0.0
_BAD_XML = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def log(msg):
    """Print a timestamped line and append it to the crawl log."""
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def fetch(url, max_bytes=None, attempts=5):
    """GET with the polite interval and backoff on 429/5xx; bytes or None
    (404/403/too large)."""
    global _last_request
    for attempt in range(attempts):
        wait = _last_request + MIN_INTERVAL_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=120) as res:
                size = res.headers.get("Content-Length")
                if max_bytes and size and int(size) > max_bytes:
                    return None
                # read() with no size: a size of -1 leaks the chunked framing.
                body = res.read(max_bytes + 1) if max_bytes else res.read()
                if max_bytes and len(body) > max_bytes:
                    return None
                return body
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return None
            if e.code == 429 or e.code >= 500:
                time.sleep(30 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(30 * (attempt + 1))
    log(f"giving up on {url}")
    return None


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two (lat, lon) points."""
    return _haversine_lonlat((lon1, lat1), (lon2, lat2))


def parse_time(s):
    """Seconds since the epoch of an ISO-8601 UTC timestamp; fractions of a second are dropped."""
    # "2026-09-26T05:22:09Z"; seconds since epoch, enough for steps.
    return time.mktime(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S"))


def tiles(region):
    """Yield the (lon0, lat0, lon1, lat1) tiles of TILE_DEG that cover a region box."""
    lon0, lat0, lon1, lat1 = region
    lat = lat0
    while lat < lat1 - 1e-9:
        lon = lon0
        while lon < lon1 - 1e-9:
            yield (round(lon, 4), round(lat, 4), round(min(lon + TILE_DEG, lon1), 4), round(min(lat + TILE_DEG, lat1), 4))
            lon += TILE_DEG
        lat += TILE_DEG


def discover_tile(bbox, max_pages):
    """Identifiable traces seen in the tile: id -> sampled stats."""
    traces = {}
    pages = 0
    for page in range(max_pages):
        body = fetch(f"{API}?bbox={','.join(map(str, bbox))}&page={page}")
        pages += 1
        if body is None:
            break
        try:
            # User descriptions can carry control characters XML forbids.
            root = ET.fromstring(_BAD_XML.sub(b"", body))
        except ET.ParseError as e:
            log(f"page {page} of {bbox} unreadable ({e}); next page")
            continue
        n_page = 0
        for trk in root.iter(f"{NS}trk"):
            url = trk.findtext(f"{NS}url")
            pts_in_trk = 0
            stats = None
            if url and "/traces/" in url:
                tid = int(url.rsplit("/", 1)[1])
                stats = traces.setdefault(tid, {"id": tid, "n": 0, "dist_m": 0.0, "dt_s": 0.0, "first": None})
                m = re.search(r"/user/([^/]+)/traces/", url)
                if m and "user" not in stats:
                    stats["user"] = m.group(1)
            for seg in trk.iter(f"{NS}trkseg"):
                prev = None
                for pt in seg.iter(f"{NS}trkpt"):
                    pts_in_trk += 1
                    if stats is None:
                        continue
                    lat, lon = float(pt.get("lat")), float(pt.get("lon"))
                    t_s = pt.findtext(f"{NS}time")
                    t = parse_time(t_s) if t_s else None
                    stats["n"] += 1
                    if stats["first"] is None and t_s:
                        stats["first"] = t_s[:7]  # the month is enough
                    if prev and t is not None and prev[2] is not None:
                        dt = t - prev[2]
                        if 0 < dt <= MAX_STEP_GAP_S:
                            stats["dist_m"] += haversine_m(prev[0], prev[1], lat, lon)
                            stats["dt_s"] += dt
                    prev = (lat, lon, t)
            n_page += pts_in_trk
        if n_page < PAGE_POINTS:
            break
    return traces, pages


def is_candidate(s):
    """True when a trace has enough points and an average speed within the hiking range."""
    if s["n"] < MIN_POINTS or s["dt_s"] <= 0:
        return False
    v = s["dist_m"] / s["dt_s"]
    return MIN_SPEED_MPS <= v <= MAX_SPEED_MPS


def salt():
    """The secret salt of the anonymised ids; created on first use under work/."""
    if not SALT.exists():
        SALT.write_text(secrets.token_hex(16))
    return SALT.read_text().strip()


def anon_id(tid):
    """Salted SHA-256 (first 16 hex characters) of an OSM trace id, the stored file's name."""
    return hashlib.sha256(f"{salt()}:{tid}".encode()).hexdigest()[:16]


def anon_uid(user):
    """Salted hash of an OSM username (never stored in clear)."""
    return hashlib.sha256(f"{salt()}:user:{user}".encode()).hexdigest()[:16]


def record_uploaders(traces):
    """hid -> uid for every identifiable trace of a tile (stored or not)."""
    with UPLOADERS.open("a") as f:
        for s in traces.values():
            if s.get("user"):
                f.write(json.dumps({"hid": anon_id(s["id"]), "uid": anon_uid(s["user"])}) + "\n")


def stored(hid):
    """True when a trace with this anonymised id is already in the raw store."""
    return any(RAW.glob(f"{hid}*.gpx.gz"))


def store_anon(hid, body):
    """The upload as anonymised GPX; an archive with several tracks gives
    one file each. False when nothing usable is left."""
    wrote = False
    for k, blob in enumerate(tl.gpx_blobs(body)):
        tr = tl.trim_ends(tl.read_gpx_bytes(blob, hid))
        if sum(len(s) for s in tr.segments) < 50:
            continue
        tl.write_anon_gpx(tr, RAW / (f"{hid}.gpx.gz" if k == 0 else f"{hid}_{k}.gpx.gz"))
        wrote = True
    return wrote


def main():
    """CLI entry point: crawl the regions tile by tile, then download the hiking-speed candidates.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default=",".join(sorted(REGIONS, key=lambda r: r not in ITALY)))
    ap.add_argument("--max-pages", type=int, default=150)
    # Outside Italy the corpus checks that findings hold (D7): hundreds of
    # hikes, not thousands, so fewer pages (a page costs ~5 s of OSM's time).
    ap.add_argument("--max-pages-abroad", type=int, default=50)
    ap.add_argument("--discover-only", action="store_true")
    ap.add_argument("--limit-tiles", type=int, default=0)
    ap.add_argument("--uploaders-pass", action="store_true", help="re-page tiles crawled before uploaders were kept; no downloads")
    args = ap.parse_args()

    for d in (RAW, DISCOVERY, DISCOVERY_UID):
        d.mkdir(parents=True, exist_ok=True)
    skipped = RAW.parent / "osm_skipped.txt"
    skip = set(skipped.read_text().split()) if skipped.exists() else set()

    done_tiles = 0
    for region_name in args.regions.split(","):
        for bbox in tiles(REGIONS[region_name]):
            if args.limit_tiles and done_tiles >= args.limit_tiles:
                return
            key = "_".join(f"{v:.2f}" for v in bbox)
            marker = DISCOVERY / f"{key}.json"
            uid_marker = DISCOVERY_UID / f"{key}.json"
            done_tiles += 1
            max_pages = args.max_pages if region_name in ITALY else args.max_pages_abroad
            if args.uploaders_pass:
                if marker.exists() and not uid_marker.exists():
                    traces, pages = discover_tile(bbox, max_pages)
                    record_uploaders(traces)
                    uid_marker.write_text(json.dumps({"pages": pages, "identifiable": len(traces)}))
                    log(f"uploaders {region_name} {key}: {pages} pages, {len(traces)} identifiable")
                continue
            if marker.exists():
                continue
            traces, pages = discover_tile(bbox, max_pages)
            record_uploaders(traces)
            cands = [s for s in traces.values() if is_candidate(s)]
            fetched = 0
            if not args.discover_only:
                for s in cands:
                    hid = anon_id(s["id"])
                    if stored(hid) or hid in skip:
                        continue
                    body = fetch(DATA.format(id=s["id"]), max_bytes=MAX_FILE_BYTES)
                    try:
                        ok = body is not None and store_anon(hid, body)
                    except Exception as e:  # a broken upload is skipped, not fatal
                        log(f"unreadable trace {hid}: {e}")
                        ok = False
                    if not ok:
                        skip.add(hid)
                        with skipped.open("a") as f:
                            f.write(f"{hid}\n")
                        continue
                    with META.open("a") as f:
                        f.write(json.dumps({"hid": hid, "n": s["n"], "dist_m": round(s["dist_m"]), "dt_s": s["dt_s"], "month": s["first"], "tile": key, "region": region_name, "uid": anon_uid(s["user"]) if s.get("user") else None}) + "\n")
                    fetched += 1
            # Written last: a tile with a marker is complete (ids never stored).
            uid_marker.write_text(json.dumps({"pages": pages, "identifiable": len(traces)}))
            marker.write_text(json.dumps({"bbox": bbox, "region": region_name, "pages": pages, "identifiable": len(traces), "candidates": len(cands), "fetched": fetched}))
            log(f"{region_name} {key}: {pages} pages, {len(traces)} identifiable, {len(cands)} candidates, {fetched} fetched")


if __name__ == "__main__":
    main()
