"""
Import the OSM GPS planet dump of 2013-04-09 (TRACK_CONSENSUS_2026-10,
phase 1) without unpacking it: stream the .tar.xz, read metadata.xml (it
comes first), keep the identifiable traces that start inside a crawl region,
anonymise each like the live crawl (D4) under the same salted hash, so a
trace already crawled is not stored twice.

The dump re-exported every trace ("OSM gpx_dump.py"): elevation and time
survive, the device name and pressure values do not. Its traces are never a
barometric reference (D2); they serve walking time and consensus (phase 3).

Usage:
    python data/track_lab/import_dump2013.py [--dump raw/dump2013/gpx-planet-2013-04-09.tar.xz]
    python data/track_lab/import_dump2013.py --uploaders-only [--dump <path or URL>]
        hid -> salted uploader hash for the traces already imported, into
        work/uploaders.jsonl. metadata.xml is the archive's first member, so
        from the URL only the head of the dump is downloaded.
"""

import argparse
import json
import sys
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import crawl_osm as c  # noqa: E402
import tracklib as tl  # noqa: E402

OUT = ROOT / "raw" / "dump2013" / "anon"
CREATOR = "osm-gpx-dump-2013"
DUMP_URL = "https://planet.openstreetmap.org/gps/gpx-planet-2013-04-09.tar.xz"


def uploaders_only(dump):
    """Stream the dump up to metadata.xml; hid -> uid of the imported traces."""
    have = {p.name.split(".")[0].split("_")[0] for p in OUT.glob("*.gpx.gz")}
    if dump.startswith("http"):
        src = urllib.request.urlopen(urllib.request.Request(dump, headers={"User-Agent": c.USER_AGENT}), timeout=120)
        tar = tarfile.open(fileobj=src, mode="r|xz")
    else:
        tar = tarfile.open(dump, "r|xz")
    n = 0
    keys_logged = False
    with tar, c.UPLOADERS.open("a") as out:
        for m in tar:
            if not m.name.endswith("metadata.xml"):
                continue
            for _, el in ET.iterparse(tar.extractfile(m), events=("end",)):
                if el.tag == "gpxFile":
                    if not keys_logged:
                        c.log(f"dump2013 metadata attributes: {sorted(el.keys())}")
                        keys_logged = True
                    user = el.get("user") or el.get("uid")
                    tid = el.get("id")
                    if user and tid:
                        hid = c.anon_id(int(tid))
                        if hid in have:
                            out.write(json.dumps({"hid": hid, "uid": c.anon_uid(user)}) + "\n")
                            n += 1
                    el.clear()
            break
    c.log(f"dump2013: uploaders for {n} of {len(have)} imported traces")


def in_regions(lat, lon):
    """True when a point falls inside any crawl region box."""
    return any(x0 <= lon <= x1 and y0 <= lat <= y1 for x0, y0, x1, y1 in c.REGIONS.values())


def wanted_ids(fileobj):
    """Ids of traces starting in a region, from the streamed metadata.xml
    (usernames are read past, never kept)."""
    ids = set()
    for _, el in ET.iterparse(fileobj, events=("end",)):
        if el.tag == "gpxFile":
            try:
                lat, lon = float(el.get("lat")), float(el.get("lon"))
            except (TypeError, ValueError):
                lat = lon = None
            if lat is not None and in_regions(lat, lon) and el.get("visibility") in ("identifiable", "public"):
                ids.add(int(el.get("id")))
            el.clear()
    return ids


def main():
    """CLI entry point: stream the planet dump and store the anonymised traces of the crawl regions.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=str(ROOT / "raw" / "dump2013" / "gpx-planet-2013-04-09.tar.xz"))
    ap.add_argument("--uploaders-only", action="store_true")
    args = ap.parse_args()
    c.WORK.mkdir(exist_ok=True)
    if args.uploaders_only:
        dump = args.dump if Path(args.dump).exists() else DUMP_URL
        return uploaders_only(dump)
    OUT.mkdir(parents=True, exist_ok=True)
    ids = None
    stored = skipped = seen = 0
    with tarfile.open(args.dump, "r|xz") as tar:
        for m in tar:
            if m.name.endswith("metadata.xml"):
                ids = wanted_ids(tar.extractfile(m))
                c.log(f"dump2013: {len(ids)} traces start in the regions")
                continue
            if not m.isfile() or "/identifiable/" not in m.name or not m.name.endswith(".gpx"):
                continue
            if ids is None:
                raise SystemExit("dump2013: no metadata.xml before the first trace, cannot tell the regions")
            seen += 1
            if seen % 50000 == 0:
                c.log(f"dump2013: {seen} files scanned, {stored} stored")
            tid = int(Path(m.name).stem)
            if tid not in ids:
                continue
            hid = c.anon_id(tid)
            if c.stored(hid) or any(OUT.glob(f"{hid}*.gpx.gz")):
                skipped += 1
                continue
            try:
                tr = tl.trim_ends(tl.read_gpx_bytes(tar.extractfile(m).read(), hid))
            except Exception as e:  # a broken file is skipped, not fatal
                c.log(f"dump2013: unreadable {hid}: {e}")
                continue
            if sum(len(s) for s in tr.segments) < 50:
                continue
            tr.creator = CREATOR
            tl.write_anon_gpx(tr, OUT / f"{hid}.gpx.gz")
            stored += 1
    c.log(f"dump2013: done, {seen} scanned, {stored} stored, {skipped} already crawled")


if __name__ == "__main__":
    main()
