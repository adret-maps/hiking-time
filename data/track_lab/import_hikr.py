"""
Import the hikr.org hikes of the Kaggle dataset "GPS recorded hikes from
hikr.org" (roccoli, CC0; raw/kaggle/gpx-tracks-from-hikr.org.csv, ~12,000
hikes, mostly Alpine) and anonymise each like the OSM crawl (D4): minimal
GPX, ends trimmed by 200 m, under a salted hash of its hikr id. Never kept:
the username (only its salted hash, into work/uploaders.jsonl, so one
hiker's hikes can be grouped), the hike's name, URL and text.

Kept per hike in work/hikr_meta.jsonl: hid, uid, hikr's difficulty grade
(T1..T6 and the like, as the hiker set it) and the start month.

Usage:
    python data/track_lab/import_hikr.py [--csv raw/kaggle/gpx-tracks-from-hikr.org.csv]
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import crawl_osm as c  # noqa: E402
import tracklib as tl  # noqa: E402

OUT = ROOT / "raw" / "hikr" / "anon"
META = ROOT / "work" / "hikr_meta.jsonl"
CREATOR = "hikr-kaggle-2019"


def main():
    """Read the Kaggle CSV and store every usable hike anonymised."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "raw" / "kaggle" / "gpx-tracks-from-hikr.org.csv"))
    args = ap.parse_args()
    c.WORK.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(10**9)
    stored = skipped = bad = 0
    with open(args.csv, newline="") as f, META.open("a") as meta, c.UPLOADERS.open("a") as up:
        for row in csv.DictReader(f):
            hid = c.anon_id(f"hikr:{row['_id']}")
            if (OUT / f"{hid}.gpx.gz").exists():
                skipped += 1
                continue
            try:
                tr = tl.trim_ends(tl.read_gpx_bytes(row["gpx"].encode(), hid, "hikr"))
            except Exception as e:  # a broken file is skipped, not fatal
                c.log(f"hikr: unreadable {hid}: {e}")
                bad += 1
                continue
            if sum(len(s) for s in tr.segments) < 50:
                bad += 1
                continue
            tr.creator = CREATOR
            tl.write_anon_gpx(tr, OUT / f"{hid}.gpx.gz")
            uid = c.anon_uid(f"hikr:{row['user']}") if row.get("user") else None
            meta.write(json.dumps({"hid": hid, "uid": uid, "difficulty": row.get("difficulty") or None, "month": (row.get("start_time") or "")[:7] or None}) + "\n")
            if uid:
                up.write(json.dumps({"hid": hid, "uid": uid}) + "\n")
            stored += 1
            if stored % 1000 == 0:
                c.log(f"hikr: {stored} stored")
    c.log(f"hikr: done, {stored} stored, {skipped} already there, {bad} unusable")


if __name__ == "__main__":
    main()
