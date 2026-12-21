"""Small independent sample. Use the existing lab privacy and throttling rules."""

import csv
import json

import crawl_osm as c
from time_model_bench import WORK, log

DEST = WORK / "dwell_external"
BOXES = [
    (-3.25, 54.375, -3.0, 54.625),
    (-4.125, 53.0, -3.875, 53.25),
    (2.65, 45.45, 2.9, 45.7),
    (6.9, 47.95, 7.15, 48.2),
    (8.0, 47.8, 8.25, 48.05),
    (10.5, 51.65, 10.75, 51.9),
]


MORE = [
    (14.0, 50.85, 14.18, 51.0),
    (10.3, 47.35, 10.45, 47.5),
    (11.3, 47.4, 11.45, 47.55),
    (12.85, 47.5, 13.0, 47.65),
    (15.55, 50.65, 15.75, 50.8),
    (8.2, 48.45, 8.35, 48.6),
    (10.1, 47.25, 10.25, 47.4),
    (11.0, 47.35, 11.15, 47.5),
]

EAST = [
    (19.8, 49.12, 20.0, 49.3),
    (20.0, 49.1, 20.2, 49.3),
    (19.45, 49.5, 19.65, 49.68),
    (19.25, 49.0, 19.45, 49.2),
    (20.3, 48.85, 20.5, 49.05),
    (16.4, 50.35, 16.6, 50.55),
    (17.1, 50.0, 17.3, 50.2),
    (13.35, 48.9, 13.55, 49.1),
]


def fetch(boxes):
    """Download one recording per new uploader in the given boxes and write the manifest."""
    DEST.mkdir(exist_ok=True)
    c.RAW = DEST
    seen = {json.loads(s)["uid"] for s in c.UPLOADERS.read_text().splitlines()}
    # A single recording per new uploader, no model scores during collection.
    manifest = DEST / "manifest.csv"
    if manifest.exists():
        with manifest.open() as f:
            seen.update(u for _, u in csv.reader(f))
    with manifest.open("a") as f:
        for box in boxes:
            if len(manifest.read_text().splitlines()) >= 60:
                break
            traces, _ = c.discover_tile(box, 10)
            log(
                "Identifiable, hiking speed, new",
                len(traces),
                sum(c.is_candidate(v) for v in traces.values()),
                sum(
                    c.is_candidate(v)
                    and v.get("user") is not None
                    and c.anon_uid(v["user"]) not in seen
                    for v in traces.values()
                ),
            )
            count = 0
            for tid, stats in traces.items():
                if not stats.get("user") or not c.is_candidate(stats):
                    continue
                uid = c.anon_uid(stats["user"])
                hid = c.anon_id(tid)
                if uid in seen or c.stored(hid):
                    continue
                body = c.fetch(c.DATA.format(id=tid), c.MAX_FILE_BYTES, attempts=2)
                if body is None:
                    continue
                if c.store_anon(hid, body) and (DEST / f"{hid}.gpx.gz").exists():
                    csv.writer(f).writerow([hid, uid])
                    f.flush()
                    seen.add(uid)
                    count += 1
                if count >= 20 or len(manifest.read_text().splitlines()) >= 60:
                    break
            log("New uploaders", count)


if __name__ == "__main__":
    import sys

    fetch(EAST if "--east" in sys.argv else MORE if "--additional" in sys.argv else BOXES)
