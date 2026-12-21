"""Per-region counts of the OSM trace crawl, from its logs (work/crawl*.out), for the paper.

Each tile line of crawl_osm.py reads "<time> <region> <tile>: N pages, I identifiable,
C candidates, F fetched"; the first crawl (October 2026) logged the same as two lines,
"N pages, I identifiable traces" then "C candidates, F fetched". A tile crawled twice keeps
its last identifiable and candidate counts; fetched traces are summed over passes, since a
pass only downloads traces not yet stored (salted-hash names), so that sum is exact.
Identifiable traces are counted per tile, so a trace crossing two tiles counts twice.
Writes <dir>/crawl.json (aggregates only, no trace ids).
"""
import argparse
import json
import re
from pathlib import Path

WORK = Path(__file__).resolve().parent / "work"
NEW = re.compile(r"^(\S+) (\w+) (\S+): \d+ pages, (\d+) identifiable, (\d+) candidates, (\d+) fetched")
OLD_SEEN = re.compile(r"^(\S+) (\w+) (\S+): \d+ pages, (\d+) identifiable traces")
OLD_KEPT = re.compile(r"^(\S+) (\w+) (\S+): (\d+) candidates, (\d+) fetched")


def counts():
    """Region -> tiles, identifiable, candidates, fetched, first and last day crawled."""
    tiles = {}  # (region, tile) -> {"identifiable", "candidates", "fetched", "days"}
    for log in sorted(WORK.glob("crawl*.out")):
        for line in log.read_text(encoding="utf-8").splitlines():
            if m := NEW.match(line):
                t, region, tile, ident, cand, fetched = m.groups()
            elif m := OLD_SEEN.match(line):
                t, region, tile, ident = m.groups()
                r = tiles.setdefault((region, tile), {"fetched": 0, "days": set()})
                r["identifiable"] = int(ident)
                r["days"].add(t[:10])
                continue
            elif m := OLD_KEPT.match(line):
                t, region, tile, cand, fetched = m.groups()
                ident = None
            else:
                continue
            r = tiles.setdefault((region, tile), {"fetched": 0, "days": set()})
            if ident is not None:
                r["identifiable"] = int(ident)
            r["candidates"] = int(cand)
            r["fetched"] += int(fetched)
            r["days"].add(t[:10])
    out = {}
    for (region, _), r in tiles.items():
        o = out.setdefault(region, {"tiles": 0, "identifiable": 0, "candidates": 0, "fetched": 0,
                                    "first": "9999", "last": "0000"})
        o["tiles"] += 1
        for k in ("identifiable", "candidates", "fetched"):
            o[k] += r.get(k, 0)
        o["first"], o["last"] = min(o["first"], *r["days"]), max(o["last"], *r["days"])
    return out


def main():
    """Write crawl.json into the folder given by --paper."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--paper", required=True, help="folder for crawl.json")
    a = ap.parse_args()
    path = Path(a.paper) / "crawl.json"
    path.write_text(json.dumps({"source": "data/track_lab/crawl_counts.py", "regions": counts()},
                               indent=1) + "\n", encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
