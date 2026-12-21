"""Table 5 (appendix): the OpenStreetMap trace crawl by region, from data/crawl.json."""
import json

from common import ROOT, write_table

CRAWL = ROOT / "data" / "crawl.json"
NAMES = {
    "aosta": "Aosta Valley", "piemonte_n": "Piedmont north", "piemonte_w": "Piedmont west",
    "lombardia": "Lombardy Alps", "trentino_aa": "Trentino-South Tyrol",
    "dolomiti_est": "Eastern Dolomites", "apennines_n": "Northern Apennines",
    "apennines_c": "Central Apennines", "ch_alps": "Swiss Alps", "fr_alps": "French Alps",
    "at_tirol": "Tyrol (AT)", "de_bavaria": "Bavarian Alps", "at_east": "Eastern Austria",
    "si_julian": "Julian Alps (SI)",
}


def main():
    """Build tables/table5_crawl.md and .tex."""
    regions = json.loads(CRAWL.read_text(encoding="utf-8"))["regions"]
    head = ["Region", "Tiles", "Identifiable", "Walking candidates", "Downloaded", "Crawled"]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * 4 + "---|"]
    tot = {k: 0 for k in ("tiles", "identifiable", "candidates", "fetched")}
    for key, r in regions.items():
        days = r["first"] if r["first"] == r["last"] else f"{r['first']} to {r['last']}"
        lines.append(f"| {NAMES.get(key, key)} | {r['tiles']} | {r['identifiable']:,} | "
                     f"{r['candidates']:,} | {r['fetched']:,} | {days} |")
        for k in tot:
            tot[k] += r[k]
    lines.append(f"| **Total** | {tot['tiles']} | {tot['identifiable']:,} | "
                 f"{tot['candidates']:,} | {tot['fetched']:,} | |")
    note = ("\nTiles of 0.25°, up to 50-150 pages of trackpoints each through the OSM API. "
            "Identifiable: public traces with a known uploader, counted per tile (a trace "
            "crossing tiles counts more than once). Walking candidates: at least 150 points "
            "and a walking speed (0.3-2.2 m/s). Downloaded: candidates not already stored, "
            "each kept once under a salted hash.\n")
    write_table("table5_crawl", "\n".join(lines) + "\n" + note)


if __name__ == "__main__":
    main()
