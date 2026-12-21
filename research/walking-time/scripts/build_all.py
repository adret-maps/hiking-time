"""Rebuild all nine tables and six figures from the deposited results."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dwell_results
import extended
import table5_crawl
from common import FIGURES, TABLES

if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    for module in (table5_crawl, dwell_results, extended):
        module.main()
        print("Built", module.__name__)
