"""Public data checks and manuscript regression tests."""

import json
import subprocess
from pathlib import Path

import pytest
from example import example

BASE = Path(__file__).resolve().parents[2]
PAPER = BASE / "research/walking-time"
DATA = PAPER / "data"


def test_model_and_fixed_cohort():
    assert example() == pytest.approx((110.2, 125.3), abs=0.05)
    result = json.loads((DATA / "dwell_test.json").read_text())
    for key, counts, medians in [
        ("first_pair", (440, 440), [10.50, 8.63]),
        ("chronological", (103, 358), [10.32, 7.98, 7.28, 6.97, 6.84]),
    ]:
        group = result[key]
        assert (group["hikers"], group["targets"]) == counts
        assert [c["median"] for c in group["cells"].values()] == pytest.approx(
            medians, abs=0.0051
        )


def test_paper_assets():
    assert len(list((PAPER / "tables").glob("*.tex"))) == 9
    assert len(list((PAPER / "figures").glob("*.pdf"))) == 6


def test_public_inventory():
    if not (BASE / ".git").exists():
        pytest.skip("Source archive without Git metadata")
    files = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=BASE)
        .decode()
        .split("\0")
    )
    for item in filter(None, files):
        path = Path(item)
        assert not (
            {"work", "raw", "personal", "salt", "discovery", ".venv"} & set(path.parts)
        )
        assert not (BASE / path).is_symlink()
        if path.parts[0] == "data":
            assert path.suffix == ".py"
        if path.suffix == ".json":
            assert path.parent in (Path("research/walking-time/data"), Path("examples"))


def test_aggregate_fields():
    def inspect(row):
        forbidden = {
            "lat",
            "lon",
            "hid",
            "uid",
            "user",
            "username",
            "track_id",
            "trace_id",
            "salt",
            "way_id",
        }
        assert not forbidden.intersection(row)
        for key in ("hikers", "uploaders", "training_uploaders", "prior_uploaders"):
            if key in row:
                counts = row[key] if isinstance(row[key], list) else [row[key]]
                assert min(counts) >= 10
        return row

    for folder in (DATA, BASE / "examples"):
        for path in folder.glob("*.json"):
            json.loads(path.read_text(), object_hook=inspect)
