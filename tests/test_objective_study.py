"""Offline checks on generated study data. No research archives required."""

import csv
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_grid(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from reproduce_objectives import grid

    with (ROOT / "docs/objectives.csv").open() as f:
        baseline = list(csv.DictReader(f))
    assert len(baseline) == 270
    for fresh, saved in zip(grid(), baseline, strict=True):
        assert fresh.pop("dataset") == saved.pop("dataset")
        assert fresh == pytest.approx({k: float(x) for k, x in saved.items()}, abs=1e-9)
        assert fresh["ones_source"] <= fresh["ones_occurrence"] + 1e-10


def test_embedded_data(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from reproduce_objectives import fixtures

    html = (ROOT / "docs/objectives.html").read_text(encoding="utf-8")
    embedded = json.loads(html.split("const data=", 1)[1].split(";\n", 1)[0])
    assert embedded["fixtures"] == fixtures()
    assert len(embedded["replay"]) == 270
    assert len(embedded["partition"]["rows"]) == 120
    assert len(embedded["exclusion"]) == 3


@pytest.mark.real
def test_pinned_objectives(monkeypatch):
    summaries = Path(os.environ.get("CHUNKBIAS_SUMMARIES", "artifacts/exposure-summaries"))
    if not summaries.exists() and "CHUNKBIAS_SUMMARIES" not in os.environ:
        pytest.skip("Fetch pinned summaries first")
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from reproduce_objectives import reproduce

    study = reproduce(summaries)
    assert [x["collateral"] for x in study["exclusion"]] == [2399, 70537, 210656]
    assert study["exclusion"][-1]["rules"]["zero_starts"]["unwanted_share"] == pytest.approx(
        0.2358604137
    )
    parts = study["partition"]
    assert (parts["used"], parts["pairs"]) == (506816, 26470975)
    for b, share in [(32, 0.294262), (1, 0.454305)]:
        sample = [r["short"] for r in parts["rows"] if r["b"] == b and r["schedule"] == "shuffle"]
        assert sum(sample) / len(sample) == pytest.approx(share, abs=0.000001)
