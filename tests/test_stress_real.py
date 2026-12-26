"""Pinned public summary regressions. See examples/reproduce_stress.py."""

import os
from pathlib import Path

import pytest

from chunkbias.stress import analyze_stress


@pytest.mark.real
def test_paired_reference(monkeypatch):
    root = Path(os.environ.get("CHUNKBIAS_SUMMARIES", "artifacts/exposure-summaries"))
    if not root.exists() and "CHUNKBIAS_SUMMARIES" not in os.environ:
        pytest.skip("Fetch pinned summaries or set CHUNKBIAS_SUMMARIES")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from reproduce_stress import boundary_groups, pinned

    tasks, ts = pinned(root)
    report = analyze_stress(ts, [100], shifts=[-1, 1], modes=["coupled", "mask", "starts"])
    rows = [r for r in report["rows"] if r["scope"] == "pooled"]
    assert all((r["episodes"], r["runs"], r["human"]) == (2954, 6161, 461932) for r in rows)
    assert [(r["retained"], r["incorrect"], r["lost"], r["empty"]) for r in rows] == [
        (23172656, 26291, 412341, 0),
        (23172656, 390083, 412341, 0),
        (22803180, 20607, 390083, 5488),
        (23534721, 388356, 26291, 0),
        (23534721, 0, 28596, 0),
        (22803180, 0, 392411, 5488),
    ]
    for metric, value in [("occurrence", 14.837131), ("window", 36.36844), ("source", 1)]:
        assert rows[1][metric] / rows[0][metric] == pytest.approx(value)
    assert rows[2]["policy_exposed"] == 673
    assert rows[0]["tv"] == pytest.approx(rows[1]["tv"])
    assert len([r for r in report["rows"] if r["scope"] == "task"]) == 54
    fields = "shared introduced policy_start_pairs incorrect new_hh new_ph new_hp new_pp".split()
    assert [tuple(r[f] for f in fields) for r in rows[:2]] == [
        (22760315, 412341, 392411, 26291, 0, 386050, 19930, 6361),
        (22760315, 412341, 28596, 390083, 0, 22258, 383745, 6338),
    ]
    groups = boundary_groups(tasks, report["rows"])
    isolated = [g for g in groups if g["group"] == "isolated"]
    assert [(g["runs"], g["new_hp"] + g["new_pp"]) for g in isolated] == [
        (4945, 4945),
        (4945, 314354),
    ]
