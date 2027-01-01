"""Regression traces and independent literal enumeration of the direct loss."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from chunkbias.audit import audit, read_trace
from chunkbias.cli import main

FIXTURES = Path(__file__).resolve().parents[1] / "examples/objectives"


def trace(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


@pytest.mark.parametrize(
    "name,occurrence,scale,weighted_loss",
    [
        ("masked", 1 / 6, 0, 2 / 3),
        ("cropped", 1 / 6, 0, 2 / 3),
        ("weights", 1 / 2, 0, 1),
        ("scale", 0, 1, 1),
        ("equal", 0, 0, 1 / 2),
    ],
)
def test_review(name, occurrence, scale, weighted_loss):
    result = audit(trace(name))
    diff = result["comparisons"]["pooled_to_provided"]
    assert diff["source_tv"] == 0
    assert diff["occurrence_tv"] == pytest.approx(occurrence)
    assert diff["hidden_tv"] == pytest.approx(occurrence)
    assert diff["scale_delta"] == scale
    assert result["objectives"]["pooled"]["loss"] == 0.5
    assert result["objectives"]["provided"]["loss"] == pytest.approx(weighted_loss)
    assert (diff["example"] is None) == (name == "equal")
    assert len(result["comparisons"]) == 3


@given(
    st.lists(
        st.lists(
            st.tuples(st.lists(st.integers(-1, 3), min_size=1, max_size=5), st.integers(0, 5)),
            min_size=1,
            max_size=4,
        ),
        min_size=1,
        max_size=4,
    )
)
def test_oracle(groups):
    # Independently enumerate active slots with rational arithmetic, including duplicates.
    data = dict(lengths={"ep": 4}, groups=[], scales=[])
    oracle = {k: [] for k in ("pooled", "window", "provided", "explicit")}
    for g, group in enumerate(groups):
        draws = []
        data["groups"].append(draws)
        data["scales"].append(g + 1)
        total = sum(t >= 0 for ids, _ in group for t in ids)
        for ids, w in group:
            valid = sum(t >= 0 for t in ids)
            draws.append(
                dict(
                    source="ep",
                    start=0,
                    ids=[None if t < 0 else t for t in ids],
                    mask=[t >= 0 for t in ids],
                    weight=w,
                    explicit=[t + 1 for t in ids],
                )
            )
            for t in ids:
                if t >= 0:
                    for k, raw in zip(
                        oracle,
                        [
                            Fraction(1, total),
                            Fraction(1, len(group) * valid),
                            Fraction(w, len(group) * valid),
                            Fraction(t + 1),
                        ],
                        strict=True,
                    ):
                        oracle[k].append((t, raw * (g + 1)))
    report = audit(data)
    totals = {k: sum(w for _, w in values) for k, values in oracle.items()}
    for k, value in totals.items():
        assert report["objectives"][k]["total"] == pytest.approx(float(value))
    for a, b in combinations(oracle, 2):
        diff = report["comparisons"][a + "_to_" + b]
        if not totals[a] or not totals[b]:
            assert diff["source_tv"] is diff["occurrence_tv"] is diff["hidden_tv"] is None
            continue
        by_source = defaultdict(Fraction)
        occ = 0
        for (t, x), (_, y) in zip(oracle[a], oracle[b], strict=True):
            delta = y / totals[b] - x / totals[a]
            by_source[t] += delta
            occ += abs(delta) / 2
        assert diff["occurrence_tv"] == pytest.approx(float(occ))
        assert diff["source_tv"] == pytest.approx(float(sum(map(abs, by_source.values())) / 2))


def test_empty_and_inactive():
    d = trace("weights")
    d["groups"][0][1].update(mask=[False, False], ids=[2, None], offsets=[-1, 5])
    d["lengths"]["episode"] = 4
    events = []
    r = audit(d, emit=events.append)
    assert (r["absent"], r["inactive_only"], r["zero_weight_slots"]) == (1, 1, 2)
    assert r["objectives"]["provided"]["zero_active"] == 2
    assert r["objectives"]["provided"]["focus_share"] is None
    assert r["objectives"]["window"]["total"] == 0.5
    assert events[-1]["offset"] == 5 and events[-1]["frame"] is None
    d["groups"][0][0]["mask"] = [False, False]
    assert all(v["loss"] == 0 for v in audit(d)["objectives"].values())


@pytest.mark.parametrize(
    "patch",
    [
        dict(weight=True),
        dict(weight=-1),
        dict(weight=float("inf")),
        dict(mask=[0, 1]),
        dict(start=2),
        dict(source="bad"),
        dict(ids=[None, 1]),
        dict(ids=[0, False]),
        dict(mask=[True]),
        dict(errors=[float("nan"), 0]),
        dict(explicit=[1, -1]),
        dict(dim_mask=[True]),
        dict(offsets=[0.0, 1]),
    ],
)
def test_invalid(patch):
    d = trace("equal")
    d["groups"][0][0].update(patch)
    with pytest.raises(ValueError):
        audit(d)


def test_streaming(tmp_path, capsys):
    d = trace("masked")
    path = tmp_path / "input.ndjson"
    slots = tmp_path / "slots.ndjson"
    header = dict(d, group_count=1)
    group = header.pop("groups")[0]
    path.write_text(json.dumps(header) + "\n" + json.dumps(group))
    with read_trace(path) as source:
        assert audit(source) == audit(d)
    assert main(["audit", str(path), "--slots", str(slots), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["groups"] == 1
    events = [json.loads(s) for s in slots.read_text().splitlines()]
    assert len(events) == 6 and events[1]["coefficients"]["pooled"] == 0.25
    assert events[0]["active"] is False
    path.write_text(json.dumps(header))
    assert main(["audit", str(path)]) == 2


@pytest.mark.parametrize(
    "name,gate,code",
    [
        ("masked", "source-tv", 0),
        ("masked", "occurrence-tv", 1),
        ("cropped", "occurrence-tv", 1),
        ("scale", "occurrence-tv", 0),
        ("scale", "scale-delta", 1),
        ("weights", "occurrence-tv", 1),
        ("equal", "occurrence-tv", 0),
        ("equal", "focus", 1),
    ],
)
def test_gates(name, gate, code, capsys):
    args = ["audit", str(FIXTURES / f"{name}.json"), "--json", "--max-" + gate, "0"]
    assert main(args) == 2
    capsys.readouterr()
    assert main([*args, "--reference", "pooled", "--candidate", "provided"]) == code
    assert bool(json.loads(capsys.readouterr().out)["check"]["failures"]) == bool(code)


def test_invalid_contract(tmp_path):
    d = trace("masked")
    for row in d["groups"][0]:
        row["weight"] = 0
    path = tmp_path / "input.json"
    path.write_text(json.dumps(d))
    args = ["audit", str(path), "--reference", "provided", "--candidate", "pooled"]
    assert main([*args, "--max-source-tv", "1"]) == 2
    assert main([*args, "--max-scale-delta", "0.9"]) == 1
    assert main([*args, "--max-scale-delta", "nan"]) == 2
    path.write_text('{"groups":[], "groups":[]}')
    assert main(args) == 2


def test_registry_and_copies(tmp_path):
    data = trace("two-windows")
    data["origins"] = {
        k: dict(dataset="test", revision="pinned", episode=i, task="") for i, k in enumerate("ab")
    }
    events = []
    report = audit(data, emit=events.append)
    assert report["provenance"] == "original"
    assert events[1]["origin"]["episode"] == 0 and events[4]["origin"]["episode"] == 1
    assert report["comparisons"]["pooled_to_window"]["source_deltas"][0]["delta"] == pytest.approx(
        1 / 12
    )
    data["origins"]["b"]["episode"] = 0
    with pytest.raises(ValueError, match="single source"):
        audit(data)
    data["origins"]["a"]["revision"] = "main"
    with pytest.raises(ValueError, match="revision"):
        audit(data)
    path = tmp_path / "slots.ndjson"
    assert (
        main(["audit", str(FIXTURES / "masked.json"), "--require-provenance", "--slots", str(path)])
        == 2
    )
    assert not path.exists()


def test_explicit_objective():
    data = trace("two-windows")
    for s in data["groups"][0]:
        s["explicit"] = [0.25 if m else 0 for m in s["mask"]]
    result = audit(data)
    assert len(result["comparisons"]) == 6
    assert result["objectives"]["explicit"]["total"] == 1.5
    assert result["comparisons"]["pooled_to_explicit"]["occurrence_tv"] == 0
    data["groups"][0][0]["explicit"][3] = 0.1
    with pytest.raises(ValueError, match="masked"):
        audit(data)


def test_recorded_branch():
    data = trace("exclusion")
    data["observed"] = "provided"
    with pytest.raises(ValueError, match="observed"):
        audit(data)
    data["observed"] = "pooled"
    assert audit(data)["observed"] == "pooled"


@pytest.mark.parametrize(
    "patch",
    [
        {"scales": [-1]},
        {"scales": []},
        {"scales": [True]},
        {"group_count": 2},
        {"dimensions": False},
        {"mask_dimensions": True},
        {"groups": [[]]},
        {"focus": [["episode", 10]]},
        {"origins": {}},
        {"schema": "unknown"},
    ],
)
def test_reject_header(patch):
    with pytest.raises(ValueError):
        audit(dict(trace("masked"), **patch))


@pytest.mark.parametrize(
    "args",
    [
        ["audit", "trace", "--max-occurrence-tv", "0", "--max-occurrence-tv", "1"],
        ["audit", "trace", "--candidate", "provided", "--candidate", "window"],
        [
            "partition",
            "trace",
            "--reducer",
            "provided",
            "--reducer",
            "pooled",
            "--batch-size",
            "2",
            "--outer",
            "mean",
        ],
        ["exclude", "trace", "rows", "--max-collateral", "0", "--max-collateral", "2"],
    ],
)
def test_duplicate_contract_option(args, capsys):
    with pytest.raises(SystemExit) as stop:
        main(args)
    assert stop.value.code == 2
    assert "specify only once" in capsys.readouterr().err


def test_focus_contract_uses_candidate(tmp_path):
    p = tmp_path / "input.json"
    d = trace("two-windows")
    p.write_text(json.dumps(d))
    args = ["audit", str(p), "--max-focus", "0.4"]
    assert main([*args, "--reference", "window", "--candidate", "pooled"]) == 0
    assert main([*args, "--reference", "pooled", "--candidate", "window"]) == 1
    del d["focus"]
    p.write_text(json.dumps(d))
    assert main([*args, "--reference", "window", "--candidate", "pooled"]) == 2
    assert main([*args, "--reference", "window", "--candidate", "explicit"]) == 2


@pytest.mark.parametrize("tiny", ["1e-400", "5e-324"])
def test_nonzero_weight_cannot_disappear(tmp_path, tiny):
    d = trace("two-windows")
    d["groups"][0][0]["weight"] = "tiny"
    p = tmp_path / "trace.json"
    p.write_text(json.dumps(d).replace('"tiny"', tiny))
    assert (
        main(
            [
                "audit",
                str(p),
                "--reference",
                "pooled",
                "--candidate",
                "provided",
                "--max-focus",
                "0",
            ]
        )
        == 2
    )
