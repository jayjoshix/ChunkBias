"""Independent enumeration of source actions, weighted slots and eliminated support."""

import csv
import gzip
import io
import json
from collections import Counter
from itertools import groupby

import numpy as np
import pytest
from conftest import digests
from hypothesis import given, settings
from hypothesis import strategies as st

from chunkbias.bias import compare, compare_mass, describe
from chunkbias.cli import main
from chunkbias.exposure import Trace
from chunkbias.exposure_io import load_traces
from chunkbias.pipeline import run
from chunkbias.rebalance import FILTERS, OBJECTIVES, ExposurePlan


def trace(s, task="task", revision="r", **kwargs):
    return Trace(0, bytes("HPU".index(x) for x in s), task, "test", revision, **kwargs)


def enumerate_slots(strings, k, mode, drop):
    occurrences = Counter()
    runs = {}
    windows = {}
    for j, s in enumerate(strings):
        for x, positions in groupby(range(len(s)), key=s.__getitem__):
            ids = list(positions)
            if x == "H":
                for i in ids:
                    runs[j, i] = (j, ids[0])
        for start, c in enumerate(s):
            seq = s[start : start + k]
            if c != "H" or (drop and len(seq) < k) or (mode == "strict" and seq != "H" * k):
                continue
            targets = {}
            for d, x in enumerate(seq):
                if x == "H":
                    targets[d] = (j, start + d)
                elif mode == "stop":
                    break
            occurrences.update(targets.values())
            windows[j, start] = targets
    return runs, windows, occurrences


@given(
    st.lists(st.text("HPU", min_size=1, max_size=22), max_size=4),
    st.integers(1, 26),
    st.sampled_from(FILTERS),
    st.booleans(),
)
@settings(max_examples=150, deadline=None)
def test_all_weights(strings, k, mode, drop):
    traces = [trace(s, str(i)) for i, s in enumerate(strings)]
    plan = ExposurePlan(traces, k, padding="drop" if drop else "clip")
    runs, windows, occ = enumerate_slots(strings, k, mode, drop)
    assert plan.counts[mode].tolist() == [occ[i] for i in runs]
    for objective in OBJECTIVES:
        w = plan.weights(objective, mode)
        assert np.isfinite(w.occurrence).all() and (w.occurrence >= 0).all()
        total = Counter()
        literal = []
        for key, targets in windows.items():
            values = w.window(*key)
            for d, v in enumerate(values):
                if d not in targets:
                    assert v == 0
                else:
                    total[targets[d]] += v
                    literal.append(v)
        assert set(total) == set(occ)
        assert sum(total.values()) == pytest.approx(float(bool(occ)))
        by_task = Counter(j for j, i in occ)
        by_run = Counter(runs[i] for i in occ)
        original = Counter(j for j, i in runs if j in by_task)
        for action, value in total.items():
            j = action[0]
            target = {
                "uniform-source-actions": 1 / len(occ),
                "uniform-interventions": 1 / (len(by_run) * by_run[runs[action]]),
                "uniform-tasks": 1 / (len(by_task) * by_task[j]),
                "preserve-task-distribution": original[j] / sum(original.values()) / by_task[j],
            }[objective]
            assert value == pytest.approx(target)
        row = describe(plan, mode, objective)
        if literal:
            assert row["occurrence_weight"]["p95"] == pytest.approx(np.percentile(literal, 95))
            assert row["action"]["effective"] <= len(occ)
            if objective == OBJECTIVES[0]:
                assert row["action"]["effective"] == pytest.approx(len(occ))
        else:
            assert row["occurrence_weight"]["max"] is None
            assert row["task_metrics"]["tv"] is None
        assert row["missing_actions"] == len(runs) - len(occ)


def test_later_run_and_clock_barriers():
    p = ExposurePlan([trace("HPHHH")], 3)
    assert p.counts["masked"].tolist() == [1, 2, 2, 3]
    assert p.counts["stop"].tolist() == [1, 1, 2, 3]
    assert [r["human_targets"] for r in describe(p)["lengths"]] == [1, 7]
    assert describe(p)["lengths"][1]["median_reuse"] == 2
    assert describe(p, "strict")["lengths"][0]["share"] == 0
    assert describe(p, "strict")["lengths"][0]["shift_pp"] == -25
    assert p.weights().window(0, 0).tolist() == [0.25, 0, 0.125]
    with pytest.raises(ValueError):
        p.weights().window(0, 1)
    gap = ExposurePlan([trace("HHH", breaks=(1,))], 2)
    assert gap.lengths.tolist() == [1, 2]
    assert gap.weights(strategy="stop").window(0, 0)[1] == 0
    with pytest.raises(ValueError):
        gap.weights(strategy="strict").window(0, 0)


def test_missing_groups_and_objective_equivalence():
    p = ExposurePlan([trace("HPHHH"), trace("HH", "b"), trace("H", "c"), trace("P", "d")], 2)
    assert np.array_equal(p.weights().mass, p.weights(OBJECTIVES[1]).mass)
    for objective, missing in zip(OBJECTIVES, [2 / 7, 1 / 7, 2 / 4, 1 / 3], strict=True):
        report = describe(p, "strict", objective)
        assert report["unreachable_mass"] == pytest.approx(missing)
        assert report["missing_tasks"] == [2]
        assert report["tasks"][2]["share"] == 0
        assert report["tasks"][3]["amplification"] is None
    assert describe(p, "strict", OBJECTIVES[1])["tasks"][0]["share"] == pytest.approx(4 / 6)
    assert describe(p, "strict", OBJECTIVES[0])["tasks"][0]["share"] == pytest.approx(3 / 5)
    assert describe(p, "strict")["task_metrics"]["tv"] == pytest.approx(1 / 7)
    for row in compare([trace("PUU")], [1, 8]):
        assert row["aggregate_mass"] == 0 and row["action"]["hhi"] is None
    assert describe(ExposurePlan([trace("HUH")], 3), "human")["unknown_targets"] == 1


def test_overlap_revision_and_manifest(tmp_path):
    clips = [
        trace("HHH", start=80),
        trace("HH", start=81),
        trace("H", "other", start=81),
        trace("H", revision="x", start=81),
    ]
    p = ExposurePlan(clips, 2)
    w = p.weights()
    assert p.frames.tolist() == [3, 1, 1]
    assert w.counts.tolist() == [1, 3, 4, 1, 1]
    assert w.window(1, 0)[0] == w.window(0, 0)[1] == pytest.approx(1 / 15)
    assert w.window(1, 1).tolist() == [0.05, 0]
    a, b = tmp_path / "a.gz", tmp_path / "b.gz"
    w.write(a)
    ExposurePlan(clips, 2).weights().write(b)
    assert a.read_bytes() == b.read_bytes()
    with pytest.raises(FileExistsError):
        w.write(a)
    data = json.loads(gzip.decompress(a.read_bytes()))
    assert data["runs"][0] == [0, 0, 80, 0.2, [1, 3, 4]]
    assert data["clips"][1] == [0, 0, 81, 2, []]
    assert len(data["tasks"]) == 3
    with pytest.raises(ValueError, match="Contradictory"):
        ExposurePlan([clips[0], trace("P", start=81)])
    with pytest.raises(ValueError, match="provenance"):
        ExposurePlan([Trace(0, b"\x00")])


def test_missing_sidecar_coordinates(make, tmp_path):
    out = tmp_path / "clips"
    run(make([True, False, True]), output=out)
    data = out / "frames.jsonl"
    data.write_text(data.read_text().replace('"source":', '"other":'))
    with pytest.raises(ValueError, match="provenance"):
        load_traces(out)


@pytest.mark.export
def test_repeat_extraction(make, tmp_path):
    pytest.importorskip("lerobot")
    from chunkbias.verify import verify

    root = make([False, True, False, True, True, False])
    first, second = tmp_path / "first", tmp_path / "second"
    run(root, output=first, lerobot=True)
    run(first, output=second, lerobot=True, pre=0, post=0)
    verify(first, second)
    traces = load_traces(second)[0]
    assert [(c.dataset, c.number, c.start) for c in traces] == [
        (str(root), 0, 1),
        (str(root), 0, 3),
    ]
    p = ExposurePlan(load_traces(first)[0] + traces, 4)
    assert p.frames.tolist() == [6] and p.lengths.tolist() == [1, 2]
    assert p.counts["masked"].tolist() == [2, 2, 4]


@pytest.mark.parametrize("size", [1, 100000])
def test_extremes(size):
    p = ExposurePlan([trace("H" * size)], 128)
    assert sum(p.counts["masked"]) == sum(min(i + 1, 128) for i in range(size))
    assert describe(p, "masked", OBJECTIVES[0])["action"]["effective"] == pytest.approx(size)


def test_shared_support():
    assert compare_mass([1, 0], [0, 1]) == dict(tv=1.0, js_bits=1.0, hhi=1.0, effective=1.0)
    assert compare_mass([1, 1], [1, 0])["js_bits"] == pytest.approx(0.31127812445913283)
    for x in ([1], [1, -1], [1, np.nan], [np.inf, 1]):
        with pytest.raises(ValueError):
            compare_mass([1, 2], x)
    assert compare_mass([1, 1], [1e-200, 1e200])["tv"] == 0.5


@given(st.lists(st.tuples(st.integers(0, 10**8), st.integers(0, 10**8)), min_size=1, max_size=50))
def test_distances(pairs):
    a, b = zip(*pairs, strict=True)
    x = compare_mass(a, b)
    if sum(a) and sum(b):
        for field in ("tv", "js_bits"):
            assert 0 <= x[field] <= 1
            assert x[field] == pytest.approx(compare_mass(b, a)[field])
        assert x["effective"] <= len(pairs)


def test_duration_and_length(make):
    data = load_traces(make([True, False, True, True, True]))[0]
    p = ExposurePlan(data, 2)
    assert [r["bucket"] for r in describe(p, exact=True)["lengths"]] == ["1", "3"]
    assert [r["runs"] for r in describe(p, seconds=[0.1, 0.3])["lengths"]] == [0, 1, 1]
    assert [r["runs"] for r in describe(p, buckets=[2, 3, 4])["lengths"]] == [1, 0, 1, 0]
    with pytest.raises(ValueError, match="timestamps"):
        describe(ExposurePlan([trace("HH")]), seconds=[0.5])
    for bad in ([0], [2, 1], [2, 2], [-1], [0.5]):
        with pytest.raises(ValueError):
            describe(p, buckets=bad)


def test_cli_formats_and_immutability(make, tmp_path, capsys):
    root = make([True, False, None, True, True])
    before = digests(root)
    args = ["exposure", str(root), "--horizons", "3", "--task-mix", "--length-bias"]
    assert main([*args, "--csv"]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert len(rows) == 27 and rows[0]["group_human_frames"] == "3"
    assert main(args) == 0 and "Unreachable" in capsys.readouterr().out
    args = ["rebalance", str(root), "--strategy", "strict", "--horizon", "3", "--json"]
    assert main([*args, "--manifest", str(tmp_path / "m")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["rows"][0]["unreachable_mass"] == 1
    assert report["warnings"]
    assert main([*args, "--manifest", str(root / "m")]) == 2
    assert main(["exposure", str(root), "--buckets", "1", "0"]) == 2
    assert digests(root) == before
