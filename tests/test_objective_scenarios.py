"""Independent enumeration of schedules and all safe start subsets."""

import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from chunkbias.cli import main
from chunkbias.exclusion import exclusion, interval_exclusion
from chunkbias.partition import partition, schedule

ROOT = Path(__file__).resolve().parents[1] / "examples/objectives"


@given(
    st.lists(st.integers(0, 6), min_size=1, max_size=17),
    st.integers(1, 4),
    st.integers(1, 3),
    st.booleans(),
    st.sampled_from(["sum", "mean", "valid"]),
)
def test_schedule_literal(valid, micro, steps, bucket, outer):
    batch = micro * steps
    weights = [i % 3 for i in range(len(valid))]
    arms, groups = schedule(
        valid, batch_size=batch, accumulation=steps, outer=outer, bucket=bucket, weights=weights
    )
    indices = list(range(len(valid)))
    if bucket:
        indices.sort(key=valid.__getitem__)
    updates = list(itertools.batched(indices, batch))
    ordinal = 0
    for update in updates:
        pieces = list(itertools.batched(update, micro))
        for piece in pieces:
            for i in piece:
                assert groups[i] == ordinal
                if not valid[i]:
                    continue
                factor = 1 / len(updates)
                if outer == "mean":
                    factor /= len(pieces)
                active = sum(valid[j] for j in (update if outer == "valid" else piece))
                assert arms["pooled"][i] == pytest.approx(factor / active)
                if outer != "valid":
                    assert arms["window"][i] == pytest.approx(factor / len(piece) / valid[i])
                    assert arms["provided"][i] == pytest.approx(
                        factor * weights[i] / len(piece) / valid[i]
                    )
            ordinal += 1


@pytest.mark.parametrize("outer,loss,scale", [("sum", 4, 2), ("mean", 2, 1), ("valid", 13 / 6, 1)])
def test_accumulation(outer, loss, scale):
    data = json.loads((ROOT / "two-windows.json").read_text())
    r = partition(data, batch_size=2, accumulation=2, outer=outer)
    arm = r["objectives"]["scheduled"]
    assert arm["total"] == scale
    assert arm["loss"] == pytest.approx(loss)
    assert r["comparisons"]["pooled_to_scheduled"]["occurrence_tv"] == pytest.approx(
        0 if outer == "valid" else 1 / 6
    )


@pytest.mark.parametrize("batch,steps,outer", [(3, 2, "mean"), (0, 1, "sum"), (4, 1, "unknown")])
def test_bad_schedule(batch, steps, outer):
    with pytest.raises(ValueError):
        schedule([1, 2], batch_size=batch, accumulation=steps, outer=outer)


def literal(columns, forbidden):
    best = set()
    for bits in itertools.product([False, True], repeat=len(columns)):
        rows = set().union(*(s for s, keep in zip(columns, bits, strict=True) if keep))
        if not rows & forbidden:
            if len(rows) > len(best):
                best = rows
    return best


def test_all_small_intervals():
    for n in range(1, 6):
        for h in range(1, n + 1):
            cols = [set(range(i, min(n, i + h))) for i in range(n)]
            for flags in itertools.product([False, True], repeat=n):
                marked = set(np.flatnonzero(flags))
                r = interval_exclusion(list(map(len, cols)), flags)
                best = literal(cols, marked)
                assert r["max_retained"] == len(best)
                assert set(r["lost_examples"]) == set(range(n)) - marked - best
                assert r["collateral"] == n - len(marked) - len(best)
                assert r["feasible"] == (len(best) == n - len(marked))


@given(
    st.lists(
        st.tuples(st.integers(0, 3), st.lists(st.integers(-1, 3), min_size=1, max_size=5)),
        min_size=1,
        max_size=7,
    )
)
def test_repeated_start_columns(records):
    columns = [set() for _ in range(4)]
    group = []
    for start, ids in records:
        columns[start].update(i for i in ids if i >= 0)
        group.append(
            dict(source="s", start=start, ids=[max(0, i) for i in ids], mask=[i >= 0 for i in ids])
        )
    result = exclusion(dict(lengths={"s": 4}, groups=[group]), [["s", 1]])
    best = literal(columns, {1})
    desired = set.union(*columns) - {1}
    assert result["scope"] == "observed"
    assert result["max_retained"] == len(best)
    assert result["collateral"] == len(desired - best)
    assert result["rules"]["safe"]["hit"] == result["rules"]["direct_mask"]["hit"] == 0
    assert result["rules"]["direct_mask"]["retained"] == len(desired)
    assert result["previously_unsupported"] == 3 - len(desired)


def test_commands(capsys):
    args = ["exclude", str(ROOT / "exclusion.json"), str(ROOT / "forbidden.json"), "--json"]
    assert main([*args, "--max-collateral", "0"]) == 2
    capsys.readouterr()
    assert main([*args, "--complete", "--max-collateral", "0"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["rules"]["zero_starts"]["unwanted_share"] == pytest.approx(1 / 6)
    assert result["lost_examples"] == [["demo", 0]]
    assert result["leak_example"] == dict(
        draw=0, start=["demo", 0], target=["demo", 1], coefficient=0.125
    )
    assert main([*args, "--max-residual", "0.2"]) == 0
    args = [
        "partition",
        str(ROOT / "two-windows.json"),
        "--batch-size",
        "2",
        "--accumulation",
        "2",
        "--max-occurrence-tv",
        "0",
    ]
    assert main([*args, "--outer", "mean"]) == 2
    assert main([*args, "--outer", "mean", "--reducer", "pooled"]) == 1
    assert main([*args, "--outer", "valid", "--reducer", "pooled"]) == 0
    assert main([*args, "--outer", "valid", "--reducer", "window"]) == 2


def test_recorded_reducer_cli(tmp_path, capsys):
    # A 2+1 split preserves pooled mass because the groups have two active slots each.
    # Equal draw weights shift the last draw from 1/3 to 1/2.
    data = json.loads((ROOT / "weighted-split.json").read_text())
    trace = tmp_path / "weighted.json"
    trace.write_text(json.dumps(data))
    cmd = [
        "partition",
        str(trace),
        "--batch-size",
        "4",
        "--accumulation",
        "2",
        "--outer",
        "mean",
        "--json",
        "--max-occurrence-tv",
        "0",
    ]
    assert main(cmd) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["schedule"]["reducer"] == report["check"]["reference"] == "provided"
    pair = report["comparisons"]["provided_to_scheduled"]
    assert pair["occurrence_tv"] == pytest.approx(1 / 6)
    assert main([*cmd, "--reducer", "pooled"]) == 0
    override = json.loads(capsys.readouterr().out)
    assert override["observed"] == "provided"
    assert override["schedule"]["reducer"] == "pooled"
    assert override["schedule"]["reducer_source"] == "override"
    del data["observed"]
    trace.write_text(json.dumps(data))
    assert main(cmd) == 2
    assert "--reducer" in json.loads(capsys.readouterr().out)["error"]
    assert main(cmd[:-2]) == 0
    fallback = json.loads(capsys.readouterr().out)
    assert fallback["schedule"]["reducer"] == "pooled"
    assert fallback["schedule"]["reducer_source"] == "default"


@pytest.mark.parametrize("observed", ["pooled", "provided", "window"])
def test_recorded_reducer_api(observed):
    data = json.loads((ROOT / "two-windows.json").read_text())
    data["observed"] = observed
    result = partition(data, batch_size=2, outer="mean")
    assert result["schedule"]["reducer"] == observed
    if observed != "pooled":
        with pytest.raises(ValueError, match="requires the pooled reducer"):
            partition(data, batch_size=2, outer="valid")


def test_explicit_needs_choice():
    data = json.loads((ROOT / "two-windows.json").read_text())
    data["observed"] = "explicit"
    for draw in data["groups"][0]:
        draw["explicit"] = [float(m) for m in draw["mask"]]
    with pytest.raises(ValueError, match="explicit coefficients"):
        partition(data, batch_size=2, outer="mean")
    report = partition(data, reducer="window", batch_size=2, outer="mean")
    assert report["schedule"]["reducer"] == "window"


@given(
    st.lists(st.tuples(st.integers(0, 4), st.integers(0, 4)), min_size=1, max_size=12),
    st.sampled_from(["provided", "window", "pooled"]),
    st.booleans(),
    st.sampled_from(["sum", "mean"]),
)
def test_partition_against_exact_slots(records, reducer, bucket, outer):
    # Every original draw keeps its own slot identity, including duplicate targets.
    group = [
        dict(source="s", start=i % 4, ids=list(range(4)), mask=[j < v for j in range(4)], weight=w)
        for i, (v, w) in enumerate(records)
    ]
    reference = list(itertools.batched(range(len(group)), 3))
    data = dict(
        lengths={"s": 4}, observed=reducer, groups=[[group[i] for i in row] for row in reference]
    )
    result = partition(data, batch_size=4, accumulation=2, outer=outer, bucket=bucket)
    assert result["schedule"]["reducer"] == reducer
    indices = list(range(len(group)))
    if bucket:
        indices.sort(key=lambda i: records[i][0])
    updates = list(itertools.batched(indices, 4))

    def enumerate_slots(pieces):
        slots = {}
        for batch, scale in pieces:
            total = sum(records[i][0] for i in batch)
            for i in batch:
                v, w = records[i]
                for j in range(v):
                    if reducer == "pooled":
                        slots[i, j] = scale / total
                    else:
                        slots[i, j] = scale * (w if reducer == "provided" else 1) / len(batch) / v
        return slots

    original = enumerate_slots((r, Fraction(1, len(reference))) for r in reference)
    pieces = []
    for update in updates:
        local = list(itertools.batched(update, 2))
        scale = Fraction(1, len(updates) * (len(local) if outer == "mean" else 1))
        pieces.extend((r, scale) for r in local)
    scheduled = enumerate_slots(pieces)
    x, y = sum(original.values()), sum(scheduled.values())
    diff = result["comparisons"][reducer + "_to_scheduled"]
    assert diff["scale_delta"] == pytest.approx(float(y - x))
    if not x or not y:
        assert diff["source_tv"] is diff["occurrence_tv"] is None
        return
    differences = {key: scheduled[key] / y - value / x for key, value in original.items()}
    by_frame = [sum(d for (_, j), d in differences.items() if j == frame) for frame in range(4)]
    assert diff["occurrence_tv"] == pytest.approx(float(sum(map(abs, differences.values())) / 2))
    assert diff["source_tv"] == pytest.approx(float(sum(map(abs, by_frame)) / 2))


@pytest.mark.parametrize("observed", ["provided", "pooled", "explicit", None])
def test_residual_needs_assumption(tmp_path, capsys, observed):
    d = json.loads((ROOT / "exclusion.json").read_text())
    if observed:
        d["observed"] = observed
    for draw, w in zip(d["groups"][0], [6, 1, 1, 1], strict=True):
        draw["weight"] = w
        if observed == "explicit":
            draw["explicit"] = [float(m) for m in draw["mask"]]
    p = tmp_path / "input.json"
    p.write_text(json.dumps(d))
    args = ["exclude", str(p), str(ROOT / "forbidden.json"), "--json", "--max-residual", "0.2"]
    # With weights [6,0,1,1] the marked mass share is 3/8, versus 1/6 with [1,0,1,1].
    assert main(args) == 2
    assert "--unit-windows" in json.loads(capsys.readouterr().out)["error"]
    assert main([*args, "--unit-windows"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["observed"] == observed and r["reducer"] == "window" and r["replaced_weights"]
    assert r["rules"]["zero_starts"]["unwanted_share"] == pytest.approx(1 / 6)
    assert main([*args[:-1], "0.1", "--unit-windows"]) == 1


@pytest.mark.parametrize("scales", [[1.4e308, 1.4e308], [5e-324], [0]])
def test_exclusion_unverifiable(tmp_path, scales):
    d = json.loads((ROOT / "exclusion.json").read_text())
    d["groups"] *= len(scales)
    d["scales"] = scales
    p = tmp_path / "range.json"
    p.write_text(json.dumps(d))
    args = ["exclude", str(p), str(ROOT / "forbidden.json"), "--max-residual", "0"]
    assert main(args) == main([*args, "--json"]) == 2


def test_missing_weights_and_zero_totals(tmp_path):
    p = tmp_path / "input.json"
    d = json.loads((ROOT / "exclusion.json").read_text())
    d["observed"] = "provided"
    args = ["partition", str(p), "--batch-size", "4", "--outer", "mean", "--max-source-tv", "1"]
    p.write_text(json.dumps(d))
    assert main(args) == main([*args, "--reducer", "pooled"]) == 2
    for row in d["groups"][0]:
        row["weight"] = 0
    p.write_text(json.dumps(d))
    assert main(args) == 2
    assert main([*args, "--reducer", "pooled"]) == 0
