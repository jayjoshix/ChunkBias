"""Compare source-coordinate summaries with literal forward enumeration."""

import csv
import io
import json
from collections import defaultdict
from itertools import groupby

import numpy as np
import pytest
from conftest import digests
from hypothesis import given, settings
from hypothesis import strategies as st

from chunkbias.cli import main
from chunkbias.event_exposure import EventExposure, paired_indices
from chunkbias.event_report import analyze_events
from chunkbias.exposure import Trace
from chunkbias.exposure_io import load_traces
from chunkbias.pipeline import run
from chunkbias.rebalance import FILTERS, OBJECTIVES, ExposurePlan


def trace(flags, number=0, task="task", **opts):
    return Trace(number, bytes("HPU".index(c) for c in flags), task, "data", "revision", **opts)


def events(flags, k, **opts):
    return EventExposure(ExposurePlan([trace(flags, **opts)], k))


def literal(flags, k, mode, drop, clips):
    ids = {}
    for label, positions in groupby(range(len(flags)), key=flags.__getitem__):
        if label == "H":
            pos = list(positions)
            for i in pos:
                ids[i] = pos[0]
    seen = defaultdict(list)
    backs = set()
    spans = []
    for a, b in clips:
        for start in range(a, b):
            seq = flags[start : min(start + k, b)]
            if (
                flags[start] != "H"
                or (drop and len(seq) < k)
                or (mode == "strict" and seq != "H" * k)
            ):
                continue
            active = []
            for t, x in enumerate(seq, start):
                if x == "H":
                    seen[t].append(ids[start])
                    active.append(t)
                elif mode == "stop":
                    break
            if mode == "masked" and seq.count("HP") >= 2:
                backs.update(active)
            spans.append(len({ids[i] for i in active}))
    return ids, seen, backs, spans


@settings(max_examples=125, deadline=None)
@given(
    st.text("HPU", min_size=1, max_size=30),
    st.integers(1, 36),
    st.booleans(),
    st.integers(0, 50),
    st.integers(0, 50),
)
def test_source_oracle(flags, k, drop, u, v):
    a, b = sorted((u % len(flags), v % len(flags)))
    clips = [(0, len(flags)), (a, b + 1)]
    plan = ExposurePlan(
        [trace(flags[i:j], start=i, fragment=True) for i, j in clips],
        k,
        padding="drop" if drop else "clip",
    )
    event = EventExposure(plan)
    for mode in FILTERS:
        ids, seen, backs, spans = literal(flags, k, mode, drop, clips)
        rows = list(event.actions(mode, OBJECTIVES[0]))
        assert len(rows) == len(ids)
        assert plan.windows[mode]["windows"] == len(spans)
        if mode == "masked":
            assert event.multi_windows == sum(s > 1 for s in spans)
            assert event.max_runs == max(spans, default=0)
        for t, r in zip(ids, rows, strict=True):
            assert (r["frame"], r["run_start"], r["offset"]) == (t, ids[t], t - ids[t])
            origins = seen.get(t, [])
            assert r["origins"] == len(set(origins))
            assert r["occurrences"] == len(origins) == r["earlier"] + r["same"]
            assert r["earlier"] == sum(s < ids[t] for s in origins)
            assert r["same"] == origins.count(ids[t])
            assert r["multiple_handbacks"] == (t in backs)
            if r["earlier"]:
                gaps = [
                    ids[t] - max(i for i, j in ids.items() if j == s) - 1
                    for s in origins
                    if s < ids[t]
                ]
                assert (r["nearest_gap"], r["farthest_gap"]) == (min(gaps), max(gaps))
            if origins:
                assert r["mass"] == pytest.approx(1 / len(seen))
                assert r["earlier_mass"] / r["mass"] == pytest.approx(r["earlier_fraction"])
            else:
                assert r["mass"] == 0 and r["earlier_fraction"] is None
            if mode != "masked" or k == 1:
                assert r["earlier"] == 0


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.text("HPU", min_size=1, max_size=24), min_size=1, max_size=4),
    st.integers(1, 28),
    st.sampled_from(FILTERS),
    st.integers(1, 7),
    st.integers(1, 7),
    st.booleans(),
)
def test_curves_and_pairs_oracle(episodes, k, mode, width, bins, drop):
    report = analyze_events(
        [trace(s, i) for i, s in enumerate(episodes)],
        [k],
        strategies=[mode],
        objectives=[OBJECTIVES[0]],
        padding="drop" if drop else "clip",
        widths=[width],
        max_offset=4,
        bins=bins,
    )
    runs = []
    for flags in episodes:
        ids, seen, _, _ = literal(flags, k, mode, drop, [(0, len(flags))])
        for start, positions in groupby(ids, key=ids.get):
            seq = [len(seen[t]) for t in positions]
            runs.append((seq, flags[start + len(seq) :][:1]))
    paired = report["paired"][0]
    cohort = [s for s, _ in runs if len(s) >= width * 2]
    assert paired["runs"] == len(cohort)
    assert paired["first"] == sum(sum(s[:width]) for s in cohort)
    assert paired["last"] == sum(sum(s[-width:]) for s in cohort)
    total = sum(v > 0 for s, _ in runs for v in s)
    for row in report["curves"]:
        name, j, group = row["alignment"], row["offset"], row["cohort"]
        parts = []
        for s, following in runs:
            if name == "position":
                if len(s) < 2 or (group == "fixed" and len(s) < bins):
                    continue
                if group in ("long", "short") and (group == "short") != (len(s) < k):
                    continue
                vals = [
                    v for i, v in enumerate(s) if min(bins - 1, int(i / (len(s) - 1) * bins)) == j
                ]
                if vals:
                    parts.append(vals)
            else:
                if (group == "fixed" and len(s) <= 4) or j >= len(s):
                    continue
                if name == "handback" and following != "P":
                    continue
                if name == "episode_end" and following:
                    continue
                parts.append([s[j] if name == "takeover" else s[-1 - j]])
        values = [v for part in parts for v in part]
        assert (row["runs"], row["actions"], row["occurrences"]) == (
            len(parts),
            len(values),
            sum(values),
        )
        assert row["same"] + row["earlier"] == sum(values)
        if parts:
            means = [np.mean(x) for x in parts]
            assert row["run_mean"] == pytest.approx(np.mean(means))
            assert row["action_median"] == np.median(values)
            assert row["run_p90"] == pytest.approx(np.percentile(means, 90))
            assert row["mass"] == pytest.approx(np.count_nonzero(values) / max(total, 1))
        else:
            assert row["action_mean"] is row["run_mean"] is None


@pytest.mark.parametrize("k", [1, 3, 8, 64])
def test_formula_and_episode_limits(k):
    index = EventExposure(ExposurePlan([trace("H" * 8), trace("HHH", 1)], k))
    rows = list(index.actions())
    assert [x["occurrences"] for x in rows] == [min(k, j + 1) for n in (8, 3) for j in range(n)]
    assert rows[8]["preceding"] == "episode" and rows[7]["following"] == "episode"
    assert all(r["earlier"] == 0 for r in rows)
    assert index.right.tolist() == ["episode", "episode"]


def test_separation_and_crossing():
    assert list(events("HPH", 2).actions())[-1]["earlier"] == 0
    assert list(events("HPH", 3).actions())[-1]["earlier"] == 1
    assert list(events("HPPPH", 3).actions())[-1]["earlier"] == 0
    r = list(events("HPHPH", 5).actions())[-1]
    assert r["origins"] == 3 and r["earlier"] == 2 and r["multiple_handbacks"]
    assert (r["nearest_gap"], r["farthest_gap"]) == (1, 3)
    r = list(events("HUHH", 8, breaks=(3,)).actions())
    assert [a["following"] for a in r] == ["unknown", "break", "episode"]
    assert not any(a["multiple_handbacks"] for a in r)


def test_disjoint_origin_intervals_for_repeated_clips():
    # With drop padding, only the starts at 0 and 4 are eligible in these clips.
    traces = [trace("HPHPH", fragment=True), trace("HPPPP", start=4, fragment=True)]
    idx = EventExposure(ExposurePlan(traces, 5, padding="drop"))
    target = list(idx.actions())[-1]
    assert target["origins"] == 2 and target["earlier"] == 1
    assert target["nearest_gap"] == target["farthest_gap"] == 3
    assert target["following"] == "policy"


def test_position_edges_and_means():
    result = analyze_events(
        [trace("HH"), trace("HHHHH", 1), trace("H", 2)],
        [8],
        strategies=["masked"],
        objectives=[None],
        widths=[1],
        bins=2,
        max_offset=4,
    )
    first, last = [
        r for r in result["curves"] if r["alignment"] == "position" and r["cohort"] == "available"
    ]
    assert (first["runs"], first["actions"], last["actions"]) == (2, 3, 4)
    assert last["action_mean"] == (2 + 3 + 4 + 5) / 4
    assert last["run_mean"] == (2 + 4) / 2
    assert result["source"]["singletons"] == 1
    assert {
        r["runs"]
        for r in result["curves"]
        if r["alignment"] == "takeover" and r["cohort"] == "fixed"
    } == {1}


def test_reused_numeric_id(make):
    traces = load_traces(
        make([True, False, True], columns={"intervention_segment_index": [9.0, -1.0, 9.0]})
    )[0]
    rows = list(EventExposure(ExposurePlan(traces)).actions())
    assert rows[0]["segments"] == rows[1]["segments"] == {"intervention_segment_index": 9.0}
    assert rows[0]["run_start"] != rows[1]["run_start"]


def test_support_and_empty():
    assert list(events("H", 8).actions())[0]["position"] is None
    for traces in ([], [trace("PPP")], [trace("H")]):
        result = analyze_events(traces, [9], max_offset=2, bins=2, widths=[1])
        assert all(r["ratio"] is None and not r["runs"] for r in result["paired"])
        assert not any(r["actions"] for r in result["curves"] if r["alignment"] == "position")
        json.dumps(result, allow_nan=False)
    result = analyze_events(
        [trace("HH"), trace("HHHH", task="other")], [3], max_offset=1, widths=[1], bins=2
    )
    strict = [r for r in result["cross"] if r["strategy"] == "strict"]
    assert [r["unreachable_mass"] for r in strict] == [None, 1 - 4 / 6, 1 - 4 / 6, 0.5, 0.5]
    assert strict[0]["missing_tasks"] == 1
    rows = [r for r in result["tasks"] if r["strategy"] == "strict" and r["objective"] is None]
    assert [r["ratio"] for r in rows] == [None, 1]
    assert [r["first_supported"] for r in rows] == [0, 1]


def test_exact_width_and_invalid_settings():
    assert paired_indices(4, 2) == (range(2), range(2, 4))
    with pytest.raises(ValueError, match="disjoint"):
        paired_indices(3, 2)
    for kw in (
        dict(widths=[0]),
        dict(widths=[]),
        dict(bins=False),
        dict(max_offset=-1),
        dict(strategies=["human"]),
        dict(objectives=["other"]),
    ):
        with pytest.raises(ValueError):
            analyze_events([trace("H")], [2], **kw)


def test_segment_ids_and_authority(make, tmp_path):
    ranges = [
        dict(segment_index=v, start_frame=i, end_frame=i) for i, v in [(0, 2), (1, 3), (3, 2)]
    ]
    path = tmp_path / "task" / "meta"
    path.mkdir(parents=True)
    row = dict(
        length=4,
        episode_index=7,
        has_intervention=True,
        intervention_frames=3,
        intervention_segments=3,
        intervention_ranges=ranges,
    )
    f = path / "episodes.jsonl"
    f.write_text(json.dumps(row))
    r = list(EventExposure(ExposurePlan(load_traces(tmp_path, summaries=True)[0])).actions())
    assert [x["segments"]["segment_index"] for x in r] == [2, 3, 2]
    assert [x["run_start"] for x in r] == [0, 0, 3]
    assert r[2]["episode"] == 7 and r[2]["task"] == "task"
    f.write_text(json.dumps(dict(row, intervention_frames=1)))
    with pytest.raises(ValueError, match="disagrees"):
        load_traces(tmp_path, summaries=True)
    root = make([True, False, True], columns={"intervention_segment_index": [7, -1, 7]})
    run(root, output=tmp_path / "cut", pre=0, post=0)
    for source in (root, tmp_path / "cut"):
        r = list(EventExposure(ExposurePlan(load_traces(source)[0])).actions())
        assert [t["segments"]["intervention_segment_index"] for t in r] == [7, 7]
        assert [t["run_start"] for t in r] == [0, 2]
    assert r[-1]["following"] == "unobserved" and r[-1]["earlier"] == 0
    with pytest.raises(ValueError):
        load_traces(make([True], columns={"control_source": ["policy"]}))
    with pytest.raises(ValueError):
        load_traces(make([True], drop=["intervention"]))
    with pytest.raises(ValueError):
        ExposurePlan([trace("H"), trace("P")])


def test_cli_and_reproducibility(make, tmp_path, capsys):
    root = make([True, True, None, True, True, True])
    before = digests(root)
    args = [
        "events",
        str(root),
        "--horizons",
        "3",
        "--widths",
        "1",
        "--max-offset",
        "3",
        "--bins",
        "4",
        "--objective",
        "ordinary",
        "uniform-source-actions",
    ]
    for name in ("a", "b"):
        assert main([*args, "--output", str(tmp_path / name), "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["source"]["unknown"] == 1 and data["warnings"]
        assert data == json.loads((tmp_path / name / "events.json").read_text())
    assert digests(tmp_path / "a") == digests(tmp_path / "b")
    assert main([*args, "--csv"]) == 0
    assert list(csv.DictReader(io.StringIO(capsys.readouterr().out)))[0]["group"] == "all"
    assert main(args) == 0
    assert main([*args, "--output", str(tmp_path / "a")]) == 2
    assert main([*args, "--output", str(root / "new")]) == 2
    assert digests(root) == before
