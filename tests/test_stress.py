"""Differential tests with explicit sets of (episode, start, target) triples."""

import csv
import io
import json
import math
import random
import re
from collections import Counter

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from chunkbias.cli import main
from chunkbias.exposure import Trace
from chunkbias.stress import MODES, analyze_stress, reverse_stress


def trace(s, number=0, task="", **kw):
    return Trace(number, bytes(int(ch == "P") for ch in s), task, **kw)


def pooled(report):
    return [r for r in report["rows"] if r["scope"] == "pooled"]


def literal(strings, mode, d, k):
    before = set()
    after = set()
    runs = []
    human = set()
    starts = set()
    targets = set()
    for i, s in enumerate(strings):
        original = [m.span() for m in re.finditer("H+", s)]
        rng = random.Random(json.dumps([0, "", None, "", i]))
        moved = []
        for a, b in original:
            if mode == "jitter":
                a, b = [
                    x
                    + (1 if d >= 0 else -1) * int(rng.random() * (2 * abs(d) + 1))
                    - (1 if d >= 0 else -1) * abs(d)
                    for x in (a, b)
                ]
            elif mode == "resize":
                a, b = a - d, b + d
            elif mode == "takeover":
                a += d
            elif mode == "handback":
                b += d
            else:
                a, b = a + d, b + d
            if not 0 <= a < b <= len(s) or (moved and a <= moved[-1][1]):
                break
            moved.append((a, b))
        else:
            runs.extend({(i, t) for t in range(a, b)} for a, b in original)
            h = {t for t, ch in enumerate(s) if ch == "H"}
            m = {t for a, b in moved for t in range(a, b)}
            start = h if mode == "mask" else m
            keep = h if mode == "starts" else m
            human.update((i, t) for t in h)
            starts.update((i, t) for t in start)
            targets.update((i, t) for t in keep)
            for collection, source, dest in [(before, h, h), (after, start, keep)]:
                collection.update((i, u, t) for u in source for t in dest if 0 <= t - u < k)
    base = Counter((i, t) for i, u, t in before)
    counts = Counter((i, t) for i, u, t in after)
    support = set(counts)
    sizes = Counter((i, u) for i, u, t in after)
    wrong = [(i, u) for i, u, t in after if (i, t) not in human]
    universe = human | support
    new = after - before
    lost = before - after

    def overlap(by):
        if not before or not after:
            return None

        def weights(pairs):
            groups = Counter((p[0], p[by]) for p in pairs)
            return {p: 1 / (len(groups) * groups[p[0], p[by]]) for p in pairs}

        a, b = weights(before), weights(after)
        return math.fsum(min(a[p], b[p]) for p in before & after)

    def fraction(a, b):
        return a / b if b else None

    ph = sum((i, s) not in human and (i, t) in human for i, s, t in new)
    hp = sum((i, s) in human and (i, t) not in human for i, s, t in new)
    pp = sum((i, s) not in human and (i, t) not in human for i, s, t in new)
    return dict(
        introduced=len(new),
        symmetric_difference=len(before ^ after),
        pair_retention=fraction(len(before & after), len(before)),
        turnover=fraction(len(before ^ after), len(before) + len(after)),
        jaccard=fraction(len(before & after), len(before | after)),
        new_hh=len(new) - ph - hp - pp,
        new_ph=ph,
        new_hp=hp,
        new_pp=pp,
        policy_start_pairs=ph + pp,
        policy_start_share=fraction(ph + pp, len(new)),
        policy_target_share=fraction(hp + pp, len(new)),
        both_policy_share=fraction(pp, len(new)),
        either_policy_share=fraction(pp + ph + hp, len(new)),
        lost_start_only=sum((i, s) not in starts and (i, t) in targets for i, s, t in lost),
        lost_target_only=sum((i, s) in starts and (i, t) not in targets for i, s, t in lost),
        lost_both=sum((i, s) not in starts and (i, t) not in targets for i, s, t in lost),
        window_overlap=overlap(1),
        source_overlap=overlap(2),
        occurrence_overlap=fraction(len(before & after), max(len(before), len(after)))
        if after
        else None,
        runs=len(runs),
        human=len(human),
        selected=len(targets),
        windows=len(starts),
        retained=len(after),
        baseline=len(before),
        shared=len(before & after),
        lost=len(before - after),
        added_human=len(after - before) - len(wrong),
        incorrect=len(wrong),
        empty=len(starts) - len(sizes),
        included=len(targets - human),
        excluded=len(human - targets),
        exposed=len(support),
        policy_exposed=len(support - human),
        added=len(starts - human),
        removed=len(human - starts),
        covered=sum(bool(r & support) for r in runs),
        unreachable=len(targets - support),
        omitted=sum(base[t] for t in human - targets),
        decrease=sum((base - counts).values()),
        increase=sum((counts - base).values()),
        less=sum(base[t] > counts[t] for t in universe),
        more=sum(base[t] < counts[t] for t in universe),
        occurrence=len(wrong) / len(after) if after else None,
        window=sum(1 / sizes[u] for u in wrong) / len(sizes) if sizes else None,
        source=len(support - human) / len(support) if support else None,
        tv=sum(abs(base[t] / len(before) - counts[t] / len(after)) for t in universe) / 2
        if after
        else None,
    )


@settings(max_examples=180, deadline=None)
@given(
    st.lists(st.text("HP", min_size=1, max_size=24), min_size=1, max_size=4),
    st.sampled_from(MODES),
    st.integers(-3, 3),
    st.integers(1, 35),
)
def test_literal(strings, mode, d, k):
    traces = [trace(s, i) for i, s in enumerate(strings)]
    report = analyze_stress(traces, [k], modes=[mode], shifts=[d])
    r = pooled(report)[0]
    for field, value in literal(strings, mode, d, k).items():
        assert r[field] == pytest.approx(value) if value is not None else r[field] is None
    assert sum(
        x["episodes"]
        for x in report["population"]
        if x["scope"] == "pooled" and x["status"] != "invalid"
    ) == len(strings)


def test_isolated_zero_and_one():
    report = analyze_stress([trace("PHHHHP")], [1, 4], modes=MODES[:3], shifts=[-1, 0, 1])
    for r in pooled(report):
        if r["shift"] == 0:
            assert r["tv"] == r["lost"] == r["incorrect"] == r["empty"] == 0
            assert r["coverage"] == 1
        elif r["mode"] == "coupled":
            assert r["source"] == 0.25
            if r["horizon"] == 1:
                assert r["occurrence"] == r["window"] == 0.25
            else:
                assert r["retained"] == 10
                assert r["incorrect"] == (1 if r["shift"] < 0 else 4)
                assert r["window"] == pytest.approx(
                    (1 / 4 if r["shift"] < 0 else 1 + 1 / 2 + 1 / 3 + 1 / 4) / 4
                )
                assert r["tv"] == pytest.approx(0.4)
    for r in pooled(analyze_stress([trace("HHHH")], [20], modes=MODES, shifts=[0])):
        assert (r["retained"], r["lost"], r["tv"]) == (10, 0, 0)


@settings(max_examples=90, deadline=None)
@given(st.text("HP", max_size=40), st.integers(1, 7), st.integers(1, 60))
def test_autocorrelation(interior, d, k):
    text = "P" * d + "H" + interior + "P" * d
    a, b = pooled(analyze_stress([trace(text)], [k], shifts=[-d, d]))
    # Count start coincidences at fixed lag using integer bitsets.
    mask = int("".join("1" if ch == "H" else "0" for ch in text[::-1]), 2)
    expected = 0
    for lag in range(k):
        diag = mask & (mask >> lag)
        expected += (diag & (diag >> d)).bit_count()
    assert a["shared"] == b["shared"] == expected
    assert a["introduced"] == b["introduced"] == a["lost"] == b["lost"]
    for field in ("window_overlap", "source_overlap", "occurrence_overlap", "tv", "jaccard"):
        assert a[field] == pytest.approx(b[field], abs=1e-14)
    for left, right in [(a, b), (b, a)]:
        assert left["new_ph"] == right["lost_start_only"]
        assert left["new_hp"] == right["lost_target_only"]
        assert left["new_pp"] == right["lost_both"]


def test_long_run_and_broken_symmetry():
    a, b = pooled(analyze_stress([trace("P" + "H" * 2048 + "P")], [100], shifts=[-1, 1]))
    assert (a["new_ph"], b["new_hp"], a["new_pp"], b["new_pp"]) == (99, 99, 1, 1)
    assert a["introduced"] == b["introduced"] == 100
    for mode, expected in [("mask", (4, 1)), ("starts", (1, 4)), ("takeover", (0, 4))]:
        a, b = pooled(analyze_stress([trace("PHHHHP")], [4], modes=[mode], shifts=[-1, 1]))
        assert (a["lost"], b["lost"]) == expected
    r = pooled(analyze_stress([trace("PHPHPHP")], [80], shifts=[1]))[0]
    assert r["new_pp"] == r["lost_both"] == 6


def test_boundaries_collision_and_collapse():
    traces = [trace(s, i) for i, s in enumerate(["HH", "PP", "PHP", "PPHHHPHHHPP", "PHHHP"])]
    report = analyze_stress(traces, [5], shifts=[-1, 0, 1], modes=["resize", "coupled"])
    assert {r["episodes"] for r in pooled(report)} == {1}
    reasons = {r["reason"] for r in report["population"] if r["status"] == "excluded"}
    assert reasons == {"autonomous", "collapsed", "boundary+collapsed", "collision"}
    assert pooled(analyze_stress(traces, [1], shifts=[0]))[0]["episodes"] == 4
    # Even touching is a collision.
    assert (
        pooled(analyze_stress([trace("PHHPPHHP")], [2], modes=["resize"], shifts=[1]))[0][
            "episodes"
        ]
        == 0
    )


def test_empty_and_close():
    result = analyze_stress([trace("PHP")], [1], shifts=[1], modes=["mask", "starts"])
    for r in pooled(result):
        assert r["coverage"] == r["retained"] == 0
        assert r["tv"] is r["window"] is r["occurrence"] is r["source"] is None
        assert r["empty"] == r["lost"] == r["unreachable"] == 1
    r = pooled(analyze_stress([trace("PPP")], [1], shifts=[0]))[0]
    assert r["coverage"] is r["empty_rate"] is r["tv"] is None
    early, late = pooled(analyze_stress([trace("PHHHPHP")], [4], shifts=[-1, 1]))
    # At the singleton, two earlier starts and its own start contribute.
    assert (early["incorrect"], late["incorrect"]) == (1 + 3, 3 + 3)
    assert early["covered"] == late["covered"] == 1


def test_tasks_pooling_and_jitter():
    ts = [trace("PPHHHHPPP", task="a"), trace("PPPHPP", task="b")]
    report = analyze_stress(ts, [2], shifts=[-1], modes=["mask"])
    combined, a, b = report["rows"]
    assert combined["tv"] == pytest.approx(literal(["PPHHHHPPP", "PPPHPP"], "mask", -1, 2)["tv"])
    assert b["after_share"] == 0 and a["after_share"] == 1
    assert combined["task_tv"] == pytest.approx(1 / 8)
    assert b["tv"] is None
    oracle = literal(["PPHHHHPPP", "PPPHPP"], "mask", -1, 2)
    for m in ["window_overlap", "source_overlap", "occurrence_overlap"]:
        assert combined[m] == pytest.approx(oracle[m])

    def experiment(seed, inputs):
        return pooled(analyze_stress(inputs, [3], shifts=[1, -1], modes=["jitter"], seed=seed))

    assert experiment(7, ts) == experiment(7, ts[::-1])
    assert len({str(experiment(i, ts)) for i in range(10)}) > 1


def test_nonmonotone_threshold():
    rows = pooled(analyze_stress([trace("PPPHHHPPP")], [2], shifts=[3, -2, 1, 2, -1, 0]))
    for r, value in zip(rows, [0.01, 0.25, 0.1, 0.15, None, 0.9], strict=True):
        r["occurrence"] = value
    early, late = [r for r in reverse_stress(rows, [0.1]) if r["metric"] == "occurrence"]
    assert (early["shift"], early["defined"], late["shift"]) == (-2, 1, 2)
    assert all(r["shift"] is None for r in reverse_stress(rows, [1]))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(horizons=[0]),
        dict(shifts=[True]),
        dict(modes=["wrap"]),
        dict(seed="x"),
        dict(thresholds=[float("nan")]),
        dict(shifts=[]),
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        analyze_stress([trace("PHP")], **kwargs)


def test_invalid_input():
    for ts in [
        [],
        [trace("H", fragment=True)],
        [trace("H", start=1)],
        [trace("H", breaks=(0,))],
        [Trace(0, bytes([2]))],
        [trace("PH"), trace("HP")],
    ]:
        with pytest.raises(ValueError):
            analyze_stress(ts)


def test_cli(make, tmp_path, capsys):
    root = make([False, True, True, False])
    args = ["stress", str(root), "--shifts=-1:1", "--horizon", "2", "--mode", "mask", "starts"]
    out = tmp_path / "results"
    assert main([*args, "--json", "--output", str(out)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads((out / "stress.json").read_text())
    assert len(list(out.glob("*.csv"))) == 4 and len(report["rows"]) == 12
    assert main([*args, "--csv"]) == 0
    assert len(list(csv.DictReader(io.StringIO(capsys.readouterr().out)))) == 12
    assert main([*args, "--output", str(out)]) == 2
    assert main([*args, "--output", str(root / "nested")]) == 2
    assert main([*args, "--shifts=-1,1"]) == 0
    with pytest.raises(SystemExit):
        main([*args, "--shifts=3:1"])


def test_adjacent_summary(tmp_path, capsys, make):
    spans = [dict(start_frame=i, end_frame=i) for i in (1, 2)]
    row = dict(
        episode_index=0,
        length=4,
        intervention_frames=2,
        intervention_segments=2,
        has_intervention=True,
        intervention_ranges=spans,
    )
    root = tmp_path / "source"
    (root / "meta").mkdir(parents=True)
    (root / "meta/episodes.jsonl").write_text(json.dumps(row))
    assert main(["stress", str(root), "--summaries", "--json"]) == 2
    assert "Adjacent" in json.loads(capsys.readouterr().out)["error"]
    original = make([False, True, True, False], meta={0: row})
    assert main(["stress", str(original), "--json"]) == 2
    assert "Adjacent" in json.loads(capsys.readouterr().out)["error"]
    with pytest.raises(ValueError, match="Unseparated"):
        analyze_stress(
            [trace("PHHP", segments=((1, 2, "segment_index", 0), (2, 3, "segment_index", 1)))]
        )
