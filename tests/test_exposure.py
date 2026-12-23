import csv
import io
import json
from collections import Counter
from itertools import groupby

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from chunkbias.cli import main
from chunkbias.exposure import STRATEGIES, Trace, analyze_episodes, concentration
from chunkbias.exposure_io import analyze
from chunkbias.models import Control
from chunkbias.pipeline import run


def trace(s, number=0, **kw):
    return Trace.from_controls(
        number,
        [{"H": Control.HUMAN, "P": Control.POLICY, "U": Control.UNKNOWN}[x] for x in s],
        **kw,
    )


def brute(episodes, k, mode, drop):
    """Explicit enumeration including every active (episode, frame) reference."""
    c = Counter()
    seen = Counter()
    for j, s in enumerate(episodes):
        for start, label in enumerate(s):
            seq = s[start : start + k]
            if drop and len(seq) < k or mode != "all" and label != "H":
                continue
            if mode == "strict" and seq != "H" * k:
                continue
            c["windows"] += 1
            c["human_starts"] += label == "H"
            c["padding"] += k - len(seq)
            c["full_starts"] += len(seq) == k
            c["fully_human"] += set(seq) == {"H"}
            c["mixed"] += len(set(seq)) > 1
            c["unknown_windows"] += "U" in seq
            c["tied"] += seq.count("P") == seq.count("H") > 0
            for tag, name in zip("HPU", ("human", "policy", "unknown"), strict=True):
                c[name + "_targets"] += seq.count(tag)
                if tag != "U":
                    c["majority_" + name] += seq.count(tag) > len(seq) / 2
            for i, tag in enumerate(seq):
                if mode == "stop" and tag != "H":
                    break
                if mode == "masked" and tag != "H":
                    continue
                seen[j, start + i] += 1
                c["supervised_" + {"H": "human", "P": "policy", "U": "unknown"}[tag]] += 1
        for tag, positions in groupby(range(len(s)), key=s.__getitem__):
            if tag != "H":
                continue
            ids = list(positions)
            c["runs"] += 1
            c["strict_chunks"] += max(0, len(ids) - k + 1)
            c["retained_runs"] += any((j, i) in seen for i in ids)
            c["short_runs"] += len(ids) < k
    c["retained_human_frames"] = sum(episodes[j][i] == "H" for j, i in seen)
    return c, seen


def compare(episodes, k, padding):
    rows = analyze_episodes(
        [trace(s, i) for i, s in enumerate(episodes)], [k], strategies=STRATEGIES, padding=padding
    )
    for r in rows[: len(STRATEGIES)]:
        strategy = r["strategy"]
        c, counts = brute(episodes, k, strategy, padding == "drop")
        for key in (
            "windows",
            "padding",
            "mixed",
            "human_starts",
            "full_starts",
            "fully_human",
            "majority_human",
            "majority_policy",
            "tied",
            "unknown_windows",
            "human_targets",
            "policy_targets",
            "unknown_targets",
            "runs",
            "retained_runs",
            "strict_chunks",
            "short_runs",
            "retained_human_frames",
            "supervised_human",
            "supervised_policy",
            "supervised_unknown",
        ):
            assert r[key] == c[key], (strategy, key)
        assert (
            r["human_targets"] + r["policy_targets"] + r["unknown_targets"] + r["padding"]
            == r["requested"]
            == r["windows"] * k
        )
        assert r["valid"] == r["supervised"] + r["masked_valid"]
        assert r["supervised"] == r["occurrences"] == sum(counts.values())
        assert r["reuse_histogram"] == dict(Counter(counts.values()))
        assert r["unique_actions"] == len(counts)
        if counts:
            reuse = np.array(list(counts.values()))
            weights = reuse / reuse.sum()
            assert weights.sum() == pytest.approx(1)
            assert r["effective_actions"] == pytest.approx(1 / (weights**2).sum())
            assert r["effective_actions"] <= len(counts)
            assert r["reuse_median"] == np.median(reuse)
            assert r["reuse_p95"] == pytest.approx(np.percentile(reuse, 95))
            assert sum(
                r[name + "_supervision"] for name in ("human", "policy", "unknown")
            ) == pytest.approx(1)
        else:
            assert r["effective_actions"] is r["human_supervision"] is r["reuse_mean"] is None
        if strategy in ("strict", "masked", "stop"):
            assert r["supervised_policy"] == r["supervised_unknown"] == 0
        if strategy == "strict":
            assert r["policy_targets"] == r["unknown_targets"] == r["padding"] == 0
        if k == 1 and strategy == "human":
            assert r["policy_targets"] == 0


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.text(alphabet="HPU", min_size=1, max_size=28), max_size=4),
    st.integers(1, 35),
    st.sampled_from(("clip", "drop")),
)
def test_against_explicit_windows(episodes, k, padding):
    compare(episodes, k, padding)


@pytest.mark.parametrize(
    "samples",
    [[], ["HHHH"], ["PPPP"], ["UUU"], ["PH"], ["HPH"], ["HUHHPHH"], ["H", "PP"], ["PHHH", "HPPH"]],
)
def test_boundaries(samples):
    for k in (1, 2, 5, 100):
        for padding in ("clip", "drop"):
            compare(samples, k, padding)


@pytest.mark.parametrize("bad", [[], [0], [-1], [True], [1, 1.5]])
def test_invalid_horizons(bad):
    with pytest.raises(ValueError):
        analyze_episodes([], bad)


def test_numeric_and_amplification():
    hist = concentration({1: 98, 2: 1, 10: 1})
    assert hist["top_1"] == 10 / 110 and hist["top_5"] == 15 / 110 and hist["top_10"] == 20 / 110
    assert hist["herfindahl"] == 202 / 110**2
    assert concentration({10: 4})["effective_actions"] == 4
    r = analyze_episodes([trace("HPHH")], [3])[0]
    assert r["human_frame_share"] == 0.75
    assert r["human_start_share"] == 1 and r["human_exposure"] == 5 / 6
    assert r["start_vs_raw_ratio"] == 1 / 0.75
    assert r["target_vs_raw_difference"] == pytest.approx(5 / 6 - 0.75)
    assert r["target_vs_start_ratio"] == 5 / 6
    assert analyze_episodes([trace("P")], [1], strategies=["all"])[0]["start_vs_raw_ratio"] is None


def test_task_and_provenance_collisions():
    seq = [
        trace("HH", task="first"),
        trace("HH", task="first", start=1),
        trace("H", task="second"),
        trace("H", task="first", dataset="other"),
        trace("H", task="first", revision="other"),
        trace("H", 1, task="first"),
    ]
    r, *tasks = analyze_episodes(seq, [2])
    assert len(tasks) == 4
    assert (r["episodes"], r["source_episodes"], r["unique_frames"]) == (6, 5, 7)
    assert r["reuse_histogram"] == {1: 5, 2: 1, 3: 1}
    assert r["effective_episodes"] == pytest.approx(100 / 40)
    assert r["effective_tasks"] == pytest.approx(100 / 52)
    assert r["retained_human_frames"] == 7
    assert r["retained_runs"] == 5
    assert analyze_episodes(seq, [2, 2]) == [r, *tasks]
    with pytest.raises(ValueError, match="Contradictory"):
        analyze_episodes([trace("HH"), trace("P", start=1)])


def test_overlap_sidecar_and_rejected_corruption(make, tmp_path):
    root = make([True, False, True])
    out = tmp_path / "windows"
    run(root, output=out)
    row = analyze(out, [2], strategies=["all"])["rows"][0]
    assert row["frames"] == 4 and row["unique_frames"] == 3
    assert row["reuse_histogram"] == {1: 1, 3: 1, 2: 1}
    assert row["valid"] == 6 and row["padding"] == 2
    file = out / "frames.jsonl"
    lines = file.read_text().splitlines()
    item = json.loads(lines[1])
    item["source"]["episode_index"] = 3
    lines[1] = json.dumps(item)
    file.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="provenance"):
        analyze(out)


def test_gap_and_drop():
    data = [trace("HHHH", breaks=(2,))]
    raw, strict, stop = analyze_episodes(data, [3], strategies=["human", "strict", "stop"])[:3]
    assert raw["runs"] == 2 and raw["supervised"] == 9
    assert strict["windows"] == 0
    assert stop["supervised"] == 6
    assert analyze_episodes(data, [3], strategies=["stop"], padding="drop")[0]["supervised"] == 3


def test_adjacent_exported_corrections_keep_gap(make, tmp_path):
    root = make([True, True, True], columns={"timestamp": [0.0, 0.1, 1.0]})
    out = tmp_path / "clips"
    run(root, output=out, pre=0, post=0)
    r = analyze(out, [2], strategies=["strict"])["rows"][0]
    assert (r["runs"], r["short_runs"], r["retained_runs"]) == (2, 1, 1)
    assert r["clock_breaks"] == 1


def test_summaries_and_pooling(tmp_path):
    for task, n in [("one", 2), ("two", 10)]:
        parent = tmp_path / task / "meta"
        parent.mkdir(parents=True)
        spans = [dict(start_frame=i, end_frame=i) for i in range(2)]
        record = dict(
            episode_index=0,
            length=n,
            intervention_frames=2,
            intervention_segments=2,
            has_intervention=True,
            intervention_ranges=spans,
        )
        file = parent / "episodes.jsonl"
        file.write_text(json.dumps(record))
    pooled, a, b = analyze(tmp_path, [4], summaries=True)["rows"]
    assert pooled["runs"] == 2 and pooled["duration_histogram"] == {2: 2}
    assert pooled["policy_exposure"] == 5 / 11
    assert pooled["policy_exposure"] != (a["policy_exposure"] + b["policy_exposure"]) / 2
    file.write_text(json.dumps(record) + "\n" + json.dumps(record))
    with pytest.raises(ValueError, match="duplicate"):
        analyze(tmp_path, summaries=True)


def test_cli_formats_and_validation(make, capsys):
    root = make([True, False, None, True], [False], split=2)
    args = ["exposure", str(root), "--compare", "--horizons", "4", "1"]
    assert main([*args, "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert len(rows) == 20 and rows[1]["unknown_targets"] == 1
    assert rows[3]["supervised"] == 3 and rows[4]["supervised"] == 2
    assert main([*args, "--csv"]) == 0
    csvrows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert len(csvrows) == 20 and csvrows[1]["human_targets"] == "3"
    assert main([*args, "--json"]) == 0
    assert rows == json.loads(capsys.readouterr().out)["rows"]
    assert main(["exposure", str(root), "--horizons", "0"]) == 2
    broken = make([True], totals={"total_frames": 2})
    with pytest.raises(ValueError, match="dataset.frames"):
        analyze(broken)
