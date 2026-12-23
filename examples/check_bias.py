"""Independent label slicing and sampling diagnostics for the pinned experiment."""

import csv
import gzip
import json
import math
from collections import Counter

import numpy as np

if __package__:
    from .exposure_report import TASKS
else:
    from exposure_report import TASKS


def check_mix(tasks, rows, reference=None):
    """Assign slots by target run length. No production window or weight functions."""
    measured = {}
    for task, episodes in tasks.items():
        c = measured[TASKS[task]] = Counter()
        for _, n, ranges in episodes:
            flags = bytearray(n)
            for a, b in ranges:
                flags[a:b] = bytes([1 if b - a < 100 else 2]) * (b - a)
            for i, tag in enumerate(flags):
                if not tag:
                    continue
                prefix = "short" if tag == 1 else "long"
                c[prefix + "_runs"] += int(i == 0 or not flags[i - 1])
                c[prefix + "_frames"] += 1
                c["human_frames"] += 1
                seq = flags[i : i + 100]
                c["short_masked_targets"] += seq.count(1)
                c["long_masked_targets"] += seq.count(2)
                c["masked_targets"] += len(seq) - seq.count(0)
                c["strict_targets"] += 100 * int(len(seq) == 100 and 0 not in seq)
                c["stop_targets"] += seq.index(0) if 0 in seq else len(seq)
    total = sum(measured.values(), Counter())
    for r in rows:
        if r["objective"] == "uniform-source-actions":
            if any(
                not math.isclose(
                    t["share"],
                    measured[TASKS[t["task"]]]["human_frames"] / total["human_frames"],
                    rel_tol=0,
                    abs_tol=1e-13,
                )
                for t in r["tasks"]
            ):
                raise ValueError("Failed to recover the original task distribution")
        if r["horizon"] != 100 or r["objective"] or r["strategy"] in ("original", "human"):
            continue
        field = r["strategy"] + "_targets"
        for t in r["tasks"]:
            c = measured[TASKS[t["task"]]]
            if t["human_targets"] != c[field] or t["human_frames"] != c["human_frames"]:
                raise ValueError(f"Target mismatch {t['task']} {field}")
        if r["strategy"] == "masked":
            for group in r["lengths"]:
                key = group["bucket"] + "_"
                if any(
                    group[col] != total[key + suffix]
                    for col, suffix in (
                        ("runs", "runs"),
                        ("human_frames", "frames"),
                        ("human_targets", "masked_targets"),
                    )
                ):
                    raise ValueError("Target length attribution mismatch")
    if reference:
        with gzip.open(reference / "bodenai_ranges.json.gz") as stream:
            if json.load(stream) != tasks:
                raise ValueError("Intervals differ from supplied data")
        with (reference / "task_mix.csv").open(encoding="utf-8") as stream:
            saved = list(csv.DictReader(stream))
        expected = {}
        for task, c in measured.items():
            expected[task] = dict(c)
            for field in ("human_frames", "masked_targets", "strict_targets", "stop_targets"):
                expected[task][field + "_share"] = c[field] / total[field]
        actual = {r["task"]: {k: float(v) for k, v in r.items() if k != "task"} for r in saved}
        if len(actual) != len(saved) or expected != actual:
            raise ValueError("Reference task table differs from literal counts")
        print(f"All {len(saved)} task rows agree including shares and length splits")
    return dict(total)


def sample_short(plan, seed=2026, draws=100000):
    """Estimate short-run mass from replacement samples of K=100 starts."""
    w = plan.weights()
    short = np.repeat(plan.lengths < plan.horizon, plan.lengths)
    values = []
    offset = 0
    for clip in plan.clips:
        starts = np.flatnonzero(np.frombuffer(clip.labels, np.uint8) == 0)
        if not starts.size:
            continue
        end = offset + len(starts)
        # A compact cumulative sum over just the human targets in this episode.
        prefix = np.r_[0.0, np.cumsum(w.occurrence[offset:end] * short[offset:end])]
        right = np.searchsorted(starts, starts + plan.horizon)
        values.append(prefix[right] - prefix[:-1])
        offset = end
    if offset != len(short):
        raise ValueError("Sampling diagnostic requires uncut, distinct source episodes")
    sums = np.concatenate(values)
    original = float(short.mean())
    if not math.isclose(float(sums.sum()), original, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Window totals do not reproduce short-run mass")
    rng = np.random.default_rng(seed)
    result = {}
    for name, prob in (
        ("uniform", np.full(len(sums), 1 / len(sums))),
        (
            "equal_episode",
            np.concatenate([np.full(len(a), 1 / (len(values) * len(a))) for a in values]),
        ),
    ):
        ids = rng.choice(len(sums), size=draws, p=prob)
        corrected = sums[ids] / prob[ids]
        result[name] = dict(
            estimate=float(corrected.mean()),
            se=float(corrected.std(ddof=1) / np.sqrt(draws)),
            uncorrected_expectation=float((sums * prob).sum() * len(sums)),
        )
    return dict(seed=seed, draws=draws, original=original, **result)
