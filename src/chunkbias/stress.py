"""Paired timing perturbations of complete, binary control episodes."""

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .exposure import HORIZONS, Trace, U, _ratio, _source_rows

MODES = ("coupled", "mask", "starts", "takeover", "handback", "resize", "jitter")
THRESHOLDS = (0.005, 0.01, 0.02, 0.05, 0.10)
METRICS = ("occurrence", "window", "source", "loss", "coverage_loss", "empty_rate")
PAIR_METRICS = (
    "introduced",
    "lost",
    "turnover",
    "jaccard",
    "policy_start_pairs",
    "incorrect",
    "new_hh",
    "new_hp",
    "new_ph",
    "new_pp",
    "policy_start_share",
    "policy_target_share",
    "both_policy_share",
    "either_policy_share",
    "occurrence_overlap",
    "window_overlap",
    "source_overlap",
)


@dataclass
class _Episode:
    length: int
    runs: list
    draws: list

    def moved(self, mode, d):
        for (a, b), (x, y) in zip(self.runs, self.draws, strict=True):
            if mode == "jitter":
                # Same quantiles across radii. Negative d reflects both draws.
                radius = abs(d)
                sign = 1 if d >= 0 else -1
                yield (
                    a + sign * (int(x * (2 * radius + 1)) - radius),
                    b + sign * (int(y * (2 * radius + 1)) - radius),
                )
            else:
                yield (
                    a + (0 if mode == "handback" else -d if mode == "resize" else d),
                    b + (0 if mode == "takeover" else d),
                )

    def problems(self, mode, d):
        last = None
        for a, b in self.moved(mode, d):
            if min(a, b) < 0 or max(a, b) > self.length:
                yield "boundary"
            if a >= b:
                yield "collapsed"
            if last is not None and a <= last:
                yield "collision"
            last = b


def _population(traces, scenarios, seed):
    """Partition once for all requested scenarios. Reasons within a bucket may overlap."""
    groups = defaultdict(list)
    seen = set()
    audit = defaultdict(Counter)
    for t in traces:
        if not isinstance(t, Trace) or t.fragment or t.start or t.breaks or U in t.labels:
            raise ValueError("Stress requires complete binary Trace episodes without clock breaks")
        declared = [(a, b) for a, b, name, _ in t.segments if name == "segment_index"]
        if any(a <= b for (_, b), (a, _) in zip(declared, declared[1:], strict=False)):
            raise ValueError(f"Unseparated intervention ranges in episode {t.number}")
        key = (t.dataset, t.revision, t.task)
        if (key, t.number) in seen:
            raise ValueError("Duplicate original episode")
        seen.add((key, t.number))
        _, runs, _ = _source_rows([t])
        rng = random.Random(json.dumps([seed, *key, t.number]))
        ep = _Episode(len(t.labels), runs, [(rng.random(), rng.random()) for _ in runs])
        reasons = set()
        counts = dict(
            episodes=1, frames=ep.length, human=sum(b - a for a, b in runs), runs=len(runs)
        )
        for mode, d in scenarios:
            problems = set(ep.problems(mode, d))
            if problems:
                reasons.update(problems)
                audit[key, "invalid", mode, d, "+".join(sorted(problems))].update(counts)
        if not runs:
            reasons.add("autonomous")
        status = "excluded" if reasons else "eligible"
        audit[key, status, None, None, "+".join(sorted(reasons))].update(counts)
        group = groups[key]
        if not reasons:
            group.append(ep)
    if not groups:
        raise ValueError("Supply at least one episode")
    result = []
    pooled = defaultdict(Counter)
    for (key, status, mode, d, reason), counts in audit.items():
        fields = dict(status=status, mode=mode, shift=d, reason=reason)
        result.append(dict(**_identity(key), **fields, **counts))
        pooled[status, mode, d, reason].update(counts)
    for (status, mode, d, reason), counts in pooled.items():
        result.append(
            dict(**_identity(None), status=status, mode=mode, shift=d, reason=reason, **counts)
        )
    return groups, result


def _identity(key):
    dataset, revision, task = key or (None, None, None)
    return dict(scope="task" if key else "pooled", dataset=dataset, revision=revision, task=task)


def _prefix(values):
    return np.concatenate(([0], np.cumsum(values, dtype=np.int64)))


def _grid(episodes, mode, d):
    """Only original or perturbed actions can have mass. Keep physical frame distances."""
    coordinates = []
    original = []
    moved = []
    first = []
    stop = []
    lengths = []
    offset = 0
    for ep in episodes:
        left = np.zeros(ep.length, dtype=bool)
        right = np.zeros_like(left)
        for a, b in ep.runs:
            left[a:b] = True
            lengths.append(b - a)
        for a, b in ep.moved(mode, d):
            right[a:b] = True
        local = np.flatnonzero(left | right)
        coordinates.append(local + offset)
        original.append(left[local])
        moved.append(right[local])
        first.append(np.full(len(local), offset))
        offset += ep.length
        stop.append(np.full(len(local), offset))

    def join(values):
        return np.concatenate(values) if values else np.empty(0, dtype=np.int64)

    return (
        join(coordinates),
        join(original).astype(bool),
        join(moved).astype(bool),
        join(first),
        join(stop),
        _prefix(lengths),
    )


def _measure(grid, mode, k):
    """Count pairs by target and by start, on the union of both supports."""
    pos, human, changed, first, stop, edges = grid
    starts = human if mode == "mask" else changed
    targets = human if mode == "starts" else changed
    # Clip the lookup endpoints to this original episode on both sides.
    width = min(k, int(stop[-1]) if len(stop) else 0)
    lo = np.searchsorted(pos, np.maximum(first, pos - width + 1))
    hi = np.searchsorted(pos, np.minimum(stop, pos + width))

    def backward(mask):
        p = _prefix(mask)
        return p[1:] - p[lo]

    def forward(mask):
        p = _prefix(mask)
        return p[hi] - p[:-1]

    baseline = backward(human) * human
    exposure = backward(starts) * targets
    common = backward(starts & human) * (targets & human)
    original_sizes = forward(human) * human
    sizes = forward(targets) * starts
    shared_sizes = forward(targets & human) * (starts & human)
    bad = forward(targets & ~human) * starts
    active = sizes > 0
    reached = exposure > 0
    coverage = np.diff(_prefix(reached[human])[edges])
    delta = exposure - baseline
    # All eligible human/human pairs were present before the perturbation.
    # Partition policy targets by their start, and separately count policy starts.
    pp = bad[~human].sum()
    policy_starts = sizes[~human].sum()
    removed_targets = human & ~targets
    removed_starts = human & ~starts
    lost_both = forward(removed_targets)[removed_starts].sum()
    if (
        original_sizes.sum() != baseline.sum()
        or sizes.sum() != exposure.sum()
        or shared_sizes.sum() != common.sum()
        or bad.sum() != exposure[~human].sum()
    ):
        raise ArithmeticError("Forward and backward supervision counts disagree")
    counts = dict(
        new_hh=(sizes[human] - bad[human]).sum() - shared_sizes.sum(),
        new_hp=bad[human].sum(),
        new_ph=policy_starts - pp,
        new_pp=pp,
        policy_start_pairs=policy_starts,
        lost_start_only=original_sizes[removed_starts].sum() - lost_both,
        lost_target_only=baseline[removed_targets].sum() - lost_both,
        lost_both=lost_both,
        human=edges[-1],
        runs=len(edges) - 1,
        covered=np.count_nonzero(coverage),
        included=np.count_nonzero(targets & ~human),
        excluded=np.count_nonzero(human & ~targets),
        selected=targets.sum(),
        windows=starts.sum(),
        added=np.count_nonzero(starts & ~human),
        removed=np.count_nonzero(human & ~starts),
        empty=np.count_nonzero(starts & ~active),
        baseline=baseline.sum(),
        retained=exposure.sum(),
        incorrect=exposure[~human].sum(),
        shared=common.sum(),
        exposed=reached.sum(),
        policy_exposed=reached[~human].sum(),
        less=np.count_nonzero(delta < 0),
        more=np.count_nonzero(delta > 0),
        decrease=-delta[delta < 0].sum(),
        increase=delta[delta > 0].sum(),
        omitted=baseline[~targets].sum(),
    )
    result = {key: int(value) for key, value in counts.items()}
    result["window_bad"] = float((bad[active] / sizes[active]).sum())
    return result, (baseline, exposure, common), (original_sizes, sizes, shared_sizes)


def _mass_overlap(parts, totals):
    """Sum minimum normalized pair weights, grouped by common target or start.

    Recompute denominators at pooled scope. Shared pairs in each group have
    equal weight under each distribution, though the two weights may differ.
    """

    def overlap(index, groups):
        if not groups or not totals["human"]:
            return None
        values = []
        for part in parts:
            old, new, shared = part[index]
            keep = shared > 0
            denominator = np.maximum(old[keep] * float(totals["human"]), new[keep] * float(groups))
            values.append(float((shared[keep] / denominator).sum()))
        return min(1.0, math.fsum(values))

    return dict(
        occurrence_overlap=_ratio(totals["shared"], max(totals["baseline"], totals["retained"]))
        if totals["retained"]
        else None,
        source_overlap=overlap(1, totals["exposed"]),
        window_overlap=overlap(2, totals["windows"] - totals["empty"]),
    )


def _tv(a, b, total_a, total_b):
    if not total_a or not total_b:
        return None
    return float(np.abs(a / total_a - b / total_b).sum() / 2)


def _row(key, counts, tv, totals, parts):
    c = counts
    lost = c["baseline"] - c["shared"]
    new = c["retained"] - c["shared"]
    changes = new + lost
    if (
        min(c.values()) < 0
        or c["new_hh"] != 0
        or sum(c[f"new_{kind}"] for kind in ("hh", "hp", "ph", "pp")) != new
        or c["new_hp"] + c["new_pp"] != c["incorrect"]
        or c["new_ph"] + c["new_pp"] != c["policy_start_pairs"]
        or c["lost_start_only"] + c["lost_target_only"] + c["lost_both"] != lost
        or c["lost_target_only"] + c["lost_both"] != c["omitted"]
    ):
        raise ArithmeticError("Inconsistent pair decomposition")
    missed = c["runs"] - c["covered"]
    return dict(
        **_identity(key),
        **c,
        **_mass_overlap(parts, c),
        introduced=new,
        symmetric_difference=changes,
        pair_retention=_ratio(c["shared"], c["baseline"]),
        turnover=_ratio(changes, c["baseline"] + c["retained"]),
        jaccard=_ratio(c["shared"], c["baseline"] + new),
        policy_start_share=_ratio(c["policy_start_pairs"], new),
        policy_target_share=_ratio(c["incorrect"], new),
        both_policy_share=_ratio(c["new_pp"], new),
        either_policy_share=_ratio(new - c["new_hh"], new),
        lost=lost,
        added_human=c["retained"] - c["incorrect"] - c["shared"],
        unreachable=c["selected"] - c["exposed"],
        occurrence=_ratio(c["incorrect"], c["retained"]),
        window=_ratio(c["window_bad"], c["windows"] - c["empty"]),
        source=_ratio(c["policy_exposed"], c["exposed"]),
        loss=_ratio(lost, c["baseline"]),
        coverage_loss=_ratio(missed, c["runs"]),
        coverage=_ratio(c["covered"], c["runs"]),
        empty_rate=_ratio(c["empty"], c["windows"]),
        action_coverage=_ratio(c["exposed"] - c["policy_exposed"], c["human"]),
        tv=tv,
        before_share=_ratio(c["baseline"], totals["baseline"]),
        after_share=_ratio(c["retained"], totals["retained"]),
    )


def _scenario(groups, mode, d, horizons):
    grids = {key: _grid(group, mode, d) for key, group in groups.items()}
    for k in horizons:
        parts = {}
        totals = Counter()
        for key, grid in grids.items():
            c, targets, starts = _measure(grid, mode, k)
            c.update(episodes=len(groups[key]), frames=sum(ep.length for ep in groups[key]))
            parts[key] = c, targets, starts
            totals.update(c)
        # Normalize once over the entire frame universe for pooled TV.
        tv = None
        if totals["baseline"] and totals["retained"]:
            tv = sum(
                _tv(a, b, totals["baseline"], totals["retained"])
                for _, (a, b, _), _ in parts.values()
            )
        rows = [_row(None, totals, tv, totals, parts.values())]
        for key, part in parts.items():
            c, (a, b, _), _ = part
            rows.append(_row(key, c, _tv(a, b, c["baseline"], c["retained"]), totals, [part]))
        task_tv = None
        if tv is not None:
            task_tv = sum(abs(r["before_share"] - r["after_share"]) for r in rows[1:]) / 2
        for row in rows:
            yield dict(mode=mode, shift=d, horizon=k, **row, task_tv=task_tv)


def _groups(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["scope"], r["dataset"], r["revision"], r["task"], r["mode"], r["horizon"]].append(
            r
        )
    for (scope, dataset, revision, task, mode, k), group in groups.items():
        yield (
            dict(scope=scope, dataset=dataset, revision=revision, task=task, mode=mode, horizon=k),
            group,
        )


def reverse_stress(rows, thresholds=THRESHOLDS):
    """Smallest tested nonzero magnitude exceeding each fraction, without interpolation."""
    limits = tuple(thresholds)
    if not limits or any(type(x) not in (float, int) or not 0 <= x <= 1 for x in limits):
        raise ValueError("Provide fractional thresholds in [0,1]")
    result = []
    for key, group in _groups(rows):
        for sign in (-1, 1):
            ordered = sorted(
                (r for r in group if sign * r["shift"] > 0), key=lambda r: abs(r["shift"])
            )
            for metric in METRICS:
                valid = [r for r in ordered if r[metric] is not None]
                for limit in dict.fromkeys(limits):
                    hit = next((r for r in valid if r[metric] > limit), None)
                    result.append(
                        dict(
                            **key,
                            direction=sign,
                            metric=metric,
                            threshold=limit,
                            tested=len(ordered),
                            defined=len(valid),
                            shift=hit["shift"] if hit else None,
                            value=hit[metric] if hit else None,
                        )
                    )
    return result


def _paired(rows):
    for key, group in _groups(rows):
        by_shift = {r["shift"]: r for r in group}
        for d, positive in by_shift.items():
            if d > 0 and -d in by_shift:
                negative = by_shift[-d]
                out = dict(**key, magnitude=d)
                for m in (*METRICS, *PAIR_METRICS):
                    a, b = negative[m], positive[m]
                    out[m + "_ratio"] = _ratio(b, a) if b is not None else None
                    out[m + "_difference"] = b - a if None not in (a, b) else None
                yield out


def analyze_stress(
    traces,
    horizons=HORIZONS,
    *,
    shifts=range(-5, 6),
    modes=("coupled",),
    seed=0,
    thresholds=THRESHOLDS,
):
    """Use the intersection of valid original episodes over every requested mode and shift.

    Translations move both boundaries. Takeover, handback, resize and jitter change
    the annotation for both selectors. Positive resize expands, negative contracts.
    """
    horizons, shifts, modes, thresholds = map(tuple, (horizons, shifts, modes, thresholds))
    if not horizons or any(type(h) is not int or h < 1 for h in horizons):
        raise ValueError("Expected positive integer horizons")
    if not shifts or any(type(d) is not int for d in shifts) or type(seed) is not int:
        raise ValueError("Expected integer shifts and seed")
    if not modes or any(m not in MODES for m in modes):
        raise ValueError(f"Choose stress modes from {MODES}")
    horizons = list(dict.fromkeys(horizons))
    shifts = list(dict.fromkeys(shifts))
    modes = list(dict.fromkeys(modes))
    scenarios = [(m, d) for m in modes for d in shifts]
    groups, population = _population(traces, scenarios, seed)
    rows = [r for m, d in scenarios for r in _scenario(groups, m, d, horizons)]
    return dict(
        settings=dict(
            horizons=horizons, shifts=shifts, modes=modes, seed=seed, thresholds=list(thresholds)
        ),
        population=population,
        rows=rows,
        paired=list(_paired(rows)),
        reverse=reverse_stress(rows, thresholds),
    )
