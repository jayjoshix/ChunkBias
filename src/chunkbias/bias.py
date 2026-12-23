"""Shared-support human action, task and run-length distribution comparisons."""

import numpy as np

from .exposure import HORIZONS, _ratio
from .rebalance import OBJECTIVES, ExposurePlan


def compare_mass(reference, result):
    """Normalize nonnegative masses on the same ordered support. JSD is in bits."""
    a, b = (np.asarray(v, dtype=float) for v in (reference, result))
    if (
        a.shape != b.shape
        or a.ndim != 1
        or any(not np.isfinite(v).all() or (v < 0).any() for v in (a, b))
    ):
        raise ValueError("Expected finite nonnegative vectors on matching support")
    if not a.any() or not b.any():
        return dict(tv=None, js_bits=None, hhi=None, effective=None)

    def normalize(x):
        scaled = x / x.max()
        return scaled / scaled.sum()

    p, q = normalize(a), normalize(b)
    combined = p + q

    def kl(x):
        nz = x > 0
        return float(np.sum(x[nz] * np.log2(2 * x[nz] / combined[nz])))

    hhi = float((q * q).sum())
    return dict(
        tv=float(np.clip(np.abs(p - q).sum() / 2, 0, 1)),
        js_bits=float(np.clip((kl(p) + kl(q)) / 2, 0, 1)),
        hhi=hhi,
        effective=min(float(np.count_nonzero(q)), 1 / hhi),
    )


def _percentiles(values, frequencies):
    """Quantiles over occurrences without materializing repeated weights."""
    order = np.argsort(values)
    x = values[order]
    end = np.cumsum(frequencies[order])

    def quantile(p):
        if not len(end):
            return None
        rank, rem = divmod((int(end[-1]) - 1) * p, 100)
        lo = x[np.searchsorted(end, rank, side="right")]
        hi = x[np.searchsorted(end, rank + bool(rem), side="right")]
        return float(lo + (hi - lo) * rem / 100)

    return {
        key: quantile(p)
        for key, p in zip(
            ("min", "p01", "p05", "p10", "median", "p90", "p95", "p99", "max"),
            (0, 1, 5, 10, 50, 90, 95, 99, 100),
            strict=True,
        )
    }


def _lengths(plan, buckets, seconds, exact):
    if sum((buckets is not None, seconds is not None, exact)) > 1:
        raise ValueError("Choose one length grouping")
    if exact:
        values, ids = np.unique(plan.lengths, return_inverse=True)
        return ids, [
            dict(bucket=str(n), unit="frames", lower=int(n), upper=int(n) + 1) for n in values
        ]
    if buckets is None and seconds is None:
        k = plan.horizon
        return (plan.lengths >= k).astype(int), [
            dict(bucket="short", unit="frames", lower=0, upper=k),
            dict(bucket="long", unit="frames", lower=k, upper=None),
        ]
    durations = seconds is not None
    edges = list(seconds if durations else buckets)
    if (
        not edges
        or any(
            type(n) not in ((int, float) if durations else (int,)) or not np.isfinite(n) or n <= 0
            for n in edges
        )
        or sorted(set(edges)) != edges
    ):
        raise ValueError("Choose increasing positive bucket edges")
    if durations and not np.isfinite(plan.seconds).all():
        raise ValueError("Seconds require verified regular timestamps on all human runs")
    ids = np.searchsorted(edges, plan.seconds if durations else plan.lengths, side="right")
    return ids, [
        dict(
            bucket=f"[{left},{right if right is not None else 'inf'})",
            unit="seconds" if durations else "frames",
            lower=left,
            upper=right,
        )
        for left, right in zip([0, *edges], [*edges, None], strict=True)
    ]


def _groups(plan, ids, labels, counts, mass):
    """Group by the target's original run, independent of the anchor."""
    strict = plan.by_run((plan.counts["strict"] > 0).astype(np.int64))
    retained = plan.by_run((counts > 0).astype(np.int64))
    totals = plan.by_run(counts)
    amounts = plan.by_run(mass)
    # Sort once for all medians, including exact-length bins.
    action_groups = np.repeat(ids, plan.lengths)
    ordered = counts[np.argsort(action_groups, kind="stable")]
    n, total = len(counts), float(amounts.sum())
    start = 0
    rows = []
    for j, label in enumerate(labels):
        which = ids == j
        frames = int(plan.lengths[which].sum())
        active = int(totals[which].sum())
        raw = _ratio(frames, n)
        share = _ratio(min(total, float(amounts[which].sum())), total)
        rows.append(
            dict(
                **label,
                runs=int(which.sum()),
                human_frames=frames,
                original_share=raw,
                human_targets=active,
                share=share,
                shift_pp=100 * (share - raw) if share is not None else None,
                amplification=_ratio(share, raw) if share is not None else None,
                mean_reuse=_ratio(active, frames),
                median_reuse=float(np.median(ordered[start : start + frames])) if frames else None,
                retained_actions=int(retained[which].sum()),
                retained_runs=int(np.count_nonzero(retained[which])),
                strict_actions=int(strict[which].sum()),
                strict_runs=int(np.count_nonzero(strict[which])),
                strict_retention=_ratio(int(strict[which].sum()), frames),
            )
        )
        start += frames
    metrics = compare_mass([r["human_frames"] for r in rows], [r["share"] or 0 for r in rows])
    return rows, metrics


def describe(plan, strategy="masked", objective=None, *, buckets=None, seconds=None, exact=False):
    """Human distributions condition on human targets, even for unmasked starts."""
    if strategy not in ("original", "human", "masked", "strict", "stop"):
        raise ValueError("Invalid comparison strategy")
    mode = "masked" if strategy in ("human", "original") else strategy
    counts = plan.counts[mode]
    if strategy == "original":
        counts = np.ones_like(counts)
    active = counts > 0
    human = int(counts.sum())
    if objective is not None:
        weights = plan.weights(objective, strategy)
        w = weights.occurrence
        missing = weights.unreachable_mass
    else:
        w = active / max(human, 1)
        missing = None
    mass = w * counts
    task_labels = [
        dict(dataset=t[0], revision=t[1], task=t[2], frames=int(n))
        for t, n in zip(plan.tasks, plan.frames, strict=True)
    ]
    tasks, task_metrics = _groups(plan, plan.task_ids, task_labels, counts, mass)
    lengths, length_metrics = _groups(plan, *_lengths(plan, buckets, seconds, exact), counts, mass)
    action = compare_mass(np.ones(len(mass)), mass)
    ranked = np.sort(mass[active])[::-1]
    for p in (1, 5, 10):
        action[f"top_{p}"] = float(ranked[: (p * len(ranked) + 99) // 100].sum()) if human else None
    stats = plan.windows[mode]
    policy = stats["policy_targets"] if strategy == "human" else 0
    unknown = stats["unknown_targets"] if strategy == "human" else 0
    retained = int(np.count_nonzero(plan.by_run(counts)))
    return dict(
        horizon=plan.horizon,
        padding=plan.padding,
        strategy=strategy,
        objective=objective,
        frames=int(plan.frames.sum()),
        unknown_frames=plan.unknown,
        human_frames=len(counts),
        runs=len(plan.runs),
        windows=stats["windows"] if strategy != "original" else None,
        human_targets=human,
        policy_targets=policy,
        unknown_targets=unknown,
        supervised=human + policy + unknown,
        retained_actions=len(ranked),
        retained_runs=retained,
        missing_actions=len(counts) - len(ranked),
        missing_runs=len(plan.runs) - retained,
        missing_tasks=[
            i for i, t in enumerate(tasks) if t["human_frames"] and not t["retained_actions"]
        ],
        unreachable_mass=missing,
        aggregate_mass=float(mass.sum()),
        occurrence_weight=_percentiles(w[active], counts[active]),
        action=action,
        task_metrics=task_metrics,
        length_metrics=length_metrics,
        tasks=tasks,
        lengths=lengths,
    )


def compare(traces, horizons=HORIZONS, *, padding="clip", **grouping):
    """Original and four sampling rules plus all four masked objectives."""
    traces = tuple(traces)
    rows = []
    for k in dict.fromkeys(horizons):
        plan = ExposurePlan(traces, k, padding=padding)
        for strategy in ("original", "human", "strict", "masked", "stop"):
            rows.append(describe(plan, strategy, **grouping))
        for objective in OBJECTIVES:
            rows.append(describe(plan, "masked", objective, **grouping))
    if not rows:
        raise ValueError("Provide at least one horizon")
    return rows
