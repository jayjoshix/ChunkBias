"""Counterfactual local reductions on the very same draw ordinals."""

import numpy as np

from .audit import _audit, coefficients, validate_header, validated_groups


def schedule(valid, *, batch_size, accumulation=1, outer, bucket=False, weights=None):
    """Return per-active-slot coefficients indexed by original draw, plus group numbers.

    batch_size is draws per update. Keep the final partial update and average updates.
    Each microbatch is a local reduction. No optimizer or rank behavior is inferred.
    """
    if (
        any(type(n) is not int or n <= 0 for n in (batch_size, accumulation))
        or batch_size % accumulation
    ):
        raise ValueError("Require a positive update size divisible by accumulation steps")
    if outer not in ("mean", "sum", "valid") or type(bucket) is not bool:
        raise ValueError("Select mean, sum or valid outer scaling and Boolean bucketing")
    valid = np.asarray(valid)
    if valid.ndim != 1 or not valid.size or valid.dtype.kind not in "iu" or (valid < 0).any():
        raise ValueError("Require a vector of nonnegative valid counts")
    if weights is not None:
        weights = np.asarray(weights)
        if (
            weights.shape != valid.shape
            or weights.dtype.kind not in "iuf"
            or not np.isfinite(weights).all()
            or (weights < 0).any()
        ):
            raise ValueError("Require one nonnegative, finite weight per draw")
    n = len(valid)
    if int(valid.max()) * min(batch_size, n) > np.iinfo(np.int64).max:
        raise ValueError("Batch count overflow")
    v = valid.astype(np.int64, copy=False)
    micro = batch_size // accumulation
    updates = (n + batch_size - 1) // batch_size
    if bucket:
        order = np.argsort(v, kind="stable")
        positions = np.empty_like(order)
        positions[order] = np.arange(n)
        v = v[order]
    else:
        positions = np.arange(n)
    group = positions // micro
    starts = np.arange(0, n, micro)
    size = np.diff(np.append(starts, n))
    totals = np.add.reduceat(v, starts)
    if outer == "valid":
        # Cancellation of local denominators is exact, including a final short update.
        per_update = np.add.reduceat(totals, np.arange(0, len(totals), accumulation))
        pooled = (1 / updates) / np.maximum(per_update[positions // batch_size], 1)
        return {"pooled": pooled}, group
    if outer == "sum":
        scale = 1 / updates
    else:
        divisors = np.full(len(totals), accumulation)
        last = (updates - 1) * accumulation
        divisors[last:] = len(totals) - last
        scale = (1 / updates) / divisors[group]
    return coefficients(valid, totals[group], size[group], scale, weights), group


def partition(data, *, reducer=None, batch_size, accumulation=1, outer, bucket=False):
    """Repartition a fixed trace and compare with its recorded group boundaries/scales."""
    count, _ = validate_header(data)
    selection = "override"
    if reducer is None:
        selection = "observed" if "observed" in data else "default"
        reducer = data.get("observed", "pooled")
        if reducer == "explicit":
            raise ValueError(
                "Cannot repartition explicit coefficients automatically. "
                "Choose a supported reducer for a counterfactual."
            )
    if reducer not in ("pooled", "window", "provided"):
        raise ValueError("Unsupported partition reducer")
    if outer == "valid" and reducer != "pooled":
        raise ValueError("The valid outer rule requires the pooled reducer")
    groups = list(validated_groups(data, count))
    draws = [s for group in groups for s in group]
    valid = [sum(s["mask"]) for s in draws]
    weights = [s["weight"] for s in draws] if "weight" in draws[0] else None
    arms, group = schedule(
        valid,
        batch_size=batch_size,
        accumulation=accumulation,
        outer=outer,
        bucket=bucket,
        weights=weights,
    )
    if reducer not in arms:
        raise ValueError("Missing weights or unsupported reducer for outer scaling")
    report = _audit(
        dict(data, groups=groups), emit=None, alternative=(reducer, arms[reducer], group)
    )
    report["schedule"] = dict(
        reducer=reducer,
        reducer_source=selection,
        batch_size=batch_size,
        accumulation=accumulation,
        microbatch=batch_size // accumulation,
        outer=outer,
        bucket=bucket,
        groups=int(group.max()) + 1,
        updates=(len(draws) + batch_size - 1) // batch_size,
        tail="keep",
    )
    return report
