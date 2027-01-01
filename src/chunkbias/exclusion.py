"""Zero-leakage support certificates for nonnegative weights tied by source start."""

import numpy as np

from .audit import region, validate_header, validated_groups


def _certificate(start, left, right, targets, forbidden, scale):
    # Each draw is a slice of the target array. Dense intervals may share storage.
    valid = right - left
    cumulative = np.r_[0, np.cumsum(forbidden[targets])]
    hits = cumulative[right] - cumulative[left]
    enabled = (scale > 0) & (valid > 0)
    unsafe = np.zeros(len(forbidden), bool)
    unsafe[start[enabled & (hits > 0)]] = True
    desired = ~forbidden
    rows = {}
    coverage = {}
    for rule, keep in (
        ("baseline", enabled),
        ("zero_starts", enabled & ~forbidden[start]),
        ("safe", enabled & ~unsafe[start]),
        ("direct_mask", enabled & (valid > hits)),
    ):
        # Use integer coverage for support, never a floating-point positivity threshold.
        def sweep(weight=None, keep=keep):
            length = len(targets) + 1
            diff = np.bincount(left[keep], weights=weight, minlength=length)
            diff -= np.bincount(right[keep], weights=weight, minlength=length)
            return diff[:-1].cumsum()

        supported = np.zeros(len(forbidden), bool)
        supported[targets[sweep() > 0]] = True
        direct = rule == "direct_mask"
        if direct:
            supported &= desired
        coverage[rule] = supported
        with np.errstate(over="ignore"):
            total = float(scale[keep].sum())
        if not np.isfinite(total):
            raise ValueError("Nonfinite exclusion total")
        weight = scale[keep] / (valid - hits if direct else valid)[keep]
        if (weight == 0).any():
            raise ValueError("Exclusion coefficient underflow")
        absolute = 0.0 if direct else float(np.sum(hits[keep] * weight))
        mass = np.bincount(targets, weights=sweep(weight), minlength=len(forbidden))
        mass[~supported] = 0
        rows[rule] = dict(
            nonempty=int(keep.sum()),
            hit=int((supported & forbidden).sum()),
            retained=int((supported & desired).sum()),
            total=total,
            unwanted_mass=absolute,
            unwanted_share=min(1.0, absolute / total) if total else None,
            max_source=float(mass.max() / total) if total else None,
        )
    lost = coverage["direct_mask"] & ~coverage["safe"]
    reachable = rows["direct_mask"]["retained"]
    return dict(
        marked=int(forbidden.sum()),
        desired=int(desired.sum()),
        previously_unsupported=int(desired.sum()) - reachable,
        max_retained=rows["safe"]["retained"],
        collateral=int(lost.sum()),
        feasible=not bool(lost.any()),
        rules=rows,
    ), lost


def interval_exclusion(valid, forbidden):
    """Fully enumerated timeline with one forward [i,i+valid[i]) window per row."""
    valid = np.asarray(valid)
    forbidden = np.asarray(forbidden)
    n = valid.size
    if (
        valid.ndim != 1
        or not n
        or valid.dtype.kind not in "iu"
        or forbidden.shape != valid.shape
        or forbidden.dtype.kind != "b"
        or (valid < 0).any()
        or (valid > n - np.arange(n)).any()
    ):
        raise ValueError("Invalid compressed forward intervals or forbidden set")
    ix = np.arange(n)
    result, lost = _certificate(
        ix, ix, ix + valid.astype(np.int64), ix, forbidden, np.full(n, 1 / n)
    )
    result.update(scope="enumerated_intervals", lost_examples=np.flatnonzero(lost)[:5].tolist())
    return result


def exclusion(data, exclude, *, complete=False):
    """Compare four equal-window interventions, replacing any recorded sample weights.

    complete attests that every eligible draw and downstream mask was enumerated.
    Repeated original starts share a scalar even if clip-local masks differ.
    """
    count, _ = validate_header(data)
    forbidden = region(data["lengths"], exclude)
    if not forbidden or type(complete) is not bool:
        raise ValueError("Require a nonempty exclusion set and Boolean completeness flag")
    # Sparse IDs avoid allocating full episodes for a partial trace.
    keys = {}

    def index(key):
        return keys.setdefault(key, len(keys))

    for key in sorted(forbidden):
        index(key)
    starts, targets, bounds, scales = [], [], [0], []
    for g, group in enumerate(validated_groups(data, count)):
        if g == 0:
            replaced_weights = "weight" in group[0] or "explicit" in group[0]
        scale = data["scales"][g] if "scales" in data else 1 / count
        per_draw = scale / len(group)
        if scale and not per_draw:
            raise ValueError("Exclusion scale underflow")
        for s in group:
            src = s["source"]
            starts.append(index((src, s["start"])))
            targets.extend(
                index((src, t)) for t, use in zip(s["ids"], s["mask"], strict=True) if use
            )
            bounds.append(len(targets))
            scales.append(per_draw)
    bounds = np.array(bounds)
    result, lost = _certificate(
        np.asarray(starts),
        bounds[:-1],
        bounds[1:],
        np.array(targets, dtype=np.int64),
        np.arange(len(keys)) < len(forbidden),
        np.array(scales),
    )
    result["desired"] = sum(data["lengths"].values()) - len(forbidden)
    result["previously_unsupported"] = (
        result["desired"] - result["rules"]["direct_mask"]["retained"]
    )
    examples = [list(k) for k, v in keys.items() if lost[v]][:5]
    leak = None
    if result["rules"]["zero_starts"]["hit"]:
        by_id = list(keys)
        for draw, start in enumerate(starts):
            if not scales[draw] or start < len(forbidden):
                continue
            first, last = bounds[draw : draw + 2]
            hit = next((target for target in targets[first:last] if target < len(forbidden)), None)
            if hit is not None:
                leak = dict(
                    draw=draw,
                    start=list(by_id[start]),
                    target=list(by_id[hit]),
                    coefficient=float(scales[draw] / (last - first)),
                )
                break
    result.update(
        schema="chunkbias.exclusion/1",
        observed=data.get("observed"),
        reducer="window",
        replaced_weights=replaced_weights,
        scope="declared_complete" if complete else "observed",
        draws=len(starts),
        starts=len(set(starts)),
        lost_examples=examples,
        leak_example=leak,
        origins=data.get("origins"),
    )
    return result
