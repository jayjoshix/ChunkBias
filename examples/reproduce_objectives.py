"""Offline replay of the metadata, scheduling and exclusion experiments."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from chunkbias.audit import audit
from chunkbias.exclusion import interval_exclusion
from chunkbias.partition import schedule

if __package__:
    from .reproduce_exposure import read_pinned
else:
    from reproduce_exposure import read_pinned

FIXTURES = Path(__file__).parent / "objectives"


def metadata(lengths, h, b, seed):
    ends = np.repeat(np.cumsum(lengths), lengths)
    order = list(range(len(ends)))
    random.Random(seed).shuffle(order)
    starts = np.array(order[: len(order) // b * b])
    remaining = ends[starts] - starts
    v = np.minimum(remaining, h)
    f = np.clip(v - remaining + 10, 0, v)
    w = (remaining > 10).astype(float)
    arms, _ = schedule(v, batch_size=b, outer="mean", weights=w)
    pooled, unit, zero = (arms[k] for k in ("pooled", "window", "provided"))
    half = (unit + zero) / 2
    scale = (zero * v).sum()
    result = dict(
        used=len(starts),
        omitted=len(ends) - len(starts),
        batches=len(starts) // b,
        unequal_batches=int(np.count_nonzero(np.ptp(v.reshape(-1, b), axis=1))),
        batch_valid=(f * pooled).sum(),
        sample_unit=(f * unit).sum(),
        sample_half=(f * half).sum() / (v * half).sum(),
        sample_zero=(f * zero).sum() / scale,
        sample_zero_scale=scale,
        sample_zero_absolute=(f * zero).sum(),
    )
    # Merge all occurrences of the same source row by a range sum. No materialized H grid.
    for label, arm in [("ones", unit), ("zero", zero)]:
        delta = arm / (v * arm).sum() - pooled / (v * pooled).sum()
        boundary = np.bincount(starts, delta, minlength=len(ends) + 1)
        boundary -= np.bincount(starts + v, delta, minlength=len(ends) + 1)
        result[label + "_source"] = np.abs(boundary.cumsum()[:-1]).sum() / 2
        result[label + "_occurrence"] = (np.abs(delta) * v).sum() / 2
    return result


def grid():
    for k, meta in json.loads((FIXTURES / "lengths.json").read_text()).items():
        for h in (10, 30, 50):
            for b in (1, 8, 32):
                for seed in range(42, 52):
                    yield dict(
                        dataset=k,
                        horizon=h,
                        batch=b,
                        seed=seed,
                        **metadata(meta["lengths"], h, b, seed),
                    )


def human_grid(data, h):
    """Human targets only. Preserve gaps when finding the last reachable action."""
    parts = []
    for episodes in data.values():
        for _, n, runs in episodes:
            if not runs:
                continue
            flags = np.zeros(n, bool)
            for a, b in runs:
                flags[a:b] = True
            idx = np.flatnonzero(flags)
            cuts = np.r_[0, np.flatnonzero(np.diff(idx) > 1) + 1, len(idx)]
            lengths = np.diff(cuts)
            left = np.arange(len(idx))
            parts.append(
                (
                    np.searchsorted(idx, idx + h) - left,
                    np.repeat(lengths, lengths) < 100,
                    np.repeat(cuts[1:], lengths) - left <= 10,
                )
            )
    return tuple(np.concatenate(col) for col in zip(*parts, strict=True))


def partitions(valid, short, tail):
    def count(mark):
        prefix = np.r_[0, np.cumsum(mark)]
        return prefix[np.arange(len(valid)) + valid] - prefix[:-1]

    f, t = count(short), count(tail)
    rows = []
    for seed in range(42, 52):
        ix = np.random.default_rng(seed).permutation(len(valid))[: len(valid) // 32 * 32]
        v = valid[ix]
        for bucket in (False, True):
            for b in (32, 16, 8, 4, 2, 1):
                arms, _ = schedule(
                    v, batch_size=32, accumulation=32 // b, outer="mean", bucket=bucket
                )
                rows.append(
                    dict(
                        seed=seed,
                        schedule="bucket" if bucket else "shuffle",
                        b=b,
                        short=(arms["pooled"] * f[ix]).sum(),
                        tail=(arms["pooled"] * t[ix]).sum(),
                        window=(arms["window"] * f[ix]).sum(),
                    )
                )
    return dict(
        starts=len(valid),
        pairs=int(valid.sum()),
        used=len(ix),
        short_raw=short.mean(),
        occurrence=f.sum() / valid.sum(),
        rows=rows,
    )


def reproduce(root):
    data = read_pinned(root, False)
    support = []
    for h in (10, 50, 100):
        v, short, tail = human_grid(data, h)
        support.append(dict(h=h, **interval_exclusion(v, tail)))
    return dict(partition=partitions(v, short, tail), exclusion=support)


def fixtures():
    results = {}
    for name in ("two-windows", "masked", "cropped", "weights", "scale", "equal"):
        slots = []
        report = audit(json.loads((FIXTURES / f"{name}.json").read_text()), emit=slots.append)
        results[name] = dict(
            objectives=report["objectives"],
            diff=report["comparisons"]["pooled_to_provided"],
            slots=slots,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = list(grid())
    with (args.output / "replay.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(fixtures=fixtures())
    if args.summaries:
        result.update(reproduce(args.summaries))
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
