"""Slow test oracle independent of the production run and window iterators."""

from itertools import groupby

from chunkbias.models import Control

H, P = Control.HUMAN, Control.POLICY


def reference(values, times, fps, pre, post):
    """Partition first, then select every policy-only prefix/suffix in budget."""
    cuts = (
        [0]
        + [i for i in range(1, len(times)) if times[i] - times[i - 1] > 1.5 / fps]
        + [len(values)]
    )
    for lo, hi in zip(cuts, cuts[1:], strict=False):
        for control, group in groupby(range(lo, hi), key=values.__getitem__):
            if control != H:
                continue
            indices = list(group)
            a, b = indices[0], indices[-1] + 1
            left = [
                j
                for j in range(lo, a)
                if pre and times[a] - times[j] <= pre + 1e-5 and set(values[j:a]) == {P}
            ]
            right = [
                j
                for j in range(b, hi)
                if post and times[j] - times[b - 1] <= post + 1e-5 and set(values[b : j + 1]) == {P}
            ]
            yield (min(left, default=a), a, b, max(right, default=b - 1) + 1)
