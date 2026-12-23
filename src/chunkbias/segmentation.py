"""All intervals are half-open, in episode-local frame coordinates."""

from collections.abc import Iterator

from .models import Control, Episode, Window


def runs(controls: list[Control], breaks: set[int]) -> Iterator[tuple[int, int]]:
    start = None
    for i, value in enumerate(controls):
        if start is not None and (i in breaks or value != Control.HUMAN):
            yield start, i
            start = None
        if start is None and value == Control.HUMAN:
            start = i
    if start is not None:
        yield start, len(controls)


def windows(ep: Episode, pre: float, post: float) -> Iterator[Window]:
    """Walk away from each edge until time or the first barrier is reached."""

    def extend(edge: int, step: int, seconds: float) -> tuple[int, str]:
        i = edge
        while seconds > 0:
            j = i + step
            # More than one irregular sample can fall within the rounding tolerance.
            at_limit = i != edge and abs(ep.times[i] - ep.times[edge]) >= seconds - 1e-5
            if j < 0 or j >= len(ep.controls):
                return i, "limit" if at_limit else "episode"
            if max(i, j) in ep.breaks:
                return i, "limit" if at_limit else "gap"
            if abs(ep.times[j] - ep.times[edge]) > seconds + 1e-5:
                break
            if ep.controls[j] != Control.POLICY:
                return i, "limit" if at_limit else ep.controls[j].value.lower()
            i = j
        return i, "limit"

    for a, b in ep.runs:
        left, l_reason = extend(a, -1, pre)
        right, r_reason = extend(b - 1, 1, post)
        labels = []
        if a == 0 and b == len(ep.controls):
            labels.append("correction_only")
        if pre and left == a:
            labels.append("missing_pre_context")
        if post and right == b - 1:
            labels.append("missing_post_context")
        if r_reason == "human":
            labels.append("interrupted_handback")
        if "unknown" in (l_reason, r_reason):
            labels.append("unknown_control_context")
        if "gap" in (l_reason, r_reason):
            labels.append("timestamp_gap")
        if not labels:
            labels.append("full_context" if l_reason == r_reason == "limit" else "clipped_context")
        yield Window(ep.number, left, right + 1, a, b, labels, l_reason, r_reason)
