import math
from itertools import accumulate
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from reference import reference

from chunkbias.models import Control
from chunkbias.segmentation import runs, windows
from chunkbias.validation import parse_ranges, timing

P, H, U = Control.POLICY, Control.HUMAN, Control.UNKNOWN


def episode(values, breaks=None):
    return SimpleNamespace(
        number=7,
        controls=values,
        times=[i / 10 for i in range(len(values))],
        breaks=breaks or set(),
        runs=list(runs(values, breaks or set())),
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], []),
        ([P, P], []),
        ([H], [(0, 1)]),
        ([H, H], [(0, 2)]),
        ([H, P, H], [(0, 1), (2, 3)]),
        ([P, H, U, H, H, P], [(1, 2), (3, 5)]),
        ([U], []),
        ([U, P, H], [(2, 3)]),
    ],
)
def test_runs(values, expected):
    assert list(runs(values, set())) == expected


@given(
    st.lists(st.sampled_from([H, P, U]), min_size=1, max_size=120),
    st.sets(st.integers(1, 119), max_size=8),
    st.integers(0, 20),
    st.integers(0, 20),
)
def test_window_invariants(values, breaks, pre, post):
    ep = episode(values, breaks)
    out = list(windows(ep, pre / 10, post / 10))
    human = []
    for w in out:
        a, b = w.human_start, w.human_stop
        assert w.episode == 7 and 0 <= w.start <= a < b <= w.stop <= len(values)
        assert a - w.start <= pre and w.stop - b <= post
        assert all(x == P for x in values[w.start : a] + values[b : w.stop])
        assert all(x == H for x in values[a:b])
        assert not breaks.intersection(range(w.start + 1, w.stop))
        human.extend(range(a, b))
    assert human == [i for i, c in enumerate(values) if c == H]
    assert out == list(windows(ep, pre / 10, post / 10))


def test_single_policy_frame_can_appear_twice():
    ep = episode([P, H, P, H, H, P])
    a, b = windows(ep, 2, 3)
    assert (a.start, a.stop, b.start, b.stop) == (0, 3, 2, 6)
    assert "interrupted_handback" in a.labels
    assert b.left_boundary == "human"


def test_missing_context_and_unknown():
    ep = episode([H, U, H])
    x, y = windows(ep, 1, 1)
    assert "unknown_control_context" in x.labels
    assert {"missing_post_context", "missing_pre_context"} <= set(y.labels)
    assert "correction_only" in next(windows(episode([H, H]), 1, 1)).labels


def test_fractional_times():
    ep = episode([P, P, H, P, P])
    ep.times = [0, 0.11, 0.2, 0.305, 0.41]
    w = next(windows(ep, 0.095, 0.1))
    assert (w.start, w.stop) == (1, 3)
    assert math.isclose(ep.times[2] - ep.times[1], 0.09)


@settings(max_examples=350, deadline=None)
@given(
    st.lists(
        st.tuples(st.sampled_from([H, P, U]), st.sampled_from([0.00001, 0.6, 1.0, 1.4, 1.8, 5.0])),
        max_size=45,
    ),
    st.sampled_from([10, 15, 30000 / 1001]),
    st.sampled_from([0, 7.25, 12000.0]),
    st.sampled_from([0, 0.000001, 0.033, 0.1, 0.2, 40]),
    st.sampled_from([0, 0.000001, 0.1, 0.2, 40]),
)
@example([(H, 1.0), (P, 1.0), (P, 0.00001)], 10, 0, 0, 0.1)
@example([], 15, 0, 0, 0)
def test_against_partition_reference(samples, fps, start, pre, post):
    values = [x for x, _ in samples]
    times = list(accumulate((dt / fps for _, dt in samples), initial=start))[1:]
    errors = []
    clock, gaps, _ = timing(times, fps, lambda code, level, *args: errors.append(level))
    assert "ERROR" not in errors
    ep = episode(values, gaps)
    ep.times = clock
    actual = [(w.start, w.human_start, w.human_stop, w.stop) for w in windows(ep, pre, post)]
    assert actual == list(reference(values, times, fps, pre, post))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        [1],
        [{}],
        [{"start_frame": 1, "end_frame": 0}],
        [{"start_frame": 0, "end_frame": 3}],
        [{"start_frame": -1, "end_frame": 1}],
        [{"start_frame": 0, "end_frame": 1}] * 2,
        [{"start_frame": True, "end_frame": 1}],
    ],
)
def test_invalid_ranges(bad):
    with pytest.raises(ValueError):
        parse_ranges(bad, 3)
