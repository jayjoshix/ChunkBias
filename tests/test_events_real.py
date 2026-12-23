"""Event regression fixture. Obtain the pinned summaries with examples/reproduce_events.py."""

import os
from pathlib import Path

import numpy as np
import pytest

from chunkbias.event_exposure import EventExposure
from chunkbias.event_report import analyze_events
from chunkbias.exposure import HORIZONS
from chunkbias.exposure_io import load_traces
from chunkbias.rebalance import ExposurePlan

pytestmark = pytest.mark.real


@pytest.fixture(scope="module")
def summaries():
    # The pytest entry point does not always put the checkout on sys.path.
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
        from reproduce_exposure import read_pinned

    root = Path(os.environ.get("CHUNKBIAS_SUMMARIES", "artifacts/exposure-summaries"))
    if not root.exists() and "CHUNKBIAS_SUMMARIES" not in os.environ:
        pytest.skip("Fetch pinned summaries or set CHUNKBIAS_SUMMARIES")
    read_pinned(root, False)
    return load_traces(root, summaries=True)[0]


@pytest.fixture(scope="module")
def study(summaries):
    return analyze_events(summaries, max_offset=9, objectives=[None, "uniform-source-actions"])


def test_case(summaries):
    t = next(t for t in summaries if t.number == 7 and t.task == "clean_stains_off_tabletop")
    assert t.labels == bytes([1]) * 645 + bytes(196) + bytes([1]) * 52 + bytes(88) + bytes(
        [1]
    ) * 94 + bytes(201)
    i = EventExposure(ExposurePlan([t], 100))
    target = next(r for r in i.actions() if r["frame"] == 893)
    assert (target["occurrences"], target["earlier"], target["same"], target["nearest_gap"]) == (
        48,
        47,
        1,
        52,
    )
    assert [s for s, c in enumerate(t.labels) if not c and 893 in range(s, s + 100)] == [
        *range(794, 841),
        893,
    ]
    assert i.right.tolist() == ["policy", "policy", "episode"]


def test_all_references(study):
    s = study["source"]
    assert (len(s["tasks"]), s["episodes"], s["frames"], s["actions"], s["runs"]) == (
        9,
        3347,
        4440155,
        506832,
        6408,
    )
    assert (s["handbacks"], s["episode_ends"], s["episode_starts"], s["singletons"]) == (
        6294,
        114,
        0,
        17,
    )
    expected = {
        "masked": [
            (58290, 58290),
            (303222, 466320),
            (320983, 930778),
            (324180, 1783603),
            (360720, 3036518),
            (492491, 3871655),
            (625122, 4295910),
        ],
        "stop": [
            (58290, 58290),
            (303108, 466320),
            (320595, 930778),
            (320595, 1783521),
            (320595, 3034843),
            (320595, 3848688),
            (320595, 4215712),
        ],
    }
    for mode, values in expected.items():
        rows = [
            r
            for r in study["paired"]
            if r["group"] == "all"
            and r["width"] == 10
            and r["strategy"] == mode
            and not r["objective"]
        ]
        assert [r["horizon"] for r in rows] == list(HORIZONS)
        assert {(r["runs"], r["actions_per_side"]) for r in rows} == {(5829, 58290)}
        assert [(r["first"], r["last"]) for r in rows] == values
    for r in study["paired"]:
        if r["group"] == "all" and r["objective"]:
            assert r["mass_ratio"] == pytest.approx(1)
        if r["strategy"] == "strict":
            assert r["first"] == r["last"]
    rows = [
        r
        for r in study["paired"]
        if r["horizon"] == 100 and r["strategy"] == "masked" and not r["objective"]
    ]
    w = {r["width"]: r for r in rows if r["group"] == "all"}
    assert [(i, r["runs"], round(r["ratio"], 2)) for i, r in w.items()] == [
        (1, 6391, 15.4),
        (5, 6226, 10.65),
        (10, 5829, 7.86),
        (20, 4664, 5.53),
        (32, 3306, 4.41),
    ]
    bounded = next(r for r in rows if r["group"] == "policy_bounded" and r["width"] == 10)
    assert (bounded["runs"], round(bounded["ratio"], 2)) == (5715, 7.73)
    assert (w[10]["last_higher"], w[10]["tied"], w[10]["first_higher"]) == (5766, 63, 0)


def test_contexts(study):
    for r in study["cross"]:
        assert r["earlier"] + r["same"] == r["occurrences"]
        if r["strategy"] != "masked" or r["horizon"] == 1:
            assert r["earlier"] == r["multi_windows"] == 0
    raw, equal = [r for r in study["cross"] if r["horizon"] == 100 and r["strategy"] == "masked"]
    assert (raw["occurrences"], raw["earlier"], raw["multi_windows"], raw["max_runs"]) == (
        26470975,
        496223,
        20457,
        3,
    )
    assert (
        raw["affected_actions"],
        raw["affected_onsets"],
        raw["onset_occurrences"],
        raw["onset_earlier"],
    ) == (22702, 674, 26905, 20497)
    assert raw["onset_share"] == pytest.approx(0.7618, abs=0.00005)
    assert equal["weighted_onset_share"] == pytest.approx(0.0984185142)
    assert all(
        np.isclose(r["action_mass_mean"], 1 / 506832, atol=1e-18)
        for r in study["curves"]
        if r["actions"] and r["objective"] and r["strategy"] != "strict"
    )
