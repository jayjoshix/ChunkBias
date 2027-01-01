"""Optional genuine LeRobot loss, observer and export joins."""

import json
from pathlib import Path

import pytest

from chunkbias.lerobot import PI0Recorder, SourceMap, capture_group
from chunkbias.pipeline import run

pytestmark = pytest.mark.export
torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")


def test_pi0(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from verify_pi0 import controls

    with torch.random.fork_rng(devices=[]):
        r = controls()
    assert r["fixture"]["pooled"]["loss"] == pytest.approx(13 / 6)
    assert r["fixture"]["uniform"]["loss"] == r["fixture"]["missing_index"]["loss"] == 2
    assert r["review_masked"]["supplied"]["loss"] == pytest.approx(2 / 3)
    assert r["all_empty"]["pooled"]["loss"] == 0
    assert r["empty"]["uniform"]["loss"] == 1.25


def test_capture(make, tmp_path, monkeypatch):
    raw = make([False, True, True, False, True, False])
    (raw / "source.json").write_text(json.dumps(dict(dataset="local", revision="fixed")))
    target = tmp_path / "out"
    run(raw, output=target, pre=0.1, post=0.1)
    with pytest.raises(ValueError):
        SourceMap(target)
    m = SourceMap(target, original=raw)
    assert len(m.clips) == 2
    src, base, n, index = m.clips[1]
    batch = dict(
        index=torch.tensor([index + n - 1]),
        episode_index=torch.tensor([1]),
        frame_index=torch.tensor([[n - 1, n - 1]]),
        action=torch.zeros(1, 2, 1),
        action_is_pad=torch.tensor([[False, True]]),
        frame_index_is_pad=torch.tensor([[False, True]]),
    )
    rows = m.rows(batch)
    assert rows == [dict(source=src, start=base + n - 1, ids=[base + n - 1] * 2)]
    assert m.origins[src]["revision"] == "fixed"
    assert capture_group(batch, rows, torch.tensor([0.0]))[0]["weight"] == 0
    with pytest.raises(ValueError):
        capture_group(batch, rows, torch.ones(1, requires_grad=True))
    with pytest.raises(ValueError):
        m.rows(dict(batch, index=torch.tensor([0])))
    with pytest.raises(ValueError):
        capture_group({**batch, "pad.time.action": batch["action_is_pad"]}, rows)
    monkeypatch.setattr("chunkbias.lerobot.version", lambda name: "0.8.0")
    with pytest.raises(ValueError, match="0.7.1"):
        PI0Recorder(m.lengths, dimensions=1)


@pytest.mark.real
def test_live(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from verify_act import run

    result = run()
    assert result["identical_rng"] and result["identical_parameters"]
    assert result["max_residual"] < 1e-6
    assert result["report"]["objectives"]["pooled"]["focus_share"] == pytest.approx(0.449061311669)


def test_cohort(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from verify_pi0 import cohort

    with torch.random.fork_rng(devices=[]):
        r = cohort()
    assert r["batches"] == 247
    assert r["loss"] == pytest.approx([0.07536897253372907, 0.1678590932160146], abs=1e-9)
    assert max(r["cell_error"], r["scalar_error"]) < 1e-6


def test_stream_and_failed_call(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from verify_pi0 import Fixed, pi

    groups = []
    observer = PI0Recorder({"a": 2}, dimensions=1, emit=groups.append)
    model = Fixed(torch.ones((1, 2, 1)))
    batch = dict(action=torch.ones((1, 2, 1)), action_is_pad=torch.tensor([[False, True]]))
    batch[pi.OBS_LANGUAGE_TOKENS] = batch[pi.OBS_LANGUAGE_ATTENTION_MASK] = None
    rows = [dict(source="a", start=0, ids=[0, 1])]
    with pytest.raises(RuntimeError, match="aborted"), observer.observe(model, rows):
        model(batch)
        raise RuntimeError("aborted")
    assert not groups and not model._forward_pre_hooks
    with observer.observe(model, rows):
        model(batch)
    rows[0]["ids"][0] = 1
    assert observer.trace["observed"] == "pooled"
    assert groups[0][0]["ids"] == [0, 1] and observer.trace["groups"] == []
