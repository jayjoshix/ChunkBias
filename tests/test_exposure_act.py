"""CPU checks against the installed LeRobot reader, sampler and ACT reduction."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
from reference import H, P, reference

from chunkbias.exposure import Trace, analyze_episodes
from chunkbias.exposure_io import analyze
from chunkbias.pipeline import run

pytestmark = pytest.mark.export


def fixed_loss(target, prediction, pad):
    from lerobot.policies.act.modeling_act import ACTPolicy

    # Exercise the installed forward/reduction with controlled model outputs, no backbone.
    fixture = SimpleNamespace(
        config=SimpleNamespace(image_features={}, use_vae=False),
        model=lambda batch: (prediction, (None, None)),
    )
    loss, metrics = ACTPolicy.forward(fixture, {"action": target, "action_is_pad": pad})
    assert metrics["l1_loss"] == loss.item()
    return loss.item()


def test_act_reduction():
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from lerobot.policies.act.configuration_act import ACTConfig

    cfg = ACTConfig(device="cpu")
    assert cfg.action_delta_indices == list(range(100))
    target = torch.tensor(
        [[[1.0, 3.0], [6.0, 10.0], [99.0, 99.0]], [[3.0, 5.0], [99.0, 99.0], [99.0, 99.0]]]
    )
    pad = torch.tensor([[False, False, True], [False, True, True]])
    human = torch.tensor([[True, False, False], [True, False, False]])
    pred = torch.zeros_like(target)
    assert fixed_loss(target, pred, pad) == pytest.approx(28 / 6)
    assert fixed_loss(target, pred, pad | ~human) == pytest.approx(12 / 4)
    pred[0, 1] = target[0, 1]
    assert fixed_loss(target, pred, pad) == pytest.approx(12 / 6)
    assert fixed_loss(target, pred, pad | ~human) == pytest.approx(12 / 4)
    assert fixed_loss(target, pred, torch.ones_like(pad)) == 0


def _expected(root, flag, export):
    from itertools import groupby

    raw = pq.read_table(root / "data").to_pylist()
    clips = []
    for _, group in groupby(raw, key=lambda r: r["episode_index"]):
        rows = list(group)
        if export:
            labels = [H if row[flag] else P for row in rows]
            cuts = reference(labels, [row["timestamp"] for row in rows], 15, 2, 3)
            clips.extend(rows[a:b] for a, _, _, b in cuts)
        else:
            clips.append(rows)
    return clips


def _check_batches(source, root, action, state, flag):
    import torch
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.sampler import EpisodeAwareSampler
    from lerobot.policies.act.configuration_act import ACTConfig
    from torch.utils.data import DataLoader

    clips = _expected(source, flag, source != root)
    info = json.loads((root / "meta/info.json").read_text())
    assert info["fps"] == 15
    traces = []
    probes = []
    base = 0
    for ep, rows in enumerate(clips):
        traces.append(Trace.from_controls(ep, [H if row[flag] else P for row in rows]))
        # First and final human anchors of every run, including singletons.
        for i, row in enumerate(rows):
            if row[flag] and (
                i == 0 or not rows[i - 1][flag] or i + 1 == len(rows) or not rows[i + 1][flag]
            ):
                probes.append((base + i, ep, i))
        base += len(rows)
    ks = [1, 8, 100]
    report = analyze(root, ks)["rows"]
    expected = analyze_episodes(traces, ks)
    for k, output, independent in zip(ks, report[: len(ks)], expected[: len(ks)], strict=True):
        for key in ("human_targets", "policy_targets", "padding", "mixed", "majority_policy"):
            assert output[key] == independent[key]
        config = ACTConfig(device="cpu", chunk_size=k, n_action_steps=k)
        offsets = resolve_delta_timestamps(
            config, SimpleNamespace(**info), rename_map={action: "action"}
        )
        assert offsets == {action: [i / 15 for i in range(k)]}
        # Also ask the actual reader for identity and control on the same grid.
        ds = LeRobotDataset(
            "local/chunks",
            root=root.resolve(),
            video_backend="pyav",
            delta_timestamps={**offsets, flag: offsets[action], "frame_index": offsets[action]},
        )
        assert len(ds) == base
        sampler = EpisodeAwareSampler(
            ds.meta.episodes["dataset_from_index"],
            ds.meta.episodes["dataset_to_index"],
            shuffle=True,
            seed=9,
        )
        assert sorted(sampler) == list(range(base))
        order = [idx for idx, _, _ in probes]
        reader = DataLoader(ds, sampler=order, batch_size=4, num_workers=0)
        checked = human = policy = padding = 0
        for batch in reader:
            assert "correction" not in batch
            valid = ~batch[action + "_is_pad"]
            active = valid & batch[flag].reshape(len(valid), k).bool()
            assert torch.equal(valid, ~batch[flag + "_is_pad"])
            assert torch.equal(valid, ~batch["frame_index_is_pad"])
            for j, index in enumerate(batch["index"].reshape(-1).tolist()):
                absolute, ep, start = probes[checked]
                assert index == absolute and int(batch["episode_index"][j]) == ep
                assert float(batch["timestamp"][j]) == pytest.approx(start / 15, abs=1e-5)
                rows = clips[ep]
                np.testing.assert_allclose(
                    batch[state][j], rows[start][state], rtol=1e-6, atol=1e-7
                )
                steps = list(range(start, start + k))
                positions = [min(i, len(rows) - 1) for i in steps]
                assert batch["frame_index"][j].flatten().tolist() == positions
                assert valid[j].tolist() == [i < len(rows) for i in steps]
                assert batch[flag][j].flatten().tolist() == [rows[i][flag] for i in positions]
                np.testing.assert_allclose(
                    batch[action][j].reshape(k, -1),
                    [rows[i][action] for i in positions],
                    rtol=1e-6,
                    atol=1e-7,
                )
                # The first window on the suffix has these same target counts.
                suffix = traces[ep].labels[start:]
                probe = analyze_episodes([Trace(0, suffix)], [k], strategies=("all",))[0]
                tail = analyze_episodes(
                    [Trace(0, suffix[1:])] if len(suffix) > 1 else [], [k], strategies=("all",)
                )[0]
                for key, actual in [
                    ("human_targets", active[j].sum()),
                    ("policy_targets", (valid[j] & ~active[j]).sum()),
                    ("padding", (~valid[j]).sum()),
                ]:
                    assert probe[key] - tail[key] == int(actual)
                checked += 1
            human += int(active.sum())
            policy += int((valid & ~active).sum())
            padding += int((~valid).sum())
            if (valid & ~active).any():
                pred = (valid & ~active).float().unsqueeze(-1)
                zero = torch.zeros_like(pred)
                assert fixed_loss(zero, pred, ~valid) > 0
                assert fixed_loss(zero, pred, ~active) == 0
        assert checked == len(probes) and human + policy + padding == checked * k
        if k == 100:
            assert policy and padding
        print(root.name, k, checked, human, policy, padding)


@pytest.mark.real
@pytest.mark.parametrize("name", ["pick", "takeover"])
def test_real_chunks(name, tmp_path):
    source = Path("samples") / name
    keys = (
        ("action", "observation.state", "human_intervention")
        if name == "pick"
        else ("action.qpos", "observations.state.qpos", "intervention")
    )
    if name == "pick":
        _check_batches(source, source, *keys)
    dest = tmp_path / name
    run(source, output=dest, lerobot=True)
    _check_batches(source, dest, *keys)
