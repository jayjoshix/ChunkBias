"""Small live integration control. Real parameters, loader rows and ACT optimizer steps."""

import copy
import json
import random
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs.types import FeatureType as F
from lerobot.configs.types import PolicyFeature as Feature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.scripts.lerobot_train import update_policy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

from chunkbias.audit import audit
from chunkbias.lerobot import SourceMap, capture_group

if __package__:
    from .verify_pi0 import CPU
else:
    from verify_pi0 import CPU


def run():
    assert version("lerobot") == "0.7.1"
    base = Path(__file__).parent
    root = (base.parent / "samples/pick").resolve()
    info = json.loads((root / "source.json").read_text())
    assert info["revision"] == "13597dfe3c74002913e1ce2096569e309be25852"
    rows = pq.read_table(root / "data").to_pylist()

    mapping = SourceMap(root)
    focus = [
        [mapping.clips[r["episode_index"]][0], r["frame_index"]]
        for r in rows
        if r["human_intervention"]
    ]
    torch.manual_seed(61)
    torch.set_num_threads(1)
    h = 50
    ds = LeRobotDataset(
        "local/pick",
        root=root,
        video_backend="pyav",
        delta_timestamps={k: [i / 15 for i in range(h)] for k in ["action", "frame_index"]},
    )
    cfg = ACTConfig(
        device="cpu",
        input_features={OBS_ENV_STATE: Feature(F.ENV, (1,)), OBS_STATE: Feature(F.STATE, (8,))},
        output_features={ACTION: Feature(F.ACTION, (8,))},
        chunk_size=h,
        n_action_steps=h,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_heads=2,
        dim_model=16,
        dim_feedforward=32,
        latent_dim=4,
        dropout=0.0,
        use_vae=False,
    )
    main = ACTPolicy(cfg)
    twin = copy.deepcopy(main)

    def train(model, record):
        torch.manual_seed(123)
        random.seed(123)
        np.random.seed(123)
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(19))[:32].tolist()
        batches = torch.utils.data.DataLoader(ds, sampler=order, batch_size=8, num_workers=0)
        opt = torch.optim.SGD(model.parameters(), lr=0.001)
        init = next(model.parameters()).detach().clone()
        pred = []
        if record:
            hook = model.model.register_forward_hook(
                lambda mod, args, result: pred.append(result[0].detach())
            )
        trace = dict(
            lengths=mapping.lengths, origins=mapping.origins, focus=focus, groups=[], dimensions=8
        )
        losses, starts, residual = [], [], []
        for b in batches:
            indices = b["index"].flatten().tolist()
            starts.extend(indices)
            batch = {
                OBS_STATE: b[OBS_STATE],
                OBS_ENV_STATE: torch.zeros(8, 1),
                ACTION: b[ACTION],
                "action_is_pad": b["action_is_pad"],
            }
            if record:
                group = capture_group(batch, mapping.rows(b))
                for i, (s, idx) in enumerate(zip(group, indices, strict=True)):
                    row = rows[idx]
                    assert mapping.origins[s["source"]]["episode"] == row["episode_index"]
                    assert s["start"] == row["frame_index"]
                    targets = torch.tensor([rows[idx + t - s["start"]]["action"] for t in s["ids"]])
                    torch.testing.assert_close(targets, b[ACTION][i])
            metrics = SimpleNamespace(update_metrics=lambda out: None)
            update_policy(metrics, model, batch, opt, 0, CPU())
            losses.append(metrics.loss)
            if record:
                errors = (pred.pop() - b[ACTION]).abs().double().mean(2)
                for s, error in zip(group, errors.tolist(), strict=True):
                    s["errors"] = error
                trace["groups"].append(group)
                estimate = audit(dict(trace, groups=[group]))["objectives"]["pooled"]["loss"]
                residual.append(abs(estimate - metrics.loss))
        if record:
            hook.remove()
        assert starts == order and not torch.equal(init, next(model.parameters()))
        rng = torch.get_rng_state(), random.getstate(), np.random.get_state()
        return starts, losses, rng, trace, residual

    starts, losses, rng, trace, residual = train(main, True)
    other, control, state, _, _ = train(twin, False)
    assert starts == other and losses == control
    assert torch.equal(rng[0], state[0]) and rng[1] == state[1]
    np.testing.assert_equal(rng[2], state[2])
    assert all(torch.equal(a, b) for a, b in zip(main.parameters(), twin.parameters(), strict=True))
    assert max(residual) < 1e-6
    return dict(
        starts=starts,
        losses=losses,
        identical_parameters=True,
        identical_rng=True,
        max_residual=max(residual),
        report=audit(trace),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
