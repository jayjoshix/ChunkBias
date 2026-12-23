"""No optimizer. Probe a real ACT variational path and the weighted L1 example."""

import runpy
from pathlib import Path

import pytest

from chunkbias.exposure_io import load_traces
from chunkbias.rebalance import ExposurePlan

pytestmark = pytest.mark.export
torch = pytest.importorskip("torch")
example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "weighted_loss.py"))
weighted_l1 = example["weighted_l1"]


def test_enumeration():
    result = example["experiment"]()
    for estimates in result.values():
        assert estimates["global_loss"] == pytest.approx((1 + 3 + 9 + 5) / 4)
    # For a singleton the common sampler correction cancels in the ratio.
    means = [5 / 3, 6, 9, 5]
    assert result["uniform", 1]["batch"] == pytest.approx(sum(means) / 4)
    assert result["equal episodes", 2]["sequence"] == pytest.approx(sum(means[:3]) / 6 + 5 / 2)
    assert result["uniform", 2]["batch"] != pytest.approx(4.5)
    assert result["equal episodes", 2]["ignore_sampler"] == pytest.approx(14 / 3)


def test_nonfinite_padding():
    target = torch.tensor([[[1.0], [torch.nan]]])
    prediction = torch.zeros_like(target, requires_grad=True)
    loss = weighted_l1(prediction, target, torch.tensor([[1.0, 0.0]]), torch.ones(1))
    loss.backward()
    assert loss.item() == 1
    assert prediction.grad.tolist() == [[[-1.0], [0.0]]]
    with pytest.raises(ValueError, match="active target"):
        weighted_l1(prediction, target, torch.ones(1, 2), torch.ones(1))


def test_cpu_loss_and_padding():
    pytest.importorskip("lerobot")
    from types import SimpleNamespace

    from lerobot.policies.act.modeling_act import ACTPolicy

    target = torch.tensor(
        [
            [[0.0, 2.0], [0.0, 6.0], [0.0, 40.0]],
            [[0.0, 6.0], [0.0, 40.0], [0.0, 18.0]],
            [[0.0, 18.0], [77.0, 77.0], [77.0, 77.0]],
            [[0.0, 10.0], [77.0, 77.0], [77.0, 77.0]],
        ]
    )
    pad = torch.tensor([[False, False, False]] * 2 + [[False, True, True]] * 2)
    w = torch.tensor([[2, 1, 0], [1, 0, 1], [1, 0, 0], [2, 0, 0]]) / 8
    pred = torch.zeros_like(target, requires_grad=True)
    fixture = SimpleNamespace(
        config=SimpleNamespace(image_features={}, use_vae=False),
        model=lambda b: (pred, (None, None)),
    )
    for mask, expected in [(pad, 70 / 8), (w == 0, 30 / 6)]:
        loss, _ = ACTPolicy.forward(fixture, {"action": target, "action_is_pad": mask})
        assert loss.item() == expected
    p = torch.full((4,), 0.25)
    loss = weighted_l1(pred, target, w, p)
    assert loss.item() == 4.5
    loss.backward()
    assert (pred.grad[w == 0] == 0).all()
    assert torch.allclose(pred.grad[..., 1], -w / 2)
    assert weighted_l1(pred.repeat(1, 1, 3), target.repeat(1, 1, 3), w, p) == loss
    for bad in (p * 0, p * torch.nan, p * 5):
        with pytest.raises(ValueError):
            weighted_l1(pred, target, w, bad)


def test_act_encoder_uses_unmasked_actions():
    pytest.importorskip("lerobot")
    from lerobot.configs.types import FeatureType as F
    from lerobot.configs.types import PolicyFeature as Feature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACT
    from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE

    torch.manual_seed(43)
    cfg = ACTConfig(
        device="cpu",
        input_features={OBS_ENV_STATE: Feature(F.ENV, (1,)), OBS_STATE: Feature(F.STATE, (2,))},
        output_features={ACTION: Feature(F.ACTION, (2,))},
        chunk_size=3,
        n_action_steps=3,
        dim_model=16,
        dim_feedforward=32,
        n_heads=2,
        n_encoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=4,
        dropout=0.0,
    )
    model = ACT(cfg).train()

    @torch.no_grad()
    def probe(value, mask):
        batch = {
            OBS_ENV_STATE: torch.zeros(1, 1),
            OBS_STATE: torch.zeros(1, 2),
            ACTION: torch.tensor([[[1.0, 2.0], [value, 0.0], [0.0, 0.0]]]),
            "action_is_pad": torch.tensor([[False, mask, True]]),
        }
        torch.manual_seed(52)
        pred, (mu, logvar) = model(batch)
        return mu, pred[0, 0]

    for mask in (False, True):
        diff = [
            (a - b).abs().max().item()
            for a, b in zip(probe(0.0, mask), probe(20.0, mask), strict=True)
        ]
        print("Encoder masked", mask, "max mean and prediction changes", diff)
        assert all(v == 0 if mask else v > 1e-5 for v in diff)


@pytest.mark.real
def test_real_weight_join():
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = Path("samples/pick").resolve()
    traces = load_traces(root)[0]
    k = 100
    plan = ExposurePlan(traces, k)
    w = plan.weights()
    offsets = [i / 15 for i in range(k)]
    ds = LeRobotDataset(
        "local/weighted",
        root=root,
        video_backend="pyav",
        delta_timestamps={key: offsets for key in ("action", "frame_index", "human_intervention")},
    )
    base = 0
    for j, clip in enumerate(traces):
        ids = [i for i, c in enumerate(clip.labels) if c == 0]
        for start in sorted(set(ids[:1] + ids[-1:])):
            row = ds[base + start]
            weight = torch.from_numpy(w.window(j, start))
            active = (~row["action_is_pad"]) & row["human_intervention"].reshape(-1).bool()
            assert torch.equal(weight > 0, active)
            for frame, value in zip(
                row["frame_index"].flatten()[active].tolist(), weight[active], strict=True
            ):
                count = clip.labels[max(0, frame - k + 1) : frame + 1].count(0)
                assert float(value) == pytest.approx(1 / (plan.task_sizes.sum() * count))
        base += len(clip.labels)
    assert base == len(ds)
