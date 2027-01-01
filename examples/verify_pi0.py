"""CPU verification against the installed LeRobot 0.7.1 trainer. No pretrained model."""

import argparse
import hashlib
import json
import random
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace as NS

import lerobot
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.pi0 import modeling_pi0 as pi
from lerobot.rewards.sarm.rabc import RABCWeights
from lerobot.scripts.lerobot_train import update_policy
from lerobot.utils.sample_weighting import SampleWeightingConfig, make_sample_weighter

from chunkbias.audit import audit
from chunkbias.lerobot import PI0Recorder, SourceMap

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "objectives"


class CPU:
    """Single local backward with no AMP, accumulation or gradient clipping."""

    sync_gradients = True
    scaler = None
    optimizer_step_was_skipped = False

    def accumulate(self, *args):
        return nullcontext()

    def autocast(self):
        return nullcontext()

    def backward(self, loss):
        loss.backward()

    def unwrap_model(self, model, **kwargs):
        return model


class Fixed(torch.nn.Module):
    """Leave the real PI0 forward and reducer intact, replace the network with error cells."""

    forward = pi.PI0Policy.forward

    def __init__(self, errors):
        super().__init__()
        self.errors = torch.nn.Parameter(errors.clone())
        self.config = NS(output_features={pi.ACTION: NS(shape=(errors.size(-1),))})
        self.model = NS(
            sample_time=lambda n, device: torch.rand(n, device=device),
            sample_noise=lambda shape, device: torch.randn(shape, device=device),
            forward=lambda *args: self.errors,
        )

    def _preprocess_images(self, batch):
        return [], []

    def prepare_state(self, batch):
        return None

    def prepare_action(self, batch):
        return batch[pi.ACTION]


def step(errors, pad, rows, registry, arm, supplied=None):
    """Run paired optimizer steps from identical states and test every cell derivative."""
    batch = {
        pi.ACTION: torch.zeros_like(errors),
        "action_is_pad": pad,
        pi.OBS_LANGUAGE_TOKENS: None,
        pi.OBS_LANGUAGE_ATTENTION_MASK: None,
    }
    state = torch.get_rng_state()
    recorder = PI0Recorder(**registry, dimensions=errors.size(-1))
    times = []
    for recording in [False, True]:
        torch.set_rng_state(state)
        model = Fixed(errors)
        if arm == "pooled":
            weighter = None
        elif arm == "uniform":
            weighter = make_sample_weighter(
                SampleWeightingConfig(type="uniform"), model, torch.device("cpu")
            )
        elif arm == "missing_index":
            weighter = RABCWeights.__new__(RABCWeights)
            weighter.device = torch.device("cpu")
        else:
            w = torch.tensor(supplied, dtype=torch.float64)
            weighter = NS(compute_batch_weights=lambda batch, w=w: (w, {}))
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        gradients = []
        model.errors.register_hook(lambda grad, out=gradients: out.append(grad.detach().clone()))
        metrics = NS(update_metrics=lambda output: None)
        tick = perf_counter()
        with (
            recorder.observe(model, rows, weighter)
            if recording
            else nullcontext(weighter) as observed
        ):
            update_policy(metrics, model, batch, opt, 0, CPU(), sample_weighter=observed)
        times.append(perf_counter() - tick)
        if not recording:
            expected = model.errors.detach().clone()
            rng = torch.get_rng_state()
            loss = metrics.loss
        else:
            assert torch.equal(rng, torch.get_rng_state())
            assert torch.equal(expected, model.errors) and loss == metrics.loss
    group = recorder.trace["groups"][0]
    for s, row, values in zip(group, rows, errors.mean(2).tolist(), strict=True):
        assert all(s[k] == v for k, v in row.items())
        s["errors"] = values
    objective = "pooled" if arm == "pooled" else "provided"
    coeff = []
    report = audit(recorder.trace, emit=lambda slot: coeff.append(slot["coefficients"][objective]))
    pred = torch.tensor(coeff, dtype=errors.dtype).reshape(*pad.shape, 1) / errors.size(2)
    cell = (pred - gradients[0]).abs().max().item()
    scalar = abs(report["objectives"][objective]["loss"] - loss)
    assert max(cell, scalar) < 1e-6
    return dict(loss=loss, cell_error=cell, scalar_error=scalar, seconds=times)


def check(errors, pad, rows, registry):
    valid = (~pad).sum(1).double()
    arms = dict(
        pooled=None,
        uniform=None,
        double=[2] * len(valid),
        zero=[0] * len(valid),
        recover=(len(valid) * valid / valid.sum().clamp_min(1)).tolist(),
    )
    results = {a: step(errors, pad, rows, registry, a, w) for a, w in arms.items()}
    assert abs(results["recover"]["loss"] - results["pooled"]["loss"]) < 1e-6
    return results


def controls():
    errors = torch.arange(1, 5, dtype=torch.float64)[None, :, None].expand(2, 4, 2)
    rows = [dict(source=str(i), start=0, ids=list(range(4))) for i in range(2)]
    registry = dict(lengths={"0": 4, "1": 4})
    cases = {}
    for k, mask in {
        "fixture": ["1100", "1111"],
        "equal": ["1100", "1100"],
        "empty": ["0000", "1111"],
        "all_empty": ["0000", "0000"],
        "holes": ["0101", "1011"],
    }.items():
        pad = torch.tensor([[x == "0" for x in s] for s in mask])
        cases[k] = check(errors, pad, rows, registry)
        if k == "fixture":
            cases[k]["missing_index"] = step(errors, pad, rows, registry, "missing_index")
    for k in ("masked", "cropped", "weights", "scale", "equal"):
        data = json.loads((FIXTURES / f"{k}.json").read_text())
        group = data["groups"][0]
        e = torch.tensor([s.pop("errors") for s in group], dtype=torch.float64).unsqueeze(-1)
        pad = ~torch.tensor([s.pop("mask") for s in group])
        w = [s.pop("weight") for s in group]
        cases["review_" + k] = {
            a: step(e, pad, group, dict(lengths=data["lengths"]), a, w)
            for a in ("pooled", "supplied")
        }
    return cases


def cohort():
    """Simulated SO-101 masks. Each episode has its own original registry key."""
    meta = json.loads((FIXTURES / "lengths.json").read_text())["so101"]
    lengths = {str(i): n for i, n in enumerate(meta["lengths"])}
    registry = dict(
        lengths=lengths,
        origins={
            k: dict(
                dataset=meta["url"].split("/datasets/")[1].split("/resolve/")[0],
                task="",
                revision=meta["revision"],
                episode=int(k),
            )
            for k in lengths
        },
    )
    order = [(k, t) for k, n in lengths.items() for t in range(n)]
    random.Random(42).shuffle(order)
    stats = []
    for i in range(0, len(order) - 31, 32):
        rows, pad, values = [], [], []
        for k, t in order[i : i + 32]:
            n = lengths[k]
            rows.append(dict(source=k, start=t, ids=[min(t + j, n - 1) for j in range(50)]))
            pad.append([t + j >= n for j in range(50)])
            values.append([n - 10 <= t + j < n for j in range(50)])
        e = torch.tensor(values, dtype=torch.float64).unsqueeze(-1)
        stats.append([step(e, torch.tensor(pad), rows, registry, a) for a in ("pooled", "uniform")])
    return dict(
        batches=len(stats),
        loss=[sum(s[i]["loss"] for s in stats) / len(stats) for i in (0, 1)],
        cell_error=max(x["cell_error"] for s in stats for x in s),
        scalar_error=max(x["scalar_error"] for s in stats for x in s),
        seconds=[sum(x["seconds"][i] for s in stats for x in s) for i in (0, 1)],
    )


def panel():
    root = ROOT.parent / "samples/pick"
    mapping = SourceMap(root)
    ds = LeRobotDataset(
        "local/pick",
        root=root,
        video_backend="pyav",
        delta_timestamps={
            k: [i / 15 for i in range(50)] for k in ("action", "frame_index", "human_intervention")
        },
    )
    starts = [0, 318, 342, 358, 367, 368, 637, 652, 653, 1100, 1101, 1102, 1532, 1533, 1862]
    b = next(iter(torch.utils.data.DataLoader(ds, sampler=starts, batch_size=len(starts))))
    assert b["index"].flatten().tolist() == starts
    rows = mapping.rows(b)
    registry = dict(lengths=mapping.lengths, origins=mapping.origins)
    pad = b["action_is_pad"]
    assert torch.equal(pad, b["human_intervention_is_pad"])
    human = b["human_intervention"].reshape(pad.shape).bool()
    tail = torch.tensor([[t >= mapping.lengths[r["source"]] - 10 for t in r["ids"]] for r in rows])
    cases = {
        k: check(x.double().unsqueeze(-1).expand(-1, -1, 8), pad, rows, registry)
        for k, x in [("pick_tail", tail), ("pick_human", human)]
    }
    cases["pick_explicit_human_mask"] = check(
        torch.ones_like(b["action"]).double(), pad | ~human, rows, registry
    )
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pick", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    files = [
        "policies/pi0/modeling_pi0.py",
        "scripts/lerobot_train.py",
        "utils/sample_weighting.py",
        "datasets/lerobot_dataset.py",
        "policies/act/modeling_act.py",
    ]
    hashes = {
        f: hashlib.sha256((Path(lerobot.__file__).parent / f).read_bytes()).hexdigest()
        for f in files
    }
    cases = controls()
    if args.pick:
        cases.update(panel())
    print(
        json.dumps(
            dict(
                lerobot=version("lerobot"),
                torch=version("torch"),
                hashes=hashes,
                cases=cases,
                cohort=cohort(),
            ),
            indent=2,
        )
    )
