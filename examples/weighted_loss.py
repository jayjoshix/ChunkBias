"""Fixed CPU predictions. Compare exhaustive mass with stochastic loss reductions."""

from itertools import product

import torch

from chunkbias.exposure import Trace
from chunkbias.rebalance import ExposurePlan


def weighted_l1(prediction, target, weight, probability, *, normalize="global"):
    """Mean over draws of each window's weighted sum divided by its draw probability.

    weight[b,t] is normalized q_i/c_i from Weights.window, zero on inactive slots.
    probability[b] is the known unconditional probability of drawing that window.
    """
    if (
        target.ndim != 3
        or prediction.shape != target.shape
        or weight.shape != target.shape[:2]
        or probability.shape != (len(target),)
        or not all(target.shape)
    ):
        raise ValueError("Expected [B,K,D] actions, [B,K] mass and [B] draw probabilities")
    if not (
        torch.isfinite(weight).all()
        and (weight >= 0).all()
        and ((probability > 0) & (probability <= 1)).all()
    ):
        raise ValueError("Invalid mass or draw probability")
    # A zero multiplier cannot remove NaN padding after reduction.
    delta = (prediction - target).masked_fill((weight == 0).unsqueeze(-1), 0)
    if not torch.isfinite(delta).all():
        raise ValueError("Non-finite error on an active target")
    error = delta.abs().mean(-1)
    scaled = weight / probability[:, None]
    sums = (error * scaled).sum(1)
    if normalize == "global":
        return sums.mean()
    if normalize == "batch" and scaled.sum() > 0:
        return sums.sum() / scaled.sum()
    if normalize == "sequence" and (scaled.sum(1) > 0).all():
        return (sums / scaled.sum(1)).mean()
    raise ValueError("Invalid normalization or zero denominator")


def experiment():
    # HH-P-H and H. Four human starts, with errors 1, 3, 9, 5. Policy error 20.
    clips = [Trace(0, bytes([0, 0, 1, 0]), dataset="demo"), Trace(1, bytes([0]), dataset="demo")]
    weights = ExposurePlan(clips, 3).weights()
    slots = [(0, 0), (0, 1), (0, 3), (1, 0)]
    w = torch.stack([torch.from_numpy(weights.window(*s)) for s in slots])
    errors = torch.tensor([[1, 3, 20], [3, 20, 9], [9, 0, 0], [5, 0, 0]], dtype=torch.float64)
    # Different components with the indicated mean. Padded entries are finite.
    target = torch.stack((torch.zeros_like(errors), 2 * errors), dim=-1)
    prediction = torch.zeros_like(target)
    valid = torch.tensor([[True] * 3, [True] * 3, [True, False, False], [True, False, False]])
    print("Ordinary", errors[valid].mean().item(), "masked", errors[w > 0].mean().item())
    result = {}
    for sampler, p in (("uniform", [0.25] * 4), ("equal episodes", [1 / 6] * 3 + [0.5])):
        prob = torch.tensor(p, dtype=torch.float64)
        for b in (1, 2):
            estimates = dict(global_loss=0.0, batch=0.0, sequence=0.0, ignore_sampler=0.0)
            for draw in product(range(4), repeat=b):
                ids = list(draw)
                args = (prediction[ids], target[ids], w[ids])
                chance = prob[ids].prod().item()
                for field, mode in (
                    ("global_loss", "global"),
                    ("batch", "batch"),
                    ("sequence", "sequence"),
                ):
                    estimates[field] += (
                        chance * weighted_l1(*args, prob[ids], normalize=mode).item()
                    )
                estimates["ignore_sampler"] += (
                    chance * weighted_l1(*args, torch.full_like(prob[ids], 0.25)).item()
                )
            result[sampler, b] = estimates
            print(sampler, b, estimates)
    return result


if __name__ == "__main__":
    experiment()
