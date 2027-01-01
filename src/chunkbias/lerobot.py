"""Optional LeRobot 0.7.1 PI0 observer. Nothing here samples a batch or scores it twice."""

from contextlib import contextmanager
from copy import deepcopy
from importlib.metadata import version
from types import SimpleNamespace

from .audit import validate_header, validated_groups
from .exposure_io import load_traces


class SourceMap:
    """Resolve a dense forward loader grid against raw episodes or v0.2 sidecars."""

    def __init__(self, root, *, original=None):
        clips, _, _ = load_traces(root)
        parents = load_traces(original)[0] if original is not None else clips
        self.lengths = {}
        self.origins = {}
        self.clips = {}
        keys = {}

        def identity(t):
            return t.dataset, t.revision, t.task, t.number

        for t in parents:
            if (
                t.fragment
                or t.start
                or not t.revision
                or t.revision.strip() in ("", "main", "master")
            ):
                raise ValueError("Need complete original episodes with a pinned revision")
            key = identity(t)
            if key in keys:
                raise ValueError("Ambiguous source episode")
            src = keys[key] = str(len(keys))
            self.origins[src] = dict(
                dataset=t.dataset, revision=t.revision, task=t.task, episode=t.number
            )
            self.lengths[src] = len(t.labels)

        offset = 0
        for i, t in enumerate(clips):
            src = keys.get(identity(t))
            if src is None or t.start + len(t.labels) > self.lengths[src]:
                raise ValueError("Clip outside original source")
            ep = i if t.fragment else t.number
            if ep in self.clips:
                raise ValueError("Ambiguous loader episode")
            self.clips[ep] = src, t.start, len(t.labels), offset
            offset += len(t.labels)

    def rows(self, batch):
        """Run on loader output before transforms. Carry these IDs through preprocessing."""
        import torch

        pad = _padding(batch)
        b, h = pad.shape
        frames = batch["frame_index"]
        episodes, indices = batch["episode_index"], batch["index"]
        if any(t.dtype not in (torch.int64, torch.int32) for t in (indices, episodes, frames)):
            raise ValueError("Expected integer loader indices")
        if (
            frames.shape not in ((b, h), (b, h, 1))
            or any(x.shape not in ((b,), (b, 1)) for x in (episodes, indices))
            or batch["frame_index_is_pad"].dtype != torch.bool
            or not torch.equal(batch["frame_index_is_pad"], pad)
        ):
            raise ValueError("Missing or mismatched frame and action grids")
        result = []
        for ep, idx, ids, mask in zip(
            episodes.flatten().tolist(),
            indices.flatten().tolist(),
            frames.reshape(b, h).tolist(),
            pad.tolist(),
            strict=True,
        ):
            if ep not in self.clips:
                raise ValueError("Unknown loader episode")
            src, base, n, offset = self.clips[ep]
            start = idx - offset
            if (
                not 0 <= start < n
                or ids != [min(start + j, n - 1) for j in range(h)]
                or mask != [start + j >= n for j in range(h)]
            ):
                raise ValueError("Inconsistent forward grid, index or padding")
            result.append(dict(source=src, start=base + start, ids=[base + t for t in ids]))
        return result


def _padding(batch):
    import torch

    pad = batch.get("action_is_pad")
    if "pad.time.action" in batch or not isinstance(pad, torch.Tensor) or pad.dtype != torch.bool:
        raise ValueError("Require only the 0.7.1 Boolean action_is_pad mask")
    if pad.ndim != 2 or batch["action"].ndim != 3 or pad.shape != batch["action"].shape[:2]:
        raise ValueError("Require matching [B,H] and [B,H,D] action grids")
    return pad


def capture_group(batch, rows, weights=None):
    """Snapshot final active bits and already-computed weights, without holding tensors."""
    import torch

    pad = _padding(batch)
    b, h = pad.shape
    if len(rows) != b or any(
        len(row["ids"]) != h or row.keys() - {"source", "start", "ids", "offsets"} for row in rows
    ):
        raise ValueError("Expected matching source rows for each draw and slot")
    group = [
        dict(deepcopy(row), mask=mask) for row, mask in zip(rows, (~pad).tolist(), strict=True)
    ]
    if weights is not None:
        if not isinstance(weights, torch.Tensor) or weights.shape != (b,) or weights.requires_grad:
            raise ValueError("Require detached [B] sample weights")
        for draw, w in zip(group, weights.tolist(), strict=True):
            draw["weight"] = w
    return group


class PI0Recorder:
    """One update_policy call per context, one local group per successful update."""

    def __init__(self, lengths, *, dimensions, origins=None, emit=None):
        if version("lerobot") != "0.7.1":
            raise ValueError("Only LeRobot 0.7.1 PI0 is supported")
        self.trace = dict(
            schema="chunkbias.trace/1", lengths=dict(lengths), dimensions=dimensions, groups=[]
        )
        if origins is not None:
            self.trace["origins"] = deepcopy(origins)
        self.emit = emit
        self._weighted = None
        validate_header(dict(self.trace, group_count=1))

    @contextmanager
    def observe(self, policy, rows, weighter=None):
        """Pass the yielded weighter to update_policy. No distributed wrappers or accumulation."""
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy

        if getattr(policy.forward, "__func__", None) is not PI0Policy.forward:
            raise ValueError("Expected PI0Policy.forward")
        if policy.config.output_features["action"].shape[0] != self.trace["dimensions"]:
            raise ValueError("Changed output dimension")
        group = None
        weights = None
        weighted_batch = None

        def compute(batch):
            nonlocal weights, weighted_batch
            if weighted_batch is not None:
                raise ValueError("Repeated sample weighting")
            result = weighter.compute_batch_weights(batch)
            weights, weighted_batch = result[0], batch
            if weights is None:
                raise ValueError("Missing supplied weights")
            return result

        def before(module, args, kwargs):
            nonlocal group
            if group is not None or len(args) != 1 or kwargs.keys() - {"reduction"}:
                raise ValueError("Expected one PI0 policy invocation")
            supplied = weighter is not None
            if (supplied and args[0] is not weighted_batch) or kwargs.get("reduction", "mean") != (
                "none" if supplied else "mean"
            ):
                raise ValueError("Unexpected weighting or policy branch")
            if self._weighted is not None and supplied != self._weighted:
                raise ValueError("Use separate traces for different training branches")
            group = capture_group(args[0], rows, weights)
            # Reject malformed metadata before an optimizer step.
            next(validated_groups(dict(self.trace, groups=[group]), 1))

        handle = policy.register_forward_pre_hook(before, with_kwargs=True)
        try:
            yield SimpleNamespace(compute_batch_weights=compute) if weighter is not None else None
            if group is None:
                raise ValueError("No policy call observed")
            self._weighted = weighter is not None
            self.trace["observed"] = "provided" if self._weighted else "pooled"
            if self.emit is None:
                self.trace["groups"].append(group)
            else:
                self.emit(group)
        finally:
            handle.remove()
