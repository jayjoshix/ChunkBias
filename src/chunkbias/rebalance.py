"""Human source actions, observed runs and global per-occurrence mass."""

import gzip
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .exposure import H, Trace, U, _combined_counts, _source_rows, _Totals

OBJECTIVES = (
    "uniform-source-actions",
    "preserve-task-distribution",
    "uniform-interventions",
    "uniform-tasks",
)
FILTERS = ("masked", "strict", "stop")


def _key(t):
    return t.dataset, t.revision, t.task, t.number


def _divide(num, den):
    return np.divide(num, den, out=np.zeros_like(den, dtype=float), where=den > 0)


class ExposurePlan:
    """One horizon. Each vector is in run order, then original frame order within run."""

    def __init__(self, traces, horizon=100, *, padding="clip"):
        if type(horizon) is not int or horizon <= 0 or padding not in ("clip", "drop"):
            raise ValueError("Expected a positive integer horizon and clip or drop padding")
        self.horizon, self.padding = horizon, padding
        self.clips = tuple(traces)
        groups = defaultdict(list)
        for clip in self.clips:
            if not isinstance(clip, Trace) or not clip.dataset.strip():
                raise ValueError("Supply Trace objects with explicit dataset provenance")
            groups[_key(clip)].append(clip)
        self.tasks = list(dict.fromkeys(key[:3] for key in groups))
        self._ids = {t: i for i, t in enumerate(self.tasks)}
        self.frames = np.zeros(len(self.tasks), dtype=np.int64)
        self.unknown = 0
        self.runs = []
        self._lookup = {}
        lengths, seconds, tasks = [], [], []
        totals = {(horizon, name): _Totals() for name in FILTERS}
        parts = {name: [] for name in FILTERS}
        offset = 0
        for key, clips in groups.items():
            task = self._ids[key[:3]]
            labels, runs, mapping = _source_rows(clips)
            self.frames[task] += len(labels)
            self.unknown += int(np.count_nonzero(labels == U))
            origins = None
            if mapping is not None:
                origins = np.empty(len(labels), dtype=np.int64)
                for clip, index in zip(clips, mapping, strict=True):
                    origins[index] = clip.start + np.arange(len(index))
            periods = {c.frame_seconds for c in clips}
            period = periods.pop() if len(periods) == 1 else None
            spans = self._lookup[key] = []
            for a, b in runs:
                start = int(origins[a]) if origins is not None else a + clips[0].start
                self.runs.append((task, key[-1], start))
                lengths.append(b - a)
                tasks.append(task)
                seconds.append((b - a) * period if period else np.nan)
                spans.append((start, start + b - a, offset))
                offset += b - a
            human = labels == H
            for (_, name), counts in _combined_counts(
                clips, mapping, totals, (horizon,), FILTERS, padding
            ):
                parts[name].append(counts[human])
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.seconds = np.asarray(seconds, dtype=float)
        self.task_ids = np.asarray(tasks, dtype=np.int64)
        self.offsets = np.cumsum(self.lengths) - self.lengths
        self.counts = {
            name: np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int64)
            for name, arrays in parts.items()
        }
        self.windows = {name: totals[horizon, name].counts for name in FILTERS}
        self.task_sizes = self.by_task(self.lengths)

    def by_run(self, values):
        return np.add.reduceat(values, self.offsets)

    def by_task(self, run_totals):
        result = np.zeros(len(self.tasks), dtype=run_totals.dtype)
        np.add.at(result, self.task_ids, run_totals)
        return result

    def weights(self, objective=OBJECTIVES[0], strategy="masked"):
        """Allocate group mass among exposed actions, then divide by reuse."""
        if strategy not in FILTERS or objective not in OBJECTIVES:
            raise ValueError("Unknown human filter or objective")
        counts = self.counts[strategy]
        exposed = self.by_run((counts > 0).astype(np.int64))
        available = self.by_task(exposed)
        if objective == "uniform-source-actions":
            n = int(exposed.sum())
            # Equal mass per supported action. Removed actions cannot receive weight.
            mass = np.full(len(exposed), 1 / n if n else 0.0)
            missing = 1 - n / len(counts) if len(counts) else None
        else:
            if objective == "uniform-interventions":
                groups, support = np.ones(len(exposed)), exposed
            else:
                groups = (
                    self.task_sizes
                    if objective == "preserve-task-distribution"
                    else (self.task_sizes > 0).astype(float)
                )
                support = available
            reachable = groups * (support > 0)
            missing = 1 - reachable.sum() / groups.sum() if groups.sum() else None
            mass = _divide(
                _divide(reachable, support), np.full(len(support), float(reachable.sum()))
            )
            if objective != "uniform-interventions":
                mass = mass[self.task_ids]
        weights = _divide(np.repeat(mass, self.lengths), counts)
        return Weights(
            self, strategy, objective, weights, float(missing) if missing is not None else None
        )


@dataclass
class Weights:
    plan: ExposurePlan
    strategy: str
    objective: str
    occurrence: np.ndarray
    unreachable_mass: float | None

    @property
    def counts(self):
        return self.plan.counts[self.strategy]

    @property
    def mass(self):
        """Measured aggregate normalized mass of each original human action."""
        return self.counts * self.occurrence

    def window(self, clip_index: int, start: int):
        """Local start in one of plan.clips. Return K weights, rejecting ineligible starts."""
        plan = self.plan
        if not 0 <= clip_index < len(plan.clips):
            raise ValueError("Invalid clip")
        clip = plan.clips[clip_index]
        k = plan.horizon
        end = min(start + k, len(clip.labels))
        if (
            not 0 <= start < len(clip.labels)
            or clip.labels[start] != H
            or (plan.padding == "drop" and end - start < k)
        ):
            raise ValueError("Ineligible window")
        i = clip.start + start
        out = np.zeros(k)
        for a, b, offset in plan._lookup[_key(clip)]:
            if b <= i:
                continue
            if a >= clip.start + end:
                break
            if self.strategy == "strict" and (i + k > b or end - start < k):
                raise ValueError("Ineligible strict window")
            left, right = max(i, a), min(clip.start + end, b)
            out[left - i : right - i] = self.occurrence[offset + left - a : offset + right - a]
            if self.strategy != "masked":
                break
        return out

    def write(self, path, *, provenance="Caller-supplied trace coordinates"):
        """Exclusive create. A .gz suffix requests reproducible gzip compression."""
        p = self.plan
        runs = []
        for key, offset, n in zip(p.runs, p.offsets, p.lengths, strict=True):
            c = self.counts[offset : offset + n]
            w = self.occurrence[offset : offset + n]
            active = np.flatnonzero(c)
            q = float(w[active[0]] * c[active[0]]) if active.size else 0.0
            runs.append([*key, q, c.tolist()])
        data = dict(
            schema="chunkbias.weights.v1",
            objective=self.objective,
            strategy=self.strategy,
            horizon=p.horizon,
            padding=p.padding,
            provenance=provenance,
            sampler="one window per eligible clip-local human start, offsets 0..K-1",
            rule="q / count for active occurrences only, zero elsewhere",
            unreachable_mass=self.unreachable_mass,
            missing_actions=int((self.counts == 0).sum()),
            missing_runs=int((p.by_run(self.counts) == 0).sum()),
            missing_tasks=np.flatnonzero(
                (p.task_sizes > 0) & (p.by_task(p.by_run(self.counts)) == 0)
            ).tolist(),
            unknown_frames=p.unknown,
            windows=p.windows[self.strategy]["windows"],
            task_fields=["dataset", "revision", "task"],
            tasks=p.tasks,
            clip_fields=["task_id", "episode", "start", "length", "breaks"],
            clips=[
                [p._ids[_key(c)[:3]], c.number, c.start, len(c.labels), c.breaks] for c in p.clips
            ],
            run_fields=["task_id", "episode", "start", "q_per_exposed_action", "counts"],
            runs=runs,
        )
        payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        path = Path(path)
        with path.open("xb") as f:
            if path.suffix == ".gz":
                with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as stream:
                    stream.write(payload)
            else:
                f.write(payload)
