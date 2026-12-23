"""Count eligible target occurrences in episode-local forward action chunks."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .models import Control, Episode

HORIZONS = (1, 8, 16, 32, 64, 100, 128)
STRATEGIES = ("all", "human", "strict", "masked", "stop")
H, P, U = range(3)
_CODES = {Control.HUMAN: H, Control.POLICY: P, Control.UNKNOWN: U}


@dataclass(frozen=True)
class Trace:
    """Contiguous source rows. A break at zero records a barrier before the clip."""

    number: int
    labels: bytes
    task: str = ""
    dataset: str = ""
    revision: str | None = None
    start: int = 0
    breaks: tuple[int, ...] = ()
    frame_seconds: float | None = None
    # Clip-local [start, stop), field name and unmodified publisher ID.
    segments: tuple[tuple[int, int, str, int | float | str], ...] = ()
    fragment: bool = False

    @classmethod
    def from_controls(cls, number: int, controls: Iterable[Control], **identity):
        return cls(number, bytes(map(_CODES.__getitem__, controls)), **identity)

    def __post_init__(self):
        if (
            any(type(x) is not int or x < 0 for x in (self.number, self.start))
            or not isinstance(self.labels, bytes)
            or not self.labels
            or max(self.labels) > U
            or any(type(i) is not int or not 0 <= i < len(self.labels) for i in self.breaks)
            or not isinstance(self.task, str)
            or not isinstance(self.dataset, str)
            or any(
                not 0 <= a < b <= len(self.labels)
                or not isinstance(field_name, str)
                or type(value) not in (str, int, float)
                or (isinstance(value, float) and not np.isfinite(value))
                for a, b, field_name, value in self.segments
            )
            or (self.revision is not None and not isinstance(self.revision, str))
            or (
                self.frame_seconds is not None
                and (
                    type(self.frame_seconds) not in (int, float)
                    or not np.isfinite(self.frame_seconds)
                    or self.frame_seconds <= 0
                )
            )
        ):
            raise ValueError("Invalid source identity, labels or break positions")


def _ratio(a, b):
    return a / b if b else None


def _effective(hist):
    total = sum(v * n for v, n in hist.items())
    squares = sum(v * v * n for v, n in hist.items())
    return _ratio(total * total, squares)


def _distribution(hist):
    """Linear interpolation of zero-based ranks without expanding the histogram."""
    pairs = sorted(hist.items())
    n = sum(hist.values())

    def at(rank):
        for value, count in pairs:
            if rank < count:
                return value
            rank -= count
        raise ValueError("Rank outside distribution")

    def percentile(p):
        if not n:
            return None
        i, rem = divmod((n - 1) * p, 100)
        return at(i) + (at(i + 1) - at(i)) * rem / 100 if rem else at(i)

    return dict(
        mean=_ratio(sum(x * f for x, f in pairs), n),
        min=percentile(0),
        p10=percentile(10),
        median=percentile(50),
        p90=percentile(90),
        p95=percentile(95),
        p99=percentile(99),
        max=percentile(100),
    )


def concentration(hist: dict[int, int]) -> dict:
    """Input maps a positive occurrence count to the number of actions with that count."""
    total = sum(c * f for c, f in hist.items())
    unique = sum(hist.values())

    def top(p):
        remaining = (unique * p + 99) // 100
        mass = 0
        for c, f in sorted(hist.items(), reverse=True):
            take = min(remaining, f)
            mass += c * take
            remaining -= take
            if not remaining:
                break
        return _ratio(mass, total)

    return dict(
        occurrences=total,
        unique_actions=unique,
        **{"reuse_" + k: v for k, v in _distribution(hist).items()},
        top_1=top(1),
        top_5=top(5),
        top_10=top(10),
        herfindahl=_ratio(sum(c * c * f for c, f in hist.items()), total * total),
        effective_actions=_effective(hist),
        reuse_histogram=dict(sorted(hist.items())),
    )


@dataclass
class _Totals:
    counts: Counter = field(default_factory=Counter)
    reuse: Counter = field(default_factory=Counter)
    episodes: Counter = field(default_factory=Counter)
    runs: Counter = field(default_factory=Counter)
    tasks: Counter = field(default_factory=Counter)

    def merge(self, other):
        for name in vars(self):
            getattr(self, name).update(getattr(other, name))

    def record(self, labels, runs, counts):
        """Collapse repeated provenance before updating any concentration measure."""
        freq = np.bincount(counts)
        for c in np.flatnonzero(freq[1:]) + 1:
            self.reuse[int(c)] += int(freq[c])
        total = int(counts.sum())
        if total:
            self.episodes[total] += 1
        for a, b in runs:
            mass = int(counts[a:b].sum())
            if mass:
                self.runs[mass] += 1
        for code, name in enumerate(("human", "policy", "unknown")):
            selected = counts[labels == code]
            self.counts["supervised_" + name] += int(selected.sum())
            self.counts["unique_" + name] += int(np.count_nonzero(selected))

    def report(self, raw, durations, k, strategy):
        c = self.counts
        result = {
            **raw,
            **{"duration_" + s: v for s, v in _distribution(durations).items()},
            "duration_histogram": dict(sorted(durations.items())),
            "horizon": k,
            "strategy": strategy,
        }
        # Zero-valued fields also exist when there are no input episodes.
        keys = """windows human_starts human_targets policy_targets unknown_targets
            fully_human mixed majority_human majority_policy tied unknown_windows
            full_starts full_mixed full_majority_policy full_policy_slots full_human_slots
            supervised_human supervised_policy supervised_unknown unique_human unique_policy
            unique_unknown strict_chunks""".split()
        result.update({name: c[name] for name in keys})
        w = c["windows"]
        valid = sum(c[s + "_targets"] for s in ("human", "policy", "unknown"))
        active = sum(c["supervised_" + s] for s in ("human", "policy", "unknown"))
        excluded = sum(n for length, n in durations.items() if length < k)
        retained = sum(self.runs.values())
        result.update(
            requested=w * k,
            valid=valid,
            padding=w * k - valid,
            supervised=active,
            masked_valid=valid - active,
            retained_runs=retained,
            excluded_runs=raw["runs"] - retained,
            retained_human_frames=c["unique_human"],
            excluded_human_frames=raw["unique_human_frames"] - c["unique_human"],
            human_retention=_ratio(c["unique_human"], raw["unique_human_frames"]),
            run_retention=_ratio(retained, raw["runs"]),
            short_runs=excluded,
            short_human_frames=sum(n * length for length, n in durations.items() if length < k),
            human_frame_share=_ratio(raw["human_frames"], raw["frames"]),
            human_start_share=_ratio(c["human_starts"], w),
            effective_episodes=_effective(self.episodes),
            effective_human_runs=_effective(self.runs),
            effective_tasks=_effective(self.tasks),
            **concentration(self.reuse),
        )
        for name in (
            "mixed",
            "majority_policy",
            "majority_human",
            "tied",
            "unknown_windows",
            "fully_human",
        ):
            result[name + "_share"] = _ratio(c[name], w)
        for name in ("human", "policy", "unknown"):
            result[name + "_exposure"] = _ratio(c[name + "_targets"], valid)
            result[name + "_supervision"] = _ratio(c["supervised_" + name], active)
        for label, x, y in [
            ("start_vs_raw", "human_start_share", "human_frame_share"),
            ("target_vs_raw", "human_exposure", "human_frame_share"),
            ("target_vs_start", "human_exposure", "human_start_share"),
            ("supervision_vs_raw", "human_supervision", "human_frame_share"),
        ]:
            a, b = result[x], result[y]
            result[label + "_difference"] = None if a is None or b is None else a - b
            result[label + "_ratio"] = None if a is None else _ratio(a, b)
        return result


def _windows(starts, human, h, p, valid, k):
    """Window composition before applying a supervision mask."""
    h, p, v = h[starts], p[starts], valid[starts]
    u = v - h - p
    full = v == k
    majority = p * 2 > v
    mixed = ((h > 0).astype(np.int8) + (p > 0) + (u > 0)) > 1
    count = np.count_nonzero
    return dict(
        windows=len(h),
        human_starts=count(human[starts]),
        human_targets=int(h.sum()),
        policy_targets=int(p.sum()),
        unknown_targets=int(u.sum()),
        fully_human=count(h == v),
        mixed=count(mixed),
        majority_human=count(h * 2 > v),
        majority_policy=count(majority),
        tied=count((h == p) & (h > 0)),
        unknown_windows=count(u),
        full_starts=count(full),
        full_mixed=count(full & mixed),
        full_majority_policy=count(full & majority),
        full_policy_slots=int(p[full].sum()),
        full_human_slots=int(h[full].sum()),
    )


def _coverage(starts, k):
    """Starts in [i-k+1,i] contribute one occurrence each at i."""
    counts = starts.cumsum(dtype=np.int64)
    if k < len(counts):
        counts[k:] -= counts[:-k].copy()
    return counts


def _measure(clip, totals, horizons, strategies, padding):
    labels = np.frombuffer(clip.labels, dtype=np.uint8)
    n = len(labels)
    human = labels == H
    index = np.arange(n)
    hp = np.r_[0, np.cumsum(human, dtype=np.int64)]
    pp = np.r_[0, np.cumsum(labels == P, dtype=np.int64)]
    # Consecutive human length ending at each position. Gaps break strict and stop.
    last = np.where(human, -1, index)
    for i in clip.breaks:
        last[i] = max(last[i], i - 1)
    streak = index - np.maximum.accumulate(last)
    for k in horizons:
        width = min(k, n)
        valid = np.minimum(n - index, width)
        end = index + valid
        h = hp[end] - hp[:-1]
        p = pp[end] - pp[:-1]
        eligible = valid == k if padding == "drop" else np.ones(n, dtype=bool)
        anchors = eligible & human
        strict = np.zeros(n, dtype=bool)
        if k <= n:
            strict[: n - k + 1] = streak[k - 1 :] >= k
        shared = _coverage(anchors, k)
        composition = {}
        strict_chunks = np.count_nonzero(strict)
        for name in strategies:
            out = totals[k, name]
            starts = {"all": eligible, "strict": strict}.get(name, anchors)
            selection = "human" if name in ("masked", "stop") else name
            if selection not in composition:
                composition[selection] = _windows(starts, human, h, p, valid, k)
            out.counts.update(composition[selection])
            out.counts["strict_chunks"] += strict_chunks
            if name == "masked":
                counts = shared * human
            elif name == "stop":
                # Drop mode can remove a suffix of otherwise eligible starts.
                counts = np.minimum(streak, width)
                if padding == "drop":
                    dropped = np.maximum(0, index - (n - width))
                    counts = np.maximum(0, counts - dropped) if k <= n else np.zeros_like(index)
            elif name == "human":
                counts = shared
            else:
                counts = _coverage(starts, k)
            yield (k, name), counts


def _source_rows(clips):
    """Map each clip onto the union of observed rows of this source episode."""
    labels = np.frombuffer(clips[0].labels, dtype=np.uint8)
    gaps = set(clips[0].breaks)
    mapping = None
    if len(clips) > 1:
        boundaries = {t.start + i for t in clips for i in t.breaks}
        if any(
            t.start < b < t.start + len(t.labels) and b - t.start not in t.breaks
            for b in boundaries
            for t in clips
        ):
            raise ValueError("Contradictory clock breaks for repeated source action")
        positions = np.concatenate([np.arange(t.start, t.start + len(t.labels)) for t in clips])
        original = np.frombuffer(b"".join(t.labels for t in clips), dtype=np.uint8)
        ids, first, inverse = np.unique(positions, return_index=True, return_inverse=True)
        labels = original[first]
        if not np.array_equal(original, labels[inverse]):
            raise ValueError("Contradictory authority for repeated source action")
        mapping = np.split(inverse, np.cumsum([len(t.labels) for t in clips[:-1]]))
        gaps = set(np.flatnonzero(np.diff(ids) != 1) + 1)
        for t, m in zip(clips, mapping, strict=True):
            gaps.update(m[i] for i in t.breaks)
    human = labels == H
    start = np.flatnonzero(human & ~np.r_[False, human[:-1]]).tolist()
    end = (np.flatnonzero(human & ~np.r_[human[1:], False]) + 1).tolist()
    for i in gaps:
        if i and human[i - 1] and human[i]:
            start.append(int(i))
            end.append(int(i))
    return labels, list(zip(sorted(start), sorted(end), strict=True)), mapping


def _combined_counts(clips, mapping, totals, horizons, strategies, padding):
    """Sample clips separately and combine repeated actions at source coordinates."""
    if mapping is None:
        yield from _measure(clips[0], totals, horizons, strategies, padding)
        return
    size = 1 + max(int(m[-1]) for m in mapping)
    combined = {}
    for clip, indices in zip(clips, mapping, strict=True):
        for key, counts in _measure(clip, totals, horizons, strategies, padding):
            if key not in combined:
                combined[key] = np.zeros(size, dtype=np.int64)
            combined[key][indices] += counts
    yield from combined.items()


def analyze_episodes(
    episodes: Iterable[Episode | Trace], horizons=HORIZONS, *, strategies=("human",), padding="clip"
) -> list[dict]:
    """Return pooled rows then rows per (dataset, revision, task folder).

    Only the compact control stream and episode identity are kept between reads.
    Repeated source keys represent overlapping clips, never joined for sampling.
    """
    horizons = tuple(horizons)
    if not horizons or any(type(k) is not int or k <= 0 for k in horizons):
        raise ValueError("Provide positive integer horizons")
    horizons = tuple(dict.fromkeys(horizons))
    strategies = tuple(dict.fromkeys(strategies))
    if not strategies or not set(strategies) <= set(STRATEGIES) or padding not in ("clip", "drop"):
        raise ValueError("Invalid strategies or padding")
    groups = defaultdict(lambda: defaultdict(list))
    for ep in episodes:
        if isinstance(ep, Episode):
            ep = Trace.from_controls(ep.number, ep.controls, breaks=tuple(ep.breaks))
        groups[ep.dataset, ep.revision, ep.task][ep.number].append(ep)
    keys = [(k, name) for k in horizons for name in strategies]
    pooled = {key: _Totals() for key in keys}
    overall = Counter(
        dict(
            episodes=0,
            source_episodes=0,
            frames=0,
            human_frames=0,
            policy_frames=0,
            unknown_frames=0,
            unique_frames=0,
            unique_human_frames=0,
            runs=0,
            clock_breaks=0,
        )
    )
    lengths = Counter()
    rows = []

    def report(scope, identity, raw, durations, totals):
        return [
            dict(
                scope=scope,
                dataset=identity[0],
                revision=identity[1],
                task=identity[2],
                padding_policy=padding,
                **value.report(raw, durations, *key),
            )
            for key, value in totals.items()
        ]

    for identity, recordings in groups.items():
        raw = Counter()
        durations = Counter()
        totals = {key: _Totals() for key in keys}
        for clips in recordings.values():
            labels, runs, mapping = _source_rows(clips)
            raw.update(
                source_episodes=1,
                unique_frames=len(labels),
                unique_human_frames=np.count_nonzero(labels == H),
                runs=len(runs),
            )
            durations.update(b - a for a, b in runs)
            for t in clips:
                raw.update(
                    episodes=1,
                    frames=len(t.labels),
                    human_frames=t.labels.count(H),
                    policy_frames=t.labels.count(P),
                    unknown_frames=t.labels.count(U),
                    clock_breaks=len(t.breaks),
                )
            for key, counts in _combined_counts(
                clips, mapping, totals, horizons, strategies, padding
            ):
                totals[key].record(labels, runs, counts)
        for key, value in totals.items():
            mass = sum(v * f for v, f in value.episodes.items())
            if mass:
                value.tasks[mass] += 1
            pooled[key].merge(value)
        overall.update(raw)
        lengths.update(durations)
        rows.extend(report("task", identity, raw, durations, totals))
    return report("pooled", (None, None, None), overall, lengths, pooled) + rows
