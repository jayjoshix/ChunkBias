"""Align human source actions, retaining clip-local sampling and original coordinates."""

from collections import defaultdict

import numpy as np

from .exposure import H, P, _ratio
from .rebalance import FILTERS, ExposurePlan, _key


class EventExposure:
    """Index an ExposurePlan once per horizon. Vectors follow the plan's action order."""

    def __init__(self, plan: ExposurePlan):
        self.plan = p = plan
        r = len(p.runs)
        self.run_id = np.repeat(np.arange(r), p.lengths)
        n = len(self.run_id)
        self.offset = np.arange(n) - p.offsets[self.run_id]
        self.reverse = p.lengths[self.run_id] - 1 - self.offset
        self.start = np.array([a for _, _, a in p.runs], dtype=np.int64)
        self.left = np.full(r, "unobserved", dtype="<U10")
        self.right = self.left.copy()
        self.isolated = np.zeros(r, bool)
        self.first_origin = np.full(n, r, dtype=np.int64)
        self.last_origin = np.full(n, -1, dtype=np.int64)
        self.nearest_earlier = np.full(n, -1, dtype=np.int64)
        self.origins = np.zeros(n, dtype=np.int64)
        self.multi_handback = np.zeros(n, bool)
        self.multi_windows = self.max_runs = self.multi_handback_windows = 0
        self.annotations = defaultdict(list)
        groups = defaultdict(list)
        for clip in p.clips:
            groups[_key(clip)].append(clip)
        by_episode = defaultdict(list)
        for i, (task, episode, _) in enumerate(p.runs):
            by_episode[(*p.tasks[task], episode)].append(i)
        self.episodes = len(groups)
        for key, ids in by_episode.items():
            self._index_episode(groups[key], np.asarray(ids))
        self.earlier = p.counts["masked"] - p.counts["stop"]
        if (self.earlier < 0).any() or not np.array_equal(self.origins > 0, p.counts["masked"] > 0):
            raise ValueError("Inconsistent source counts")

    def _index_episode(self, clips, runs):
        """Each target sees an interval of origin run IDs within each contributing clip."""
        p = self.plan
        k = p.horizon
        self.isolated[runs] = len(runs) == 1
        starts = self.start[runs]
        ends = starts + p.lengths[runs]
        # With dropped suffixes, overlapping clips can contribute disjoint origin intervals.
        intervals = defaultdict(list) if len(clips) > 1 and p.padding == "drop" else None
        for clip in clips:
            labels = np.frombuffer(clip.labels, np.uint8)
            n, base = len(labels), clip.start
            breaks = set(clip.breaks)
            for v in range(starts.searchsorted(base), starts.searchsorted(base + n)):
                i, a = runs[v], int(starts[v]) - base
                if a + base == 0:
                    self.left[i] = "episode"
                elif a in breaks:
                    self.left[i] = "break"
                elif a:
                    self.left[i] = "policy" if labels[a - 1] == P else "unknown"
            for v in range(ends.searchsorted(base + 1), ends.searchsorted(base + n + 1)):
                i, b = runs[v], int(ends[v]) - base
                if b < n:
                    self.right[i] = (
                        "break" if b in breaks else "policy" if labels[b] == P else "unknown"
                    )
                elif not clip.fragment and not base and len(clips) == 1:
                    self.right[i] = "episode"
            t = np.flatnonzero(labels == H)
            if not len(t):
                continue
            rid = runs[starts.searchsorted(t + base, side="right") - 1]
            idx = p.offsets[rid] + t + base - self.start[rid]
            for a, b, field, value in clip.segments:
                lo, hi = t.searchsorted([a, b])
                if hi > lo:
                    self.annotations[field].append((int(idx[lo]), int(idx[hi - 1]) + 1, value))

            # Eligible human starts form a prefix of the observed human coordinates.
            m = len(t) if p.padding == "clip" else int(t.searchsorted(n - k, side="right"))
            if not m:
                continue
            s = t[:m]
            width = min(k, n)
            end = s + width
            last = t.searchsorted(end) - 1
            span = rid[last] - rid[:m] + 1
            self.multi_windows += int(np.count_nonzero(span > 1))
            self.max_runs = max(self.max_runs, int(span.max()))
            # Count observed human -> policy transitions anywhere inside each masked
            # window, including after this target. Unknown / clock breaks do not qualify.
            changes = np.r_[False, (labels[1:] == P) & (labels[:-1] == H)]
            changes[list(breaks)] = False
            back = np.flatnonzero(changes)
            multi = back.searchsorted(end) - back.searchsorted(s, side="right") >= 2
            self.multi_handback_windows += int(multi.sum())
            prefix = np.r_[0, multi.cumsum()]
            lo = s.searchsorted(t - width + 1)
            hi = np.minimum(np.arange(len(t)) + 1, m)
            valid = lo < hi
            dest = idx[valid]
            first, final = rid[lo[valid]], rid[hi[valid] - 1]
            self.first_origin[dest] = np.minimum(self.first_origin[dest], first)
            self.last_origin[dest] = np.maximum(self.last_origin[dest], final)
            nearest = np.where(first < rid[valid], np.minimum(final, rid[valid] - 1), -1)
            self.nearest_earlier[dest] = np.maximum(self.nearest_earlier[dest], nearest)
            self.multi_handback[dest] |= prefix[hi[valid]] > prefix[lo[valid]]
            if intervals is not None:
                for i, a, b in zip(dest, first, final, strict=True):
                    intervals[i].append((a, b))
            else:
                self.origins[dest] = self.last_origin[dest] - self.first_origin[dest] + 1
        if intervals is not None:
            for i, pieces in intervals.items():
                high = -1
                for a, b in sorted(pieces):
                    self.origins[i] += max(0, b - max(a - 1, high))
                    high = max(high, b)

    def actions(self, strategy="masked", objective=None):
        """Stream one source record at a time, including unexposed human actions."""
        p = self.plan
        w, _ = occurrence_weights(p, strategy, objective)
        counts = p.counts[strategy]
        fields = {}
        for name, spans in self.annotations.items():
            labels = fields[name] = np.full(len(counts), None, dtype=object)
            for a, b, value in spans:
                if any(x is not None and x != value for x in labels[a:b]):
                    raise ValueError("Inconsistent segment IDs for a repeated action")
                labels[a:b] = value
        for i, run in enumerate(self.run_id):
            task, episode, start = p.runs[run]
            dataset, revision, folder = p.tasks[task]
            j, n = int(self.offset[i]), int(p.lengths[run])
            c = int(counts[i])
            x = int(self.earlier[i]) if strategy == "masked" else 0

            def gap(r, start=start):
                return int(start - self.start[r] - p.lengths[r])

            yield dict(
                dataset=dataset,
                revision=revision,
                task=folder,
                episode=episode,
                frame=start + j,
                segments={key: values[i] for key, values in fields.items()},
                run_start=start,
                length=n,
                offset=j,
                reverse=n - 1 - j,
                position=_ratio(j, n - 1),
                preceding=str(self.left[run]),
                following=str(self.right[run]),
                occurrences=c,
                same=c - x,
                earlier=x,
                earlier_fraction=_ratio(x, c),
                origins=int(self.origins[i]) if strategy == "masked" else int(c > 0),
                nearest_gap=gap(self.nearest_earlier[i]) if x else None,
                farthest_gap=gap(self.first_origin[i]) if x else None,
                multiple_handbacks=strategy == "masked" and bool(self.multi_handback[i]),
                weight=float(w[i]),
                mass=float(w[i] * c),
                earlier_mass=float(w[i] * x),
            )

    def groups(self):
        """Run strata. Nearby is defined by masked reachability regardless of filter."""
        p = self.plan
        L = p.lengths
        near = self.earlier[p.offsets] > 0
        yield from {
            "all": L > 0,
            "episode_start": self.left == "episode",
            "episode_end": self.right == "episode",
            "policy_bounded": (self.left == "policy") & (self.right == "policy"),
            "nearby": near,
            "no_nearby": ~near,
            "isolated": self.isolated,
            "short": L < p.horizon,
            "long": L >= p.horizon,
            "1–19": L < 20,
            "20–39": (L >= 20) & (L < 40),
            "40–63": (L >= 40) & (L < 64),
            "64–99": (L >= 64) & (L < 100),
            "100–199": (L >= 100) & (L < 200),
            "200+": L >= 200,
        }.items()

    def curve_groups(self, max_offset, bins):
        """Yield action indices grouped by event distance or relative position."""
        if type(max_offset) is not int or max_offset < 0 or type(bins) is not int or bins < 1:
            raise ValueError("Choose nonnegative maximum offset and positive bin count")
        p = self.plan
        for name, group in (
            ("takeover", p.lengths > 0),
            ("end", p.lengths > 0),
            ("handback", self.right == "policy"),
            ("episode_end", self.right == "episode"),
        ):
            for cohort, limit in (("available", 0), ("fixed", max_offset)):
                members = np.flatnonzero(group & (p.lengths > limit))
                # Only visit surviving runs as distance increases.
                for j in range(max_offset + 1):
                    members = members[p.lengths[members] > j]
                    idx = p.offsets[members] + (
                        j if name == "takeover" else p.lengths[members] - 1 - j
                    )
                    yield name, cohort, j, idx
        lengths = p.lengths[self.run_id]
        # Integer arithmetic sends exact internal edges to the right bin.
        labels = np.minimum(bins - 1, self.offset * bins // np.maximum(1, lengths - 1))
        for cohort, group in (
            ("available", lengths > 1),
            ("fixed", lengths >= max(2, bins)),
            ("short", (lengths > 1) & (lengths < p.horizon)),
            ("long", (lengths > 1) & (lengths >= p.horizon)),
        ):
            ids = np.flatnonzero(group)
            order = ids[np.argsort(labels[ids], kind="stable")]
            edges = np.bincount(labels[ids], minlength=bins).cumsum()
            for j, idx in enumerate(np.split(order, edges[:-1])):
                yield "position", cohort, j, idx


def occurrence_weights(plan, strategy, objective):
    if strategy not in FILTERS:
        raise ValueError("Choose a human target filter")
    if objective is None:
        c = plan.counts[strategy]
        return (c > 0) / max(int(c.sum()), 1), None
    w = plan.weights(objective, strategy)
    return w.occurrence, w.unreachable_mass


def paired_indices(length, width):
    """Validate an individual comparison. Population reports filter first."""
    if type(length) is not int or type(width) is not int or width < 1 or length < 2 * width:
        raise ValueError("Require positive width and disjoint groups")
    return range(width), range(length - width, length)
