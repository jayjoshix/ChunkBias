"""Episode checks are performed in physical source order."""

import math
from collections.abc import Callable

import pyarrow as pa

from .detection import CONTROL, FLAGS, SEGMENT, SOURCES, Adapter
from .models import Control, Episode, Issue
from .segmentation import runs
from .source import Source


def parse_ranges(raw: object, n: int) -> list[tuple[int, int]]:
    if not isinstance(raw, list):
        raise ValueError("expected a list of inclusive frame ranges")
    intervals = []
    last = 0
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("expected start_frame and end_frame")
        a, b = item.get("start_frame"), item.get("end_frame")
        if type(a) is not int or type(b) is not int or not last <= a <= b < n:
            raise ValueError(f"Invalid, overlapping or unordered range {a}..{b}")
        intervals.append((a, b + 1))
        last = b + 1
    return intervals


def timing(raw: list, fps: float, report: Callable) -> tuple[list[float], set[int], str]:
    bad = [
        i
        for i, x in enumerate(raw)
        if x is not None and (type(x) not in (float, int) or not math.isfinite(x))
    ]
    if bad:
        report(
            "timestamp.invalid",
            "ERROR",
            bad,
            "Non-finite or nonnumeric timestamps",
            {},
            "Repair the timebase",
        )
    invalid = set(bad)
    known = [(i, x) for i, x in enumerate(raw) if x is not None and i not in invalid]
    reversed_at = [j for (_, x), (j, y) in zip(known, known[1:], strict=False) if y <= x]
    if reversed_at:
        report(
            "timestamp.order",
            "ERROR",
            reversed_at,
            "Timestamps must strictly increase",
            {},
            "Check row order and duplicate samples",
        )
    gaps = {
        j for (i, x), (j, y) in zip(known, known[1:], strict=False) if y - x > (j - i + 0.5) / fps
    }
    if gaps:
        report(
            "timestamp.gap",
            "WARNING",
            sorted(gaps),
            "Gap exceeds half a nominal period beyond expected elapsed time",
            {"fps": fps},
            "Check for dropped frames. Windows stop here",
        )
    if len(known) != len(raw):
        missing = [i for i, x in enumerate(raw) if x is None]
        report(
            "timestamp.fallback",
            "WARNING",
            missing,
            "Using frame_index / fps for this episode",
            {"fps": fps},
            "Verify recording cadence before using durations",
        )
        if known:
            # Do not bridge unobserved time in an otherwise timestamped stream.
            gaps.update(j for i in missing for j in (i, i + 1) if 0 < j < len(raw))
        return [i / fps for i in range(len(raw))], gaps, "fps"
    return raw, gaps, "timestamp"


def analyze(src: Source, adapter: Adapter, number: int, rows: pa.Table) -> Episode:
    meta = src.meta.get(number, {})
    n = len(rows)
    issues = []

    def report(code: str, severity: str, frames: list, why: str, evidence: dict, action: str):
        if len(frames) > 8:
            evidence = {**evidence, "affected_count": len(frames)}
        issues.append(
            Issue(code, severity, number, frames[:8], why, evidence or {"length": n}, action)
        )

    def column(k: str) -> list:
        return rows[k].to_pylist() if k in rows.column_names else [None] * n

    ids = column("frame_index")
    wrong = [i for i, value in enumerate(ids) if i != value]
    if wrong:
        report(
            "frame.sequence",
            "ERROR",
            wrong,
            "Missing, duplicated, null or unordered frame indices",
            {"observed": [ids[i] for i in wrong[:8]]},
            "Restore zero-based contiguous source order",
        )
    if number < 0 or number in src.duplicates or (src.meta and not meta):
        report(
            "episode.metadata",
            "ERROR",
            [],
            "Negative, missing or duplicated episode key",
            {"metadata_rows": len(src.meta)},
            "Check episode boundaries and metadata",
        )
    if not meta and not src.meta:
        report(
            "episode.unverified",
            "WARNING",
            [],
            "No episode metadata available",
            {},
            "Supply meta/episodes for boundary checks",
        )
    if meta and meta.get("length") != n:
        report(
            "episode.length",
            "ERROR",
            [],
            "Episode length differs from metadata",
            {"actual": n, "declared": meta.get("length")},
            "Fetch complete episode shards",
        )
    if "index" in rows.column_names:
        indexes = column("index")
        first = indexes[0]
        if (
            type(first) is not int
            or first < 0
            or any(val != first + i for i, val in enumerate(indexes))
        ):
            report(
                "index.sequence",
                "ERROR",
                [],
                "Invalid global index sequence",
                {"first": first},
                "Restore original order",
            )
        elif ("dataset_from_index" in meta or "dataset_to_index" in meta) and any(
            type(meta.get(key)) is not int or meta[key] != expected
            for key, expected in (("dataset_from_index", first), ("dataset_to_index", first + n))
        ):
            report(
                "episode.offsets",
                "ERROR",
                [],
                "Global index range differs from metadata",
                {
                    "actual": [first, first + n],
                    "declared": [meta.get("dataset_from_index"), meta.get("dataset_to_index")],
                },
                "Check shard offsets",
            )
    if src.tasks:
        bad = [
            i
            for i, k in enumerate(column("task_index"))
            if type(k) is not int
            or k not in src.tasks
            or (
                "tasks" in meta
                and (not isinstance(meta["tasks"], list) or src.tasks[k] not in meta["tasks"])
            )
        ]
        if bad:
            report(
                "task.reference",
                "ERROR",
                bad,
                "Task missing or inconsistent with episode",
                {},
                "Check meta/tasks and task_index",
            )
    times, breaks, clock = timing(column("timestamp"), src.fps, report)
    intervals = None
    mask = [None] * n
    if "intervention_ranges" in meta or adapter.name == "ranges":
        try:
            intervals = parse_ranges(meta.get("intervention_ranges"), n)
            mask = [False] * n
            for a, b in intervals:
                mask[a:b] = [True] * (b - a)
        except ValueError as exc:
            report(
                "ranges.invalid",
                "ERROR",
                [],
                str(exc),
                {"length": n},
                "Provide sorted inclusive start_frame, end_frame pairs",
            )
    labels = rows.select(adapter.labels).to_pylist() if adapter.labels else [{} for _ in range(n)]
    controls = [adapter.authority(row, m) for row, m in zip(labels, mask, strict=True)]
    if adapter.name == "explicit":
        for key in FLAGS:
            if key == adapter.flag or key not in adapter.labels:
                continue
            other = Adapter("explicit", key, [key])
            disagree = [
                i
                for i, c in enumerate(controls)
                if c != Control.UNKNOWN
                and other.authority(labels[i], None) not in (Control.UNKNOWN, c)
            ]
            if disagree:
                report(
                    "control.alternate_flag",
                    "WARNING",
                    disagree,
                    "Another candidate flag differs under a binary interpretation",
                    {"selected": adapter.flag, "other": key},
                    "Confirm these fields have different meanings",
                )
    if adapter.name == "ranges" and "intervention" in adapter.labels:
        bad = [
            i
            for i, row in enumerate(labels)
            if row["intervention"] not in (0, 1) or bool(row["intervention"]) != mask[i]
        ]
        if bad:
            report(
                "ranges.conflict",
                "ERROR",
                bad,
                "Ranges contradict or overwrite uncertain flags",
                {},
                "Check frame labels",
            )
    unknown = [i for i, c in enumerate(controls) if c == Control.UNKNOWN]
    if unknown:
        report(
            "control.unknown",
            "WARNING",
            unknown,
            "Unmapped or null authority. These rows are excluded",
            {"count": len(unknown), "first": str(labels[unknown[0]])},
            "Check the selected label's encoding",
        )
    if CONTROL in adapter.labels and adapter.name != "control_source":
        conflicts = [
            i
            for i, c in enumerate(controls)
            if c != Control.UNKNOWN and SOURCES.get(labels[i][CONTROL], c) != c
        ]
        if conflicts:
            report(
                "control.conflict",
                "ERROR",
                conflicts,
                "Flag and control_source disagree",
                {"first": labels[conflicts[0]]},
                "Reconcile labels before export",
            )
        unrecognized = [i for i, row in enumerate(labels) if row[CONTROL] not in SOURCES]
        if unrecognized:
            report(
                "control.secondary_unknown",
                "WARNING",
                unrecognized,
                "Secondary control_source cannot confirm authority",
                {},
                "Verify selected flag",
            )
    raw_runs = list(runs(controls, set()))
    if SEGMENT in adapter.labels:
        expected = [-1] * n
        for j, (a, b) in enumerate(raw_runs):
            expected[a:b] = [j] * (b - a)
        mismatch = [i for i, row in enumerate(labels) if row[SEGMENT] != expected[i]]
        if mismatch:
            i = mismatch[0]
            report(
                "segment.source_id",
                "WARNING",
                mismatch,
                "Source IDs differ from zero-based contiguous runs (-1 outside)",
                {"first": labels[i][SEGMENT], "run": expected[i]},
                "Keep source IDs separate from normalized runs",
            )
    if intervals is not None:
        diff = [
            i
            for i, c in enumerate(controls)
            if c == Control.UNKNOWN or mask[i] != (c == Control.HUMAN)
        ]
        if diff:
            report(
                "ranges.conflict",
                "ERROR",
                diff,
                "Metadata does not match confirmed human frames",
                {},
                "Verify inclusive range endpoints",
            )
        elif intervals != raw_runs:
            report(
                "ranges.adjacent",
                "INFO",
                [],
                "Adjacent ranges form a single uninterrupted takeover",
                {"ranges": len(intervals)},
                "Use source IDs for subsegments",
            )
    for key, value in [
        ("intervention_frames", controls.count(Control.HUMAN)),
        ("has_intervention", bool(raw_runs)),
        ("intervention_segments", len(intervals if intervals is not None else raw_runs)),
    ]:
        if key in meta and meta[key] != value:
            report(
                "episode.summary",
                "ERROR",
                [],
                "Summary differs from evidence",
                {"key": key, "declared": meta[key], "actual": value},
                "Recheck episode summaries",
            )
    if Control.HUMAN in controls and Control.POLICY not in controls:
        report(
            "context.no_policy",
            "INFO",
            [],
            "No confirmed policy frames",
            {"human": controls.count(Control.HUMAN)},
            "Check collection mode if context is required",
        )
    actual = list(runs(controls, breaks))
    for a, b in actual:
        if a == 0 or a in breaks or controls[a - 1] != Control.POLICY:
            report(
                "context.no_pre",
                "INFO",
                [a],
                "Takeover lacks an adjacent policy frame",
                {},
                "Do not infer pre-context",
            )
        if b == n or b in breaks or controls[b] != Control.POLICY:
            report(
                "context.no_handback",
                "INFO",
                [b - 1],
                "No observed return to policy at this edge",
                {"episode_end": b == n},
                "Do not infer recovery",
            )
    return Episode(number, rows, meta, labels, controls, times, breaks, issues, clock, actual)
