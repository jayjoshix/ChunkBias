"""Single-pass scanning and staged extraction."""

import json
import math
import tempfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

from .detection import BASE, Adapter, detect
from .models import Control, Episode, Issue
from .segmentation import windows
from .source import Source
from .validation import analyze
from .video import check_video


def scan(
    src: Source, ad: Adapter, report: dict, full: bool, check_videos: bool
) -> Iterator[Episode]:
    columns = (
        None if full else [k for k in dict.fromkeys([*BASE, *ad.labels]) if k in src.schema.names]
    )
    seen = set()
    camera_ends = {}
    previous = -1
    last_index = -1
    partial = src.origin.get("partial", False)

    def add(code: str, episode: int | None, why: str, evidence: dict):
        record(
            Issue(code, "ERROR", episode, [], why, evidence, "Check shard order and completeness")
        )

    def record(issue: Issue):
        report["severity"][issue.severity] += 1
        if len(report["issues"]) < 200:
            report["issues"].append(asdict(issue))
        else:
            # Keep actionable failures visible even on a large metadata-only sample.
            rank = {"ERROR": 2, "WARNING": 1, "INFO": 0}
            for pos, old in enumerate(report["issues"]):
                if rank[old["severity"]] < rank[issue.severity]:
                    report["issues"][pos] = asdict(issue)
                    break
            report["omitted_issues"] += 1

    for number, rows in src.episodes(columns):
        if number <= previous or (not partial and number != previous + 1):
            add(
                "episode.order",
                number,
                "Repeated, missing or unordered episode",
                {"previous": previous},
            )
        if "index" in rows.column_names:
            first = rows["index"][0].as_py()
            if type(first) is int and (
                first <= last_index or (not partial and first != last_index + 1)
            ):
                add(
                    "index.boundary",
                    number,
                    "Discontinuous global index",
                    {"previous": last_index, "first": first},
                )
            last = rows["index"][-1].as_py()
            if type(last) is int:
                last_index = last
        previous = number
        seen.add(number)
        ep = analyze(src, ad, number, rows)
        for issue in ep.issues:
            record(issue)
        for issue in check_video(src, ep, check_videos, camera_ends):
            record(issue)
        report["episodes"] += 1
        report["frames"] += len(rows)
        report["segments"] += len(ep.runs)
        report["authority"].update(ep.controls)
        yield ep
    if not seen:
        add("dataset.empty", None, "No frames in input", {})
    if not partial:
        if check_videos:
            for path, (end, count) in camera_ends.items():
                if count is not None and round(end * src.fps) != count:
                    add(
                        "video.coverage",
                        None,
                        "Video length differs from episode coverage",
                        {"frames": count, "end": end, "file": str(path.relative_to(src.root))},
                    )
        for key in ("frames", "episodes"):
            declared = src.info.get("total_" + key)
            if declared is not None and report[key] != declared:
                add(
                    "dataset." + key,
                    None,
                    "Total differs from info.json",
                    {"expected": declared, "actual": report[key]},
                )
        if src.meta and seen != src.meta.keys():
            add(
                "dataset.episodes_metadata",
                None,
                "Episode keys differ from metadata",
                {"difference": sorted(seen.symmetric_difference(src.meta))[:8]},
            )


def scan_report(src: Source, adapter: Adapter) -> dict:
    """Initialize the shared validation report for consumers of scan()."""
    return dict(
        source=src.origin,
        version=src.info["codebase_version"],
        fps=src.fps,
        adapter=asdict(adapter),
        columns={f.name: str(f.type) for f in src.schema},
        videos=src.videos,
        tasks={str(i): name for i, name in src.tasks.items()},
        episodes=0,
        frames=0,
        segments=0,
        authority=Counter(),
        severity=Counter(),
        issues=[],
        omitted_issues=0,
    )


def run(
    dataset: Path | str,
    *,
    flag: str | None = None,
    ranges: bool = False,
    check_videos: bool = False,
    output: Path | None = None,
    pre: float = 2,
    post: float = 3,
    lerobot: bool = False,
) -> dict:
    if not all(math.isfinite(x) and x >= 0 for x in (pre, post)):
        raise ValueError("Context seconds must be finite and nonnegative")
    src = Source(Path(dataset))
    adapter = detect(src, flag, ranges)
    report = scan_report(src, adapter)
    if output is None:
        for _ in scan(src, adapter, report, False, check_videos):
            pass
        return report
    output = Path(output).resolve()
    if output.is_relative_to(src.root) or output.exists():
        raise ValueError("Select a new output directory outside the source")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / "dataset"
        materialize(src, adapter, report, root, pre, post, lerobot, check_videos)
        if not report["severity"]["ERROR"]:
            root.rename(output)
    return report


def parent_clips(root):
    """Flatten an existing export's lineage without changing immediate verification keys."""
    if not any(
        (root / name).exists() for name in ("manifest.json", "frames.jsonl", "windows.jsonl")
    ):
        return None, None
    from .exposure_io import _clips

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    clips = list(_clips(root, manifest))
    source = manifest.get("lineage", manifest)["source"]
    return clips, dict(
        source=source, clips=[[c.number, c.start, len(c.labels), c.frame_seconds] for c in clips]
    )


@contextmanager
def _sidecars(root: Path):
    with (
        (root / "windows.jsonl").open("a", encoding="utf-8") as segments,
        (root / "frames.jsonl").open("a", encoding="utf-8") as frames,
    ):
        yield segments, frames


def materialize(
    src: Source,
    adapter: Adapter,
    report: dict,
    root: Path,
    pre: float,
    post: float,
    lerobot: bool,
    check_videos: bool,
):
    from .export import finalize, write_episode, writer

    count = 0
    length = 0
    parents, lineage = parent_clips(src.root)
    if parents is not None:
        report["lineage"] = lineage
    ds = None
    try:
        if lerobot:
            ds = writer(src, root)
        else:
            root.mkdir()
        # With redirected stderr on Windows a native codec can retain a stale
        # handle. Keep writable provenance files closed during video encoding.
        encoding = lerobot and bool(src.videos)
        with nullcontext() if encoding else _sidecars(root) as streams:
            for ep in scan(src, adapter, report, lerobot, lerobot or check_videos):
                if report["severity"]["ERROR"]:
                    continue
                if parents is not None:
                    from .exposure import Trace

                    if (
                        ep.number >= len(parents)
                        or Trace.from_controls(ep.number, ep.controls).labels
                        != parents[ep.number].labels
                    ):
                        raise ValueError("Parent provenance disagrees with observed authority")
                for win in windows(ep, pre, post):
                    if ds is not None:
                        write_episode(ds, src, ep, win)
                    with (
                        _sidecars(root) if encoding else nullcontext(streams) as (
                            segments,
                            frames,
                        )
                    ):
                        segment = dict(
                            output_episode=count,
                            output_from=length,
                            clock=ep.clock,
                            source_ranges=ep.meta.get("intervention_ranges"),
                            **asdict(win),
                        )
                        print(json.dumps(segment, allow_nan=False), file=segments)
                        selected = ep.rows.select([k for k in BASE if k in ep.rows.column_names])
                        for j, row in enumerate(
                            selected.slice(win.start, win.stop - win.start).to_pylist()
                        ):
                            idx = win.start + j
                            control = ep.controls[idx]
                            entry = dict(
                                output_episode=count,
                                output_frame=j,
                                output_index=length,
                                source=row,
                                authority=control,
                                correction=control == Control.HUMAN,
                                labels=ep.labels[idx],
                            )
                            print(json.dumps(entry, allow_nan=False), file=frames)
                            length += 1
                    count += 1
    finally:
        if ds is not None:
            finalize(ds)
    if report["severity"]["ERROR"]:
        return
    if parents is not None and len(parents) != report["episodes"]:
        raise ValueError("Incomplete parent provenance")
    if lerobot and not count:
        raise ValueError("No human frames to export. Inspect the control mapping")
    report.update(
        output_episodes=count,
        output_frames=length,
        pre=pre,
        post=post,
        format="lerobot-v3.0" if lerobot else "manifest",
    )
    if lerobot:
        result = Source(root)
        if result.info["total_frames"] != length or result.info["total_episodes"] != count:
            raise ValueError("Writer totals differ from provenance")
    (root / "manifest.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
