"""Project validated LeRobot episodes, ChunkBias sidecars or complete summaries."""

import csv
import json
import math
import sys
from itertools import groupby
from pathlib import Path

from .detection import SEGMENT, detect
from .exposure import HORIZONS, H, P, Trace, analyze_episodes
from .models import Control
from .pipeline import scan, scan_report
from .source import Source, metadata_rows
from .validation import parse_ranges


def _identity(origin):
    if (
        not isinstance(origin, dict)
        or not isinstance(origin.get("dataset"), str)
        or not origin["dataset"].strip()
    ):
        raise ValueError("Missing source identity in provenance")
    return dict(
        dataset=origin["dataset"], task=origin.get("folder", ""), revision=origin.get("revision")
    )


def _period(clock, times, fps):
    if clock != "timestamp" or len(times) < 2 or not fps:
        return None
    if any(type(t) not in (int, float) or not math.isfinite(t) for t in times):
        return None
    if all(
        math.isclose(b - a, 1 / fps, rel_tol=0.001, abs_tol=1e-6)
        for a, b in zip(times, times[1:], strict=False)
    ):
        return 1 / fps
    return None


def _segments(ranges, labels=(), start=0, stop=None):
    """Preserve both summary and row IDs. Neither determines authority."""
    for item in ranges or ():
        if not isinstance(item, dict):
            raise ValueError("Invalid segment provenance")
        if item.get("segment_index") is not None:
            a, b = item["start_frame"], item["end_frame"] + 1
            a, b = max(a, start), min(b, stop) if stop is not None else b
            if a < b:
                yield a - start, b - start, "segment_index", item["segment_index"]
    i = 0
    for value, group in groupby(row.get(SEGMENT) for row in labels):
        end = i + sum(1 for _ in group)
        if value is not None:
            yield i, end, SEGMENT, value
        i = end


def _source(src, adapter, report, require_separated):
    for ep in scan(src, adapter, report, False, False):
        if not report["severity"]["ERROR"]:
            if require_separated and any(i.code == "ranges.adjacent" for i in ep.issues):
                raise ValueError(f"Adjacent intervention ranges in episode {ep.number}")
            yield Trace.from_controls(
                ep.number,
                ep.controls,
                breaks=tuple(sorted(ep.breaks)),
                **_identity(src.origin),
                frame_seconds=_period(ep.clock, ep.times, src.fps),
                segments=tuple(_segments(ep.meta.get("intervention_ranges"), ep.labels)),
            )
    if report["severity"]["ERROR"]:
        issue = next(i for i in report["issues"] if i["severity"] == "ERROR")
        raise ValueError(f"Invalid input ({issue['code']}). Run validate --json for details")


def _clips(root, manifest):
    """Sidecars describe output order even when the export has no frame flag."""
    index = episodes = 0
    previous_end = None
    if not isinstance(manifest, dict):
        raise ValueError("Expected a JSON object in manifest.json")
    lineage = manifest.get("lineage")
    origin = _identity(lineage["source"] if lineage is not None else manifest.get("source"))
    with (
        (root / "frames.jsonl").open(encoding="utf-8") as frames,
        (root / "windows.jsonl").open(encoding="utf-8") as windows,
    ):
        for win in map(json.loads, windows):
            a, b = win["start"], win["stop"]
            if (
                win["output_episode"] != episodes
                or win["output_from"] != index
                or not 0 <= a <= win["human_start"] < win["human_stop"] <= b
            ):
                raise ValueError("Invalid window bounds or output order")
            controls = []
            labels = []
            times = []
            for i in range(a, b):
                line = next(frames, None)
                if line is None:
                    raise ValueError("Missing frame provenance")
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Invalid frame provenance at output {index}")
                source = row.get("source")
                if not isinstance(source, dict) or any(
                    type(source.get(k)) is not int for k in ("episode_index", "frame_index")
                ):
                    raise ValueError("Missing frame provenance")
                times.append(source.get("timestamp"))
                human = win["human_start"] <= i < win["human_stop"]
                if (
                    row["output_index"] != index
                    or row["output_episode"] != episodes
                    or row["output_frame"] != i - a
                    or source["episode_index"] != win["episode"]
                    or source["frame_index"] != i
                    or row["correction"] is not human
                    or row["authority"] != (Control.HUMAN if human else Control.POLICY)
                ):
                    raise ValueError(f"Inconsistent frame provenance at output {index}")
                controls.append(Control(row["authority"]))
                if not isinstance(row.get("labels", {}), dict):
                    raise ValueError(f"Invalid frame labels at output {index}")
                labels.append(row.get("labels", {}))
                index += 1
            episodes += 1
            # Adjacent human runs in separate ChunkBias windows imply a
            # clock barrier, even for a zero-context extraction.
            number = win["episode"]
            offset = 0
            period = _period(win.get("clock"), times, manifest.get("fps"))
            if lineage is not None:
                if type(number) is not int or not 0 <= number < len(lineage["clips"]):
                    raise ValueError("Missing parent clip provenance")
                number, offset, n, period = lineage["clips"][number]
                if b > n:
                    raise ValueError("Window outside parent provenance")
            split = previous_end == (number, offset + win["human_start"])
            previous_end = (number, offset + win["human_stop"])
            yield Trace.from_controls(
                number,
                controls,
                start=a + offset,
                frame_seconds=period,
                breaks=(0,) if split else (),
                segments=tuple(_segments(win.get("source_ranges"), labels, a, b)),
                fragment=True,
                **origin,
            )
        if (
            next(frames, None) is not None
            or index != manifest["output_frames"]
            or episodes != manifest["output_episodes"]
        ):
            raise ValueError("Inconsistent provenance totals")


def _summaries(root, require_separated):
    """Explicitly assume a complete policy complement for inclusive Boden-style annotations."""
    paths = sorted(root.glob("*/meta/episodes.jsonl"))
    if (root / "meta/episodes.jsonl").exists():
        paths.append(root / "meta/episodes.jsonl")
    if not paths:
        raise ValueError("Expected meta/episodes.jsonl under one or more task folders")
    seen = set()
    for path in paths:
        task = path.parents[1].name
        if task in seen:
            raise ValueError(f"Duplicate task identity {task}")
        seen.add(task)
        numbers = set()
        for row in metadata_rows(path.parents[1]):
            n, number = row["length"], row["episode_index"]
            if (
                type(n) is not int
                or n <= 0
                or type(number) is not int
                or number < 0
                or number in numbers
            ):
                raise ValueError("Invalid length or duplicate episode key")
            numbers.add(number)
            spans = parse_ranges(row["intervention_ranges"], n)
            if require_separated and any(
                a == b for (_, b), (a, _) in zip(spans, spans[1:], strict=False)
            ):
                raise ValueError(f"Adjacent intervention ranges in {task}/{number}")
            if (
                row["intervention_segments"] != len(spans)
                or row["has_intervention"] is not bool(spans)
                or row["intervention_frames"] != sum(b - a for a, b in spans)
            ):
                raise ValueError(f"Summary disagrees with ranges for {task}/{number}")
            labels = bytearray([P]) * n
            for a, b in spans:
                labels[a:b] = bytes([H]) * (b - a)
            yield Trace(
                number,
                bytes(labels),
                task,
                str(root),
                segments=tuple(_segments(row["intervention_ranges"])),
            )
        if not numbers:
            raise ValueError(f"Empty summary for {task}")


def load_traces(
    dataset: str | Path,
    *,
    flag=None,
    ranges=False,
    summaries=False,
    require_separated=False,
) -> tuple[list[Trace], str, list[str]]:
    """Analyze a local source or extraction without loading models or decoding media."""
    root = Path(dataset).resolve()
    if not root.is_dir():
        raise ValueError(f"Expected a local directory: {dataset}")
    sidecars = any((root / k).exists() for k in ("manifest.json", "windows.jsonl", "frames.jsonl"))
    if (summaries or sidecars) and (flag or ranges):
        raise ValueError("Flag and range overrides apply only to original LeRobot rows")
    validation = None
    if summaries and sidecars:
        raise ValueError("Cannot override ChunkBias provenance with summaries")
    if summaries:
        traces = _summaries(root, require_separated)
        provenance = (
            "Local summary coordinates only. Inclusive human ranges and assumed policy complement."
        )
    elif sidecars:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        traces = _clips(root, manifest)
        provenance = "ChunkBias sidecar coordinates. Verify each export against its parent."
    else:
        src = Source(root)
        adapter = detect(src, flag, ranges)
        validation = scan_report(src, adapter)
        traces = _source(src, adapter, validation, require_separated)
        provenance = "Observable dataset rows only. Earlier duplication cannot be inferred."
    traces = list(traces)
    warnings = (
        sorted({i["code"] for i in validation["issues"] if i["severity"] == "WARNING"})
        if validation
        else []
    )
    if any(not t.revision for t in traces):
        warnings.append("Unpinned source. Identity is limited to the supplied dataset.")
    return traces, provenance, warnings


def analyze(
    dataset: str | Path,
    horizons=HORIZONS,
    *,
    strategies=("human",),
    padding="clip",
    flag=None,
    ranges=False,
    summaries=False,
) -> dict:
    """Analyze a local source or extraction without loading models or decoding media."""
    traces, provenance, warnings = load_traces(
        dataset, flag=flag, ranges=ranges, summaries=summaries
    )
    rows = analyze_episodes(traces, horizons, strategies=strategies, padding=padding)
    for row in rows:
        row.update(provenance=provenance, warnings=warnings)
    return dict(rows=rows)


def bias_table(rows, views=("tasks", "lengths")):
    """Flatten the selected human distributions, with one row per comparison group."""
    for row in rows:
        summary = {}
        for key, value in row.items():
            if key in ("tasks", "lengths"):
                continue
            if isinstance(value, dict):
                summary.update({key + "_" + k: v for k, v in value.items()})
            else:
                summary[key] = json.dumps(value) if isinstance(value, list) else value
        for view in views:
            for group in row[view]:
                yield dict(**summary, view=view, **{"group_" + k: v for k, v in group.items()})


def print_bias(rows, source, warnings, tasks, lengths, as_json, as_csv):
    if as_json:
        print(
            json.dumps(
                dict(provenance=source, warnings=warnings, rows=rows), indent=2, allow_nan=False
            )
        )
        return
    views = [k for k, flag in (("tasks", tasks), ("lengths", lengths)) if flag]
    if as_csv:
        table = list(bias_table(rows, views))
        fields = dict.fromkeys(k for r in table for k in r)
        writer = csv.DictWriter(
            sys.stdout, fieldnames=[*fields, "provenance", "warnings"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(dict(r, provenance=source, warnings=json.dumps(warnings)) for r in table)
        return

    def fmt(n, spec=".2%"):
        if spec == "+.2f" and n is not None and abs(n) < 0.005:
            n = 0.0
        return format(n, spec) if n is not None else "-"

    print(source, *warnings, sep="\n")
    print("Human targets only for shares and concentration. Reuse includes zero counts.")
    for r in rows:
        print(
            f"\nK={r['horizon']} {r['strategy']} {r['objective'] or ''} | "
            f"H/P/unknown targets {r['human_targets']:,}/{r['policy_targets']:,}/{r['unknown_targets']:,} | "
            f"{r['unknown_frames']:,} unknown source rows"
        )
        print(
            f"Kept {r['retained_actions']:,}/{r['human_frames']:,} actions and "
            f"{r['retained_runs']:,}/{r['runs']:,} runs | effective {fmt(r['action']['effective'], ',.1f')} | "
            f"task TV {fmt(r['task_metrics']['tv'], '.4f')}"
        )
        if r["objective"]:
            w = r["occurrence_weight"]
            print(
                f"Per-occurrence mass min/median/max {fmt(w['min'], '.5g')} / "
                f"{fmt(w['median'], '.5g')} / {fmt(w['max'], '.5g')}"
            )
            print(
                f"Unreachable objective mass {fmt(r['unreachable_mass'])} | "
                f"missing task indices {r['missing_tasks']} | total mass {r['aggregate_mass']:.6g}"
            )
        for view in views:
            if view == "lengths" and r[view]:
                print("Run length in", r[view][0]["unit"], "(short means below K in frames)")
            print(f"{view:22}   frames    targets  original    share  shift pp   ratio  reuse")
            for item in r[view]:
                name = item.get("bucket") or item.get("task") or item["dataset"]
                print(
                    f"{name:22} {item['human_frames']:8,} {item['human_targets']:10,} "
                    f"{fmt(item['original_share']):>9} {fmt(item['share']):>8} "
                    f"{fmt(item['shift_pp'], '+.2f'):>9} {fmt(item['amplification'], '.2f'):>7} "
                    f"{fmt(item['mean_reuse'], '.2f'):>6}"
                )


def print_report(report, as_json=False, as_csv=False):
    rows = report["rows"]
    if as_json:
        print(json.dumps(report, indent=2, allow_nan=False))
    elif as_csv:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
            )
    else:

        def pct(value):
            return f"{value:7.2%}" if value is not None else "      -"

        print(rows[0]["provenance"])
        if rows[0]["warnings"]:
            print("Validation warnings", ", ".join(rows[0]["warnings"]))
        # A single source has identical pooled and task values. Show one table.
        task_count = len(
            {(r["dataset"], r["revision"], r["task"]) for r in rows if r["scope"] == "task"}
        )
        for r in rows:
            if task_count == 1 and r["scope"] == "pooled":
                continue
            if r["strategy"] == rows[0]["strategy"] and r["horizon"] == rows[0]["horizon"]:
                task = "Pooled" if r["scope"] == "pooled" else r["task"] or r["dataset"]
                print(
                    f"\n{task} | {r['frames']:,} frames | {r['human_frames']:,} human "
                    f"({pct(r['human_frame_share']).strip()}) | {r['policy_frames']:,} policy | "
                    f"{r['unknown_frames']:,} unknown | {r['runs']:,} runs"
                )
                print(
                    "   K strategy   windows   mixed P-major P/valid      active H/active P/active  H kept  short  reuse  unique   N_eff"
                )
            eff = r["effective_actions"]
            reuse = f"{r['reuse_mean']:.1f}" if r["reuse_mean"] else "-"
            print(
                f"{r['horizon']:4} {r['strategy']:8} {r['windows']:9} {pct(r['mixed_share'])} "
                f"{pct(r['majority_policy_share'])} {pct(r['policy_exposure'])} "
                f"{r['supervised']:11}  {pct(r['human_supervision'])}  {pct(r['policy_supervision'])} "
                f"{pct(r['human_retention'])} {r['short_runs']:6} {reuse:>6} "
                f"{r['unique_actions']:7} {round(eff) if eff else '-':>7}"
            )
        print(
            "Mixed and policy-majority use sampled windows. Active counts supervised slots.\n"
            "H kept uses unique human frames. Short counts human runs shorter than K. Reuse is the mean per exposed action."
        )
