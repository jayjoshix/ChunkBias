"""Inspect human takeovers, measure action exposure or extract context."""

import argparse
import json
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from . import audit_cli
from .bias import compare, describe
from .event_report import WIDTHS, analyze_events, write_csv, write_events
from .exposure import HORIZONS, STRATEGIES
from .exposure_io import analyze, load_traces, print_bias, print_report
from .hub import fetch
from .pipeline import run
from .rebalance import FILTERS, OBJECTIVES, ExposurePlan
from .stress_io import options, run_stress


def _inputs(cmd, *, stress=False):
    cmd.add_argument(
        "dataset",
        type=Path,
        help="Complete LeRobot episodes or summaries"
        if stress
        else "Local LeRobot root, ChunkBias export or summary directory",
    )
    if not stress:
        cmd.add_argument(
            "--padding",
            choices=("clip", "drop"),
            default="clip",
            help="Mask unavailable slots or drop incomplete chunks",
        )
    mapping = cmd.add_mutually_exclusive_group()
    mapping.add_argument("--flag", help="Confirm binary control column")
    mapping.add_argument(
        "--ranges", action="store_true", help="Use inclusive episode ranges for LeRobot rows"
    )
    mapping.add_argument(
        "--summaries",
        action="store_true",
        help="Use only Boden-style episode summaries, assuming complete ranges",
    )
    output = cmd.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true")
    output.add_argument("--csv", action="store_true")


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="chunkbias", description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)
    audit_cli.options(commands)
    stress = commands.add_parser("stress", help="Measure sensitivity to annotation timing")
    _inputs(stress, stress=True)
    options(stress)
    events = commands.add_parser("events", help="Align human target exposure to run boundaries")
    _inputs(events)
    events.add_argument("--horizons", type=int, nargs="+", default=[100])
    events.add_argument("--widths", type=int, nargs="+", default=WIDTHS)
    events.add_argument("--max-offset", type=int, default=100)
    events.add_argument("--bins", type=int, default=20)
    events.add_argument("--strategy", choices=FILTERS, nargs="+", default=FILTERS)
    events.add_argument(
        "--objective", choices=("ordinary", *OBJECTIVES), nargs="+", default=["ordinary"]
    )
    events.add_argument(
        "--output", type=Path, help="Write JSON and all five CSVs to a new directory"
    )
    exposure = commands.add_parser("exposure", help="Measure forward action supervision offline")
    _inputs(exposure)
    exposure.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=HORIZONS,
        help=f"Forward chunk lengths (default {HORIZONS})",
    )
    selection = exposure.add_mutually_exclusive_group()
    selection.add_argument("--compare", action="store_true", help="Compare all five strategies")
    selection.add_argument(
        "--strategy",
        choices=STRATEGIES,
        help="Default human starts, all valid targets",
    )
    exposure.add_argument(
        "--task-mix", action="store_true", help="Compare human mass by source task"
    )
    exposure.add_argument(
        "--length-bias", action="store_true", help="Compare short and long target runs"
    )
    lengths = exposure.add_mutually_exclusive_group()
    lengths.add_argument("--buckets", nargs="+", type=int, help="Run length cut points in frames")
    lengths.add_argument(
        "--seconds", nargs="+", type=float, help="Duration cut points on verified regular clocks"
    )
    lengths.add_argument("--exact", action="store_true", help="One bucket per observed run length")
    balance = commands.add_parser(
        "rebalance", help="Measure or export experimental human target weights"
    )
    _inputs(balance)
    balance.add_argument("--horizon", type=int, default=100)
    balance.add_argument("--objective", choices=OBJECTIVES, default=OBJECTIVES[0])
    balance.add_argument("--strategy", choices=FILTERS, default="masked")
    balance.add_argument(
        "--manifest", type=Path, help="New compact JSON weights file (.gz for gzip)"
    )
    for name, help_text in [
        ("inspect", "Summarize schema and observed control runs"),
        ("validate", "Check labels, clocks, counts and references"),
        ("extract", "Create independent context windows and provenance"),
    ]:
        cmd = commands.add_parser(name, help=help_text, description=help_text)
        cmd.add_argument("dataset", help="Local LeRobot root or public owner/dataset (64 MB cap)")
        cmd.add_argument(
            "--revision", default="main", help="Hub branch or commit, resolved before download"
        )
        cmd.add_argument("--subdir", default="", help="Task folder inside a Hub dataset")
        cmd.add_argument("--json", action="store_true", help="Print a machine-readable report")
        group = cmd.add_mutually_exclusive_group()
        group.add_argument("--flag", help="Confirm a binary column, 1 human / 0 policy")
        group.add_argument(
            "--ranges",
            action="store_true",
            help="Confirm inclusive episode intervention_ranges as complete authority",
        )
        cmd.add_argument(
            "--check-videos",
            action="store_true",
            help="Require local videos and probe timing with PyAV",
        )
        if name == "extract":
            cmd.add_argument(
                "--pre", type=float, default=2, help="Seconds of policy before takeover (default 2)"
            )
            cmd.add_argument(
                "--post", type=float, default=3, help="Seconds of policy after takeover (default 3)"
            )
            cmd.add_argument(
                "--output", required=True, type=Path, help="New directory outside the input"
            )
            cmd.add_argument(
                "--format",
                choices=["manifest", "lerobot"],
                default="manifest",
                help="Add LeRobot v3 materialization with lerobot (requires export extra)",
            )
    return top


def main(argv: list[str] | None = None) -> int:
    args = vars(parser().parse_args(argv))
    cmd = args.pop("command")
    as_json = args.pop("json")
    data = args.pop("dataset")
    revision = args.pop("revision", None)
    folder = args.pop("subdir", None)
    lerobot = args.pop("format", None) == "lerobot"
    try:
        if cmd in ("audit", "partition", "exclude"):
            return audit_cli.run(cmd, data, as_json, args)
        if cmd == "stress":
            run_stress(data, as_json, args)
            return 0
        if cmd == "events":
            traces, provenance, warnings = load_traces(
                data, **{key: args.pop(key) for key in ("flag", "ranges", "summaries")}
            )
            output = args.pop("output")
            if output and output.resolve().is_relative_to(data.resolve()):
                raise ValueError("Choose a new results directory outside the input")
            as_csv = args.pop("csv")
            report = analyze_events(
                traces,
                strategies=args.pop("strategy"),
                objectives=[None if v == "ordinary" else v for v in args.pop("objective")],
                **args,
            )
            report.update(provenance=provenance, warnings=warnings)
            if output:
                write_events(report, output)
            if as_json:
                print(json.dumps(report, allow_nan=False))
            elif as_csv:
                write_csv(report["paired"], sys.stdout)
            else:
                print(provenance, *warnings, sep="\n")
                print(
                    "K  filter  objective  width  runs  first mean  last mean  raw ratio  mass ratio"
                )
                for row in report["paired"]:
                    if row["group"] == "all":
                        print(
                            row["horizon"],
                            row["strategy"],
                            row["objective"] or "ordinary",
                            row["width"],
                            row["runs"],
                            *(
                                "-" if row[key] is None else format(row[key], ".4f")
                                for key in ("first_mean", "last_mean", "ratio", "mass_ratio")
                            ),
                        )
                for row in report["cross"]:
                    print(
                        row["horizon"],
                        row["strategy"],
                        row["objective"] or "ordinary",
                        "missing actions",
                        row["missing_actions"],
                        "unreachable objective mass",
                        row["unreachable_mass"],
                    )
            return 0
        if cmd in ("exposure", "rebalance"):
            as_csv = args.pop("csv")
            strategy = args.pop("strategy")
            if cmd == "exposure":
                all_modes = args.pop("compare")
                tasks, lengths = args.pop("task_mix"), args.pop("length_bias")
                grouping = {key: args.pop(key) for key in ("buckets", "seconds", "exact")}
                lengths = lengths or any(grouping.values())
                if not (tasks or lengths):
                    strategies = STRATEGIES if all_modes else (strategy or "human",)
                    print_report(analyze(data, strategies=strategies, **args), as_json, as_csv)
                    return 0
                if strategy:
                    raise ValueError(
                        "Task and length views compare human strategies together. Omit --strategy"
                    )
            traces, source, warnings = load_traces(
                data, flag=args["flag"], ranges=args["ranges"], summaries=args["summaries"]
            )
            if cmd == "rebalance":
                plan = ExposurePlan(traces, args["horizon"], padding=args["padding"])
                objective = args["objective"]
                tasks = lengths = True
                rows = [describe(plan, strategy, objective)]
                path = args["manifest"]
                if path:
                    if path.resolve().is_relative_to(data.resolve()):
                        raise ValueError("Choose a new manifest outside the input dataset")
                    plan.weights(objective, strategy).write(path, provenance=source)
            else:
                rows = compare(traces, args["horizons"], padding=args["padding"], **grouping)
            print_bias(rows, source, warnings, tasks, lengths, as_json, as_csv)
            return 0
        with ExitStack() as stack:
            path = Path(data)
            if not path.exists():
                if data.startswith((".", "/")) or "\\" in data:
                    raise ValueError(f"Local directory does not exist: {data}")
                temp = stack.enter_context(tempfile.TemporaryDirectory())
                path = fetch(
                    data,
                    Path(temp) / "source",
                    revision,
                    folder,
                    videos=lerobot or args["check_videos"],
                )
            report = run(path, **args, lerobot=lerobot)
        failed = report["severity"].get("ERROR", 0) > 0
        if as_json:
            print(json.dumps(report, indent=2, allow_nan=False))
        else:
            print(
                f"{report['version']} | {report['adapter']['name']} | {report['episodes']} episodes | {report['frames']} frames | {report['segments']} interventions"
            )
            print(" ".join(f"{k}={v}" for k, v in sorted(report["authority"].items())))
            if cmd == "inspect":
                print("Columns " + ", ".join(report["columns"]))
            else:
                for issue in report["issues"]:
                    print(
                        f"{issue['severity']} {issue['code']} episode={issue['episode']} frames={issue['frames']} {issue['explanation']}. {issue['action']}"
                    )
            if report["omitted_issues"]:
                print(f"{report['omitted_issues']} additional issues omitted")
            if "output_frames" in report:
                print(
                    f"Wrote {report['output_episodes']} windows ({report['output_frames']} frames) to {args['output']}"
                )
            if failed:
                print("Validation failed. Run validate --json for evidence.", file=sys.stderr)
        return int(failed)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        RuntimeError,
        IndexError,
        OverflowError,
    ) as exc:
        message = str(exc)
        if isinstance(exc, ImportError):
            message += ". Install '.[export]' from the checkout in a clean environment"
        if as_json:
            print(json.dumps({"error": message}))
        else:
            print(f"chunkbias: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
