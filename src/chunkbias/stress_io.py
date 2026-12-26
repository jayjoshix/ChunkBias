"""Command line and flat tables for annotation timing sensitivity."""

import argparse
import json
import sys
from pathlib import Path

from .event_report import write_csv
from .exposure import HORIZONS
from .exposure_io import load_traces
from .stress import MODES, THRESHOLDS, analyze_stress


def _shifts(text):
    try:
        if ":" in text:
            lo, hi = map(int, text.split(":"))
            if lo > hi:
                raise ValueError
            return range(lo, hi + 1)
        return tuple(map(int, text.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use --shifts=-5:5 or --shifts=-1,0,1") from exc


def options(cmd):
    cmd.add_argument(
        "--horizon", "--horizons", dest="horizons", type=int, nargs="+", default=HORIZONS
    )
    cmd.add_argument(
        "--mode",
        choices=MODES,
        nargs="+",
        default=["coupled"],
        dest="modes",
        help="Compare on the intersection of eligible episodes across all settings",
    )
    cmd.add_argument("--shifts", type=_shifts, default="-5:5", help="Inclusive LO:HI or comma list")
    cmd.add_argument("--seed", type=int, default=0)
    cmd.add_argument(
        "--thresholds",
        nargs="+",
        type=float,
        default=THRESHOLDS,
        help="Illustrative fractional cutoffs, e.g. 0.005 0.01 0.02 0.05 0.10",
    )
    cmd.add_argument(
        "--output", type=Path, help="Write JSON and four CSV tables to a new directory"
    )


def write_stress(report, root):
    root = Path(root)
    root.mkdir(parents=True)
    with (root / "stress.json").open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, allow_nan=False)
    for name in ("rows", "population", "paired", "reverse"):
        with (root / f"{name}.csv").open("x", encoding="utf-8", newline="") as out:
            write_csv(report[name], out)


def run_stress(data, as_json, args):
    output = args.pop("output")
    if output and (output.resolve().is_relative_to(data.resolve()) or output.exists()):
        raise ValueError("Choose a new results directory outside the input")
    as_csv = args.pop("csv")
    traces, source, warnings = load_traces(
        data, require_separated=True, **{k: args.pop(k) for k in ("flag", "ranges", "summaries")}
    )
    report = analyze_stress(traces, **args)
    report.update(provenance=source, warnings=warnings)
    if output:
        write_stress(report, output)
    if as_json:
        print(json.dumps(report, allow_nan=False))
    elif as_csv:
        write_csv(report["rows"], sys.stdout)
    else:
        print(source, *warnings, sep="\n")
        for r in report["population"]:
            if r["scope"] == "pooled" and r["status"] != "invalid":
                print(
                    r["status"], r["reason"], r["episodes"], "episodes,", r["human"], "human frames"
                )
        print(
            "Pooled | mode  K  shift  total  policy targets  lost  new  HH  HP  PH  PP  empty  occurrence  window  source"
        )
        for r in report["rows"]:
            if r["scope"] == "pooled":
                print(
                    *(
                        r[k]
                        for k in (
                            "mode",
                            "horizon",
                            "shift",
                            "retained",
                            "incorrect",
                            "lost",
                            "introduced",
                            "new_hh",
                            "new_hp",
                            "new_ph",
                            "new_pp",
                            "empty",
                        )
                    ),
                    *(
                        "-" if r[m] is None else format(r[m], ".3%")
                        for m in ("occurrence", "window", "source")
                    ),
                )
        print("New pairs use original control at start then target (H human, P policy).")
        print("See --json or --output for task, population, paired and threshold results.")
