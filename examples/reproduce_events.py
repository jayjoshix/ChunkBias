"""Reproduce the pinned event tables, including the recorded tabletop control timeline."""

import argparse
from dataclasses import replace
from pathlib import Path

from chunkbias.event_report import analyze_events, write_events
from chunkbias.exposure_io import load_traces

if __package__:
    from .reproduce_exposure import DIGESTS, REPO, REVISION, read_pinned
else:
    from reproduce_exposure import DIGESTS, REPO, REVISION, read_pinned

TABLE = "clean_stains_off_tabletop"


def pinned_events(root, download=False):
    tasks = read_pinned(root, download)
    traces = [
        replace(t, dataset=REPO, revision=REVISION) for t in load_traces(root, summaries=True)[0]
    ]
    report = analyze_events(traces)
    report["source"].update(
        sha256=DIGESTS, annotation="Inclusive human ranges. All other rows assumed policy."
    )
    number, length, ranges = tasks[TABLE][7]
    report["case"] = dict(task=TABLE, episode=number, length=length, human_half_open=ranges)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned summaries")
    parser.add_argument(
        "--output", type=Path, required=True, help="Fresh directory outside summaries"
    )
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error("Choose a destination outside the dataset")
    report = pinned_events(args.root, args.download)
    write_events(report, args.output)
    for row in report["paired"]:
        if row["group"] == "all" and row["width"] == 10 and row["objective"] is None:
            print(*(row[k] for k in ("horizon", "strategy", "runs", "first", "last", "ratio")))


if __name__ == "__main__":
    main()
