"""Pinned paired comparison, literal verification and full stress grid."""

import argparse
from dataclasses import replace
from pathlib import Path

from chunkbias.exposure_io import load_traces
from chunkbias.stress import MODES, analyze_stress
from chunkbias.stress_io import write_stress

if __package__:
    from .reproduce_exposure import DIGESTS, REPO, REVISION, read_pinned
    from .verify_stress import boundary_groups, verify
else:
    from reproduce_exposure import DIGESTS, REPO, REVISION, read_pinned
    from verify_stress import boundary_groups, verify


def pinned(root, download=False):
    tasks = read_pinned(root, download)
    traces = [
        replace(t, dataset=REPO, revision=REVISION)
        for t in load_traces(root, summaries=True, require_separated=True)[0]
    ]
    return tasks, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--reference", type=Path, help="Optional read-only timing reference directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or any(
        args.output.resolve().is_relative_to(p.resolve()) for p in (args.root, args.reference) if p
    ):
        parser.error("Choose a new output outside the input directories")
    tasks, traces = pinned(args.root, args.download)
    paired = analyze_stress(traces, modes=("coupled", "mask", "starts"), shifts=(-1, 0, 1))
    paired["episode_bootstrap_95"] = verify(tasks, paired, args.reference)
    paired["boundary_groups"] = boundary_groups(tasks, paired["rows"])
    print("Literal checks passed. Episode intervals", paired["episode_bootstrap_95"], flush=True)
    for name, report in (("paired", paired), ("grid", analyze_stress(traces, modes=MODES))):
        report.update(
            sha256=DIGESTS, provenance="Inclusive human ranges with assumed policy complement"
        )
        write_stress(report, args.output / name)
        print(name, len(report["rows"]), "rows", flush=True)


if __name__ == "__main__":
    main()
