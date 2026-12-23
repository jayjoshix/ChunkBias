"""One process per CPU measurement. Includes reading, comparisons and one gzip manifest."""

import argparse
import json
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import psutil
from measure_exposure import synthetic

from chunkbias.bias import describe
from chunkbias.exposure import HORIZONS
from chunkbias.exposure_io import load_traces
from chunkbias.rebalance import OBJECTIVES, ExposurePlan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Local dataset or synthetic")
    parser.add_argument("--flag")
    parser.add_argument("--summaries", action="store_true")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--episodes", type=int, default=4096)
    args = parser.parse_args()
    start = time.perf_counter()
    if args.source == "synthetic":
        traces = [replace(t, dataset="synthetic") for t in synthetic(args.episodes)]
        provenance = "Synthetic"
    else:
        traces, provenance, _ = load_traces(args.source, flag=args.flag, summaries=args.summaries)
    report = {}
    for k in args.horizons:
        before = time.perf_counter()
        plan = ExposurePlan(traces, k)
        for mode in ("original", "human", "strict", "masked", "stop"):
            describe(plan, mode)
        times = {}
        for obj in OBJECTIVES:
            t = time.perf_counter()
            describe(plan, "masked", obj)
            times[obj] = round(time.perf_counter() - t, 4)
        report[k] = dict(
            seconds=round(time.perf_counter() - before, 4),
            actions=int(plan.task_sizes.sum()),
            targets=int(plan.counts["masked"].sum()),
            objectives=times,
        )
        if k == (100 if 100 in args.horizons else args.horizons[-1]):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "weights.json.gz"
                plan.weights().write(path, provenance=provenance)
                report[k]["manifest_bytes"] = path.stat().st_size
    elapsed = time.perf_counter() - start
    if sys.platform == "win32":
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    print(
        json.dumps(
            dict(
                source=args.source,
                frames=int(plan.frames.sum()),
                seconds=round(elapsed, 3),
                peak_mib=round(peak / 2**20, 2),
                horizons=report,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
