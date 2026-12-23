"""Run one isolated CPU measurement, excluding imports and output formatting."""

import argparse
import json
import sys
import time

import psutil

from chunkbias.exposure import HORIZONS, STRATEGIES, Trace, analyze_episodes
from chunkbias.exposure_io import analyze


def synthetic(count):
    for i in range(count):
        start = 10 + i % 60
        # 2048 rows per episode. Vary run length and phase deterministically.
        cycle = b"\x01" * start + b"\x00" * (30 + i % 100) + b"\x01" * 380
        yield Trace(i, (cycle * 5)[:2048])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Local directory, or synthetic")
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--summaries", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    args = parser.parse_args()
    options = dict(horizons=args.horizons, strategies=STRATEGIES if args.compare else ("human",))
    start = time.perf_counter()
    if args.source == "synthetic":
        rows = analyze_episodes(synthetic(args.episodes), **options)
    else:
        rows = analyze(args.source, summaries=args.summaries, **options)["rows"]
    elapsed = time.perf_counter() - start
    if sys.platform == "win32":
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    r = rows[0]
    print(
        json.dumps(
            dict(
                source=args.source,
                episodes=r["episodes"],
                frames=r["frames"],
                horizons=len(set(args.horizons)),
                strategies=len(options["strategies"]),
                seconds=round(elapsed, 3),
                peak_mib=round(peak / 2**20, 2),
                frames_per_second=round(r["frames"] / elapsed),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
