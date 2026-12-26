"""Time pinned loading and stress analysis in a fresh process, excluding serialization."""

import argparse
import sys
import time
from pathlib import Path

import psutil

from chunkbias.stress import MODES, analyze_stress

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from reproduce_stress import pinned  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--grid", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    cpu = time.process_time()
    _, traces = pinned(args.root)
    loaded = time.perf_counter()
    if args.grid:
        report = analyze_stress(traces, modes=MODES)
    else:
        report = analyze_stress(traces, [100], modes=MODES[:3], shifts=[-1, 0, 1])
    elapsed = time.perf_counter() - start
    used = time.process_time() - cpu
    if sys.platform == "win32":
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    print(
        f"{len(report['rows'])} rows, load {loaded - start:.3f}s, total wall {elapsed:.3f}s, "
        f"CPU {used:.3f}s, peak {peak / 2**20:.2f} MiB"
    )


if __name__ == "__main__":
    main()
