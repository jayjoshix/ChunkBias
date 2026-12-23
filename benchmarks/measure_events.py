"""Measure a complete public event run from local pinned summaries in a fresh process."""

import argparse
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from reproduce_events import pinned_events, write_events  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.resolve().is_relative_to(args.root.resolve()):
        parser.error("Destination must be outside the dataset")
    start = time.perf_counter()
    study = pinned_events(args.root)
    analyzed = time.perf_counter()
    write_events(study, args.destination)
    end = time.perf_counter()
    if sys.platform == "win32":
        peak = psutil.Process().memory_info().peak_wset
    else:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
    print(
        f"Analysis {analyzed - start:.3f}s, write {end - analyzed:.3f}s, total {end - start:.3f}s, peak {peak / 2**20:.2f} MiB"
    )
    print({p.name: p.stat().st_size for p in sorted(args.destination.iterdir())})


if __name__ == "__main__":
    main()
