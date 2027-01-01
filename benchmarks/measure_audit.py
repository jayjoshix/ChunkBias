"""Run a reproducible stream of dense synthetic windows, with no model or file reads."""

import argparse
import json
import platform
import sys
import time

import psutil

from chunkbias.audit import audit


def peak_mib():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def measure(groups, batch, horizon, unique):
    n = 1024

    def stream():
        for g in range(groups):
            draws = []
            for i in range(batch):
                d = g * batch + i
                start = (d * 73) % n
                draws.append(
                    dict(
                        source="ep",
                        start=start,
                        weight=(d + 1) / (groups * batch) if unique else 1,
                        ids=[min(n - 1, start + j) for j in range(horizon)],
                        mask=[start + j < n for j in range(horizon)],
                    )
                )
            yield draws

    data = dict(lengths={"ep": n}, group_count=groups, groups=stream())
    t = time.perf_counter()
    report = audit(data)
    elapsed = time.perf_counter() - t
    return dict(
        python=platform.python_version(),
        platform=platform.system(),
        groups=groups,
        batch=batch,
        horizon=horizon,
        unique_weights=unique,
        slots=report["slots"],
        seconds=elapsed,
        slots_per_second=report["slots"] / elapsed,
        peak_mib=peak_mib(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--unique", action="store_true")
    print(json.dumps(measure(**vars(p.parse_args()))))
