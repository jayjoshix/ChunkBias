"""Run each measurement in a fresh process. Time excludes source download."""

import argparse
import json
import sys
import time
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

import psutil

from chunkbias.pipeline import run

timings = Counter()
peak_png_bytes = 0


@contextmanager
def profile_writer():
    """Time synchronous calls on the pinned LeRobot writer, without changing its output."""
    from lerobot.datasets import dataset_writer as writer
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    from chunkbias import export

    def timed(fn, key):
        def call(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            timings[key] += time.perf_counter() - start
            return result

        return call

    decode = export.decode

    def measured_decode(*args):
        with closing(decode(*args)) as frames:
            while True:
                start = time.perf_counter()
                frame = next(frames, None)
                timings["decode"] += time.perf_counter() - start
                if frame is None:
                    return
                yield frame

    compute = timed(writer.compute_episode_stats, "statistics")

    def measured_stats(data, features):
        global peak_png_bytes
        size = sum(
            Path(file).stat().st_size
            for k, spec in features.items()
            if spec["dtype"] == "video"
            for file in data[k]
        )
        peak_png_bytes = max(peak_png_bytes, size)
        return compute(data, features)

    meta = LeRobotDatasetMetadata
    with (
        patch.object(export, "decode", measured_decode),
        patch.object(writer, "encode_video_frames", timed(writer.encode_video_frames, "encode")),
        patch.object(
            writer, "concatenate_video_files", timed(writer.concatenate_video_files, "concat")
        ),
        patch.object(writer, "compute_episode_stats", measured_stats),
        patch.object(meta, "save_episode", timed(meta.save_episode, "metadata")),
        patch.object(meta, "finalize", timed(meta.finalize, "metadata")),
    ):
        yield


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("dataset", type=Path)
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--output", type=Path)
mode.add_argument("--verify", type=Path)
parser.add_argument("--flag")
parser.add_argument("--lerobot", action="store_true")
parser.add_argument("--check-videos", action="store_true")
args = parser.parse_args()
target = vars(args).pop("verify")
if args.lerobot and not args.output:
    parser.error("--lerobot needs --output")
started = time.perf_counter()
if target:
    from chunkbias.verify import verify

    result = verify(args.dataset, target)
elif args.lerobot:
    with profile_writer():
        result = run(**vars(args))
else:
    result = run(**vars(args))
elapsed = time.perf_counter() - started
if not target and result["severity"]["ERROR"]:
    raise ValueError(result["issues"])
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
            dataset=str(args.dataset),
            elapsed_s=round(elapsed, 4),
            peak_bytes=peak,
            download_bytes=result.get("source", {}).get("bytes"),
            output_bytes=sum(f.stat().st_size for f in args.output.rglob("*") if f.is_file())
            if args.output
            else 0,
            peak_png_bytes=peak_png_bytes,
            phases_s={k: round(v, 4) for k, v in timings.items()},
            **(
                result
                if target
                else {
                    k: result.get(k)
                    for k in (
                        "episodes",
                        "frames",
                        "segments",
                        "output_frames",
                        "authority",
                        "severity",
                    )
                }
            ),
        )
    )
)
