"""Only access a camera when requested. Match decoded presentation timestamps."""

import math
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np

from .models import Episode, Issue
from .source import Source

TOLERANCE = 0.001


@lru_cache(maxsize=32)
def probe(path: Path, size: int, mtime: int) -> tuple[int, float, tuple[int, int, int]]:
    import av

    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        if stream.start_time not in (0, None) or not stream.average_rate:
            raise ValueError("Expected a zero-origin video with a known frame rate")
        if (
            stream.duration is not None
            and abs(
                float(stream.duration * stream.time_base)
                - stream.frames / float(stream.average_rate)
            )
            > TOLERANCE
        ):
            raise ValueError("Stream duration disagrees with frame count")
        return stream.frames, float(stream.average_rate), (stream.height, stream.width, 3)


def check_video(
    src: Source, ep: Episode, probe_files: bool, camera_ends: dict | None = None
) -> Iterator[Issue]:
    if (
        src.videos
        and probe_files
        and (
            ep.clock != "timestamp"
            or any(abs(t - i / src.fps) > TOLERANCE for i, t in enumerate(ep.times))
        )
    ):
        yield Issue(
            "video.alignment",
            "ERROR",
            ep.number,
            [],
            "Camera export requires complete zero-based episode timestamps on the frame grid",
            {"fps": src.fps},
            "Check the local clock against the video offset or use manifest mode",
        )
    paths = set()
    for key in src.videos:
        try:
            path, start, end = src.video(ep.number, key)
            if path in paths:
                raise ValueError("Multiple cameras reference the same file")
            paths.add(path)
            if (
                not math.isfinite(start)
                or start < 0
                or abs(start - round(start * src.fps) / src.fps) > TOLERANCE
                or (
                    end is not None
                    and (
                        not math.isfinite(end)
                        or abs(end - start - len(ep.rows) / src.fps) > TOLERANCE
                    )
                )
            ):
                raise ValueError(
                    f"Invalid camera interval [{start}, {end}) for {len(ep.rows)} frames"
                )
            until = end if end is not None else len(ep.rows) / src.fps
            if camera_ends is not None:
                previous, _ = camera_ends.get(path, (0, None))
                if start < previous - TOLERANCE or (
                    not src.origin.get("partial") and start > previous + TOLERANCE
                ):
                    raise ValueError(f"Unexpected video offset {start}s after {previous}s")
                camera_ends[path] = until, None
            if not path.is_file():
                yield Issue(
                    "video.unavailable",
                    "ERROR" if probe_files else "INFO",
                    ep.number,
                    [],
                    "Referenced video unavailable locally",
                    {"camera": key},
                    "Fetch the video for materialization",
                )
            elif probe_files:
                stat = path.stat()
                count, rate, shape = probe(path, stat.st_size, stat.st_mtime_ns)
                if camera_ends is not None:
                    camera_ends[path] = until, count
                if tuple(src.features[key]["shape"]) != shape:
                    raise ValueError(f"Camera dimensions differ from decoded stream {shape}")
                if (
                    abs(rate - src.fps) > 0.001
                    or not count
                    or round(start * rate) + len(ep.rows) > count
                    or (end is None and len(ep.rows) != count)
                ):
                    raise ValueError(
                        f"Stream reports {count} frames at {rate} Hz, required {len(ep.rows)} from {start}s"
                    )
        except (KeyError, ValueError, IndexError, TypeError, OSError) as exc:
            yield Issue(
                "video.alignment",
                "ERROR",
                ep.number,
                [],
                "Invalid video reference or timing",
                {"camera": key, "detail": str(exc)},
                "Inspect camera offsets, rate and frame count",
            )


def decode(src: Source, ep: Episode, key: str, start: int, stop: int) -> Iterator[np.ndarray]:
    import av

    path, offset, _ = src.video(ep.number, key)
    with av.open(str(path)) as movie:
        stream = movie.streams.video[0]
        target = offset + start / src.fps
        movie.seek(int(target / stream.time_base), stream=stream, backward=True)
        i = start
        for frame in movie.decode(stream):
            if frame.time is None:
                raise ValueError(f"{key} has a frame without a presentation timestamp")
            if i == start and frame.time < target - TOLERANCE:
                continue
            if abs(frame.time - target) > TOLERANCE:
                raise ValueError(
                    f"{key} episode {ep.number} frame {i}: expected {target}s, got {frame.time}s"
                )
            yield frame.to_ndarray(format="rgb24")
            i += 1
            if i == stop:
                return
            target = offset + i / src.fps
    raise ValueError(f"{key} ended before episode {ep.number} frame {i}")
