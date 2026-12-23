"""Let LeRobot own encoding, scalar serialization, task indexing and statistics."""

from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np

from .detection import BASE
from .models import Episode, Window
from .source import Source
from .video import decode


def writer(src: Source, root: Path):
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if type(src.fps) is not int:
        raise ValueError("Export requires integer fps")
    extra = set(src.schema.names) - set(src.features) - set(BASE)
    if extra:
        raise ValueError(f"Columns lack feature definitions: {extra}")
    features = {}
    for key, spec in src.features.items():
        if key in BASE:
            continue
        if "/" in key or "\\" in key or ":" in key or ".." in key:
            raise ValueError(f"Unsupported feature name {key}")
        info = spec.get("info") or {}
        if (
            spec["dtype"] in ("image", "language")
            or info.get("video.is_depth_map")
            or info.get("is_depth_map")
        ):
            raise ValueError("Use manifest mode for embedded images, depth or language features")
        features[key] = {
            "dtype": spec["dtype"],
            "shape": tuple(spec["shape"]),
            "names": spec.get("names"),
        }
    return LeRobotDataset.create(
        repo_id="local/windows",
        root=root,
        fps=src.fps,
        robot_type=src.info.get("robot_type"),
        features=features,
        use_videos=bool(src.videos),
        video_backend="pyav",
        rgb_encoder=RGBEncoderConfig(vcodec="h264", crf=12, preset="veryfast", g=12)
        if src.videos
        else None,
    )


def _save_episode(dataset, src: Source, rows: list[dict]) -> None:
    """Adapt LeRobot 0.7.1 statistics before both Parquet and aggregate writes."""
    save_metadata = dataset.meta.save_episode

    def save_episode(episode_index, episode_length, episode_tasks, episode_stats, episode_metadata):
        # The upstream E[x²] - E[x]² loses precision for epoch-valued capture_time.
        for key, stats in episode_stats.items():
            if key not in BASE and key not in src.videos:
                values = np.asarray([row[key] for row in rows], dtype=np.float64)
                stats["std"] = np.atleast_1d(values.std(axis=0))
        # Singleton integer/bool extrema change the metadata shard schema (#5333).
        if episode_length == 1:
            for stats in episode_stats.values():
                for name in ("min", "max"):
                    stats[name] = stats[name].astype(np.float64)
        return save_metadata(
            episode_index, episode_length, episode_tasks, episode_stats, episode_metadata
        )

    dataset.meta.save_episode = save_episode
    try:
        dataset.save_episode(parallel_encoding=False)
    finally:
        del dataset.meta.save_episode


def finalize(dataset) -> None:
    """Release staging files even when the pinned writer fails during its last flush."""
    try:
        dataset.finalize()
    except BaseException as exc:
        # In 0.7.1 a failed metadata flush skips close and __del__ retries it.
        # The staged dataset is being discarded. Preserve the original failure.
        dataset.meta._metadata_buffer.clear()
        for owner in (dataset.writer, dataset.meta):
            if owner._pq_writer is not None:
                try:
                    owner._pq_writer.close()
                except OSError as close_error:
                    exc.add_note(f"Closing staged Parquet failed: {close_error}")
                owner._pq_writer = None
        raise


def write_episode(output, src: Source, ep: Episode, w: Window) -> None:
    if not src.videos and any(
        abs(ep.times[i] - ep.times[w.start] - (i - w.start) / src.fps) > 0.001
        for i in range(w.start, w.stop)
    ):
        raise ValueError("Off-grid timestamps cannot be faithfully exported at fixed fps")
    with ExitStack() as stack:
        cameras = {
            k: stack.enter_context(closing(decode(src, ep, k, w.start, w.stop))) for k in src.videos
        }
        rows = ep.rows.slice(w.start, w.stop - w.start).to_pylist()
        for row in rows:
            if row.get("task_index") not in src.tasks:
                raise ValueError("Export needs task_index and matching meta/tasks")
            frame = {"task": src.tasks[row["task_index"]]}
            for key, feature in src.features.items():
                if key in BASE:
                    continue
                if key in cameras:
                    frame[key] = next(cameras[key])
                elif row.get(key) is None:
                    raise ValueError(f"Missing {key}. Use manifest mode to preserve nulls")
                elif feature["dtype"] == "string":
                    frame[key] = row[key]
                else:
                    value = np.asarray(row[key], dtype=feature["dtype"])
                    if value.tolist() != row[key]:
                        raise ValueError(
                            f"Lossy numeric conversion for {key}. Check source feature dtype"
                        )
                    if not np.isfinite(value).all():
                        raise ValueError(f"Non-finite {key} in episode {ep.number}")
                    if list(value.shape) != feature["shape"] and not (
                        value.ndim == 0 and feature["shape"] == [1]
                    ):
                        raise ValueError(f"Shape of {key} differs from feature definition")
                    frame[key] = value.reshape(feature["shape"])
            output.add_frame(frame)
    _save_episode(output, src, rows)
