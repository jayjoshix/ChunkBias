"""Read back an exported dataset against its source and sidecars. CPU only."""

import argparse
import json
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .detection import BASE, detect
from .models import Control
from .pipeline import scan
from .segmentation import windows
from .source import Source
from .validation import analyze
from .video import check_video, decode


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(f"Round-trip mismatch: {detail}")


def check_schema(original: Source, result: Source):
    require(result.info["codebase_version"] == "v3.0" and result.fps == original.fps, "version/fps")
    require(set(result.features) == set(original.features).union(BASE), "feature keys")
    require(set(result.schema.names) == set(result.features) - set(original.videos), "data columns")
    require(
        not result.duplicates and list(result.meta) == list(range(result.info["total_episodes"])),
        "episode keys",
    )
    require(set(result.tasks) == set(range(result.info["total_tasks"])), "task IDs")
    require(original.info.get("robot_type") == result.info.get("robot_type"), "robot type")
    bounds = {}
    first = 0
    for file in result.files:
        stop = first + pq.read_metadata(file).num_rows
        bounds[file] = (first, stop)
        first = stop
    for meta in result.meta.values():
        file = result.root / result.info["data_path"].format(
            chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"]
        )
        require(
            file in bounds
            and bounds[file][0]
            <= meta["dataset_from_index"]
            < meta["dataset_to_index"]
            <= bounds[file][1],
            "data shard reference",
        )
    for key, feature in result.features.items():
        if key in BASE:
            dtype = "float32" if key == "timestamp" else "int64"
            require(feature["dtype"] == dtype and feature["shape"] == [1], key)
        else:
            require(
                all(
                    feature.get(k) == original.features[key].get(k)
                    for k in ("dtype", "shape", "names")
                ),
                f"{key} feature",
            )
        if key in original.videos:
            h, w, c = feature["shape"]
            info = feature["info"]
            require(
                [
                    info["video." + field]
                    for field in ("height", "width", "channels", "fps", "codec")
                ]
                == [h, w, c, result.fps, "h264"],
                f"{key} video info",
            )
        else:
            dtype = pa.type_for_alias(feature["dtype"])
            if feature["shape"] != [1]:
                for size in reversed(feature["shape"]):
                    dtype = pa.list_(dtype, size)
            require(result.schema.field(key).type == dtype, f"{key} Parquet type")


def check_episode_stats(result, rows, meta):
    for key, feature in result.features.items():
        if feature["dtype"] == "string":
            continue
        prefix = f"stats/{key}/"
        require(meta[prefix + "count"] == [len(rows)], f"{key} episode count")
        if key in result.videos:
            mean = np.asarray(meta[prefix + "mean"])
            require(
                mean.shape == (3, 1, 1) and np.all((0 <= mean) & (mean <= 1)),
                f"{key} channel means",
            )
            continue
        x = np.asarray(rows[key].to_pylist(), dtype=np.float64)
        for name in ("min", "max", "mean", "std"):
            expected = np.atleast_1d(getattr(x, name)(axis=0))
            observed = np.asarray(meta[prefix + name])
            require(
                observed.shape == expected.shape
                and np.allclose(
                    observed, expected, atol=1e-6, rtol=1e-7 if key == "timestamp" else 1e-10
                ),
                f"{key} episode {name}",
            )


def check_aggregate(result, total):
    aggregate = json.loads((result.root / "meta/stats.json").read_text(encoding="utf-8"))
    episodes = list(result.meta.values())
    weights = [ep["length"] for ep in episodes]
    for key, feature in result.features.items():
        if feature["dtype"] == "string":
            continue
        stats = aggregate[key]
        require(stats["count"] == [total], f"{key} stats count")
        parts = {
            name: np.array([ep[f"stats/{key}/{name}"] for ep in episodes])
            for name in ("min", "max", "mean", "std")
        }
        mean = np.average(parts["mean"], weights=weights, axis=0)
        variance = np.average(
            parts["std"] ** 2 + (parts["mean"] - mean) ** 2, weights=weights, axis=0
        )
        expected = dict(
            min=parts["min"].min(0), max=parts["max"].max(0), mean=mean, std=np.sqrt(variance)
        )
        for name, values in expected.items():
            require(
                np.shape(stats[name]) == values.shape
                and np.allclose(stats[name], values, rtol=1e-9, atol=1e-6),
                f"{key} aggregate {name}",
            )


def image_error(x, y, location):
    require(x.shape == y.shape, "camera geometry")
    error = np.abs(x.astype(np.int16) - y)
    mae = float(error.mean())
    require(mae < 12, f"{location} RGB mean absolute error {mae}")
    # A small moving object may be invisible to a whole-frame average.
    if error.max() >= 96:
        h, w = error.shape[0] // 8, error.shape[1] // 8
        if h and w:
            tiles = error[: h * 8, : w * 8].reshape(h, 8, w, 8, 3)
            require(tiles.mean(axis=(1, 3, 4)).max() < 96, f"{location} local RGB error")
    return mae


def verify(source: Path, output: Path) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from torch.utils.data import DataLoader

    source = Path(source)
    output = Path(output).resolve()
    original = Source(source)
    result = Source(output, include_stats=True)
    check_schema(original, result)
    report = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    require(report["source"] == original.origin, "origin")
    from .pipeline import parent_clips

    _, lineage = parent_clips(original.root)
    require(report.get("lineage") == lineage, "parent provenance")
    require(
        report.get("tasks") == {str(i): name for i, name in original.tasks.items()}, "source tasks"
    )
    require(report["fps"] == original.fps and report["format"] == "lerobot-v3.0", "manifest format")
    flag = report["adapter"]["flag"] if report["adapter"]["name"] == "explicit" else None
    ranges = report["adapter"]["name"] == "ranges"
    adapter = detect(original, flag, ranges)
    require(asdict(adapter) == report["adapter"], "control adapter")
    require(all(np.isfinite(report[k]) and report[k] >= 0 for k in ("pre", "post")), "context")
    audit = dict(
        episodes=0,
        frames=0,
        segments=0,
        authority=Counter(),
        severity=Counter(),
        issues=[],
        omitted_issues=0,
    )
    ds = LeRobotDataset(repo_id="local/windows", root=output, video_backend="pyav")
    require(ds.num_episodes == report["output_episodes"] == len(result.meta), "episode count")
    require(len(ds) == report["output_frames"] == result.info["total_frames"], "frame count")
    require(set(result.videos) == set(original.videos), "camera keys")
    scalar_keys = [k for k in original.schema.names if k not in BASE]
    actual = iter(result.episodes(None))
    total = checked = images = episodes = 0
    peak_mae = 0.0
    ends = {}
    with (
        (output / "frames.jsonl").open(encoding="utf-8") as manifest,
        (output / "windows.jsonl").open(encoding="utf-8") as segments,
    ):
        for src_ep in scan(original, adapter, audit, True, True):
            require(not audit["severity"]["ERROR"], "invalid source")
            src_table = src_ep.rows
            expected_windows = windows(src_ep, report["pre"], report["post"])
            for expected_window in expected_windows:
                w = json.loads(next(segments, "null"))
                require(
                    w
                    == dict(
                        output_episode=episodes,
                        output_from=total,
                        clock=src_ep.clock,
                        source_ranges=src_ep.meta.get("intervention_ranges"),
                        **asdict(expected_window),
                    ),
                    "window provenance",
                )
                a, b = w["start"], w["stop"]
                out_id, rows = next(actual, (None, None))
                require(episodes == out_id == w["output_episode"], "episode order")
                require(len(rows) == b - a == result.meta[out_id]["length"], "window length")
                require(
                    result.meta[out_id]["dataset_from_index"] == total == w["output_from"],
                    "episode start",
                )
                require(
                    result.meta[out_id]["dataset_to_index"] == total + len(rows), "episode stop"
                )
                out_ep = analyze(result, adapter, out_id, rows)
                check_episode_stats(result, rows, out_ep.meta)
                require(
                    set(out_ep.meta["tasks"])
                    == {result.tasks[i] for i in rows["task_index"].to_pylist()},
                    "episode tasks",
                )
                require(
                    not any(x.severity == "ERROR" for x in check_video(result, out_ep, True, ends)),
                    "camera metadata",
                )
                left = w["human_start"] - a
                right = w["human_stop"] - a
                representatives = {0, left, right - 1, len(rows) - 1}
                expected = src_table.slice(a, b - a)
                for key in scalar_keys:
                    require(
                        rows[key].to_pylist()
                        == [
                            v[0]
                            if isinstance(v, list)
                            and len(v) == 1
                            and original.features[key]["shape"] == [1]
                            else v
                            for v in expected[key].to_pylist()
                        ],
                        f"{key} values in episode {out_id}",
                    )
                samples = {}
                for j, row in enumerate(rows.select(list(BASE)).to_pylist()):
                    mapping = json.loads(next(manifest, "null"))
                    require(
                        isinstance(mapping, dict) and type(mapping.get("correction")) is bool,
                        "frame record",
                    )
                    require(
                        (
                            mapping["output_index"],
                            mapping["output_episode"],
                            mapping["output_frame"],
                        )
                        == (total + j, out_id, j),
                        "frame mapping",
                    )
                    require(
                        mapping["source"]
                        == {k: expected[k][j].as_py() for k in BASE if k in expected.column_names},
                        "source coordinates",
                    )
                    require(mapping["labels"] == src_ep.labels[a + j], "raw labels")
                    require(
                        mapping["authority"] == src_ep.controls[a + j]
                        and src_ep.controls[a + j] != Control.UNKNOWN,
                        "authority",
                    )
                    require(
                        (left <= j < right)
                        == mapping["correction"]
                        == (src_ep.controls[a + j] == Control.HUMAN),
                        "mask",
                    )
                    require(
                        (row["index"], row["episode_index"], row["frame_index"])
                        == (total + j, out_id, j),
                        "indices",
                    )
                    require(abs(row["timestamp"] - j / result.fps) < 1e-4, "local clock")
                    task = original.tasks[expected["task_index"][j].as_py()]
                    require(result.tasks[row["task_index"]] == task, "task label")
                    if j in representatives:
                        sample = ds[total + j]
                        require(
                            sample["task"] == task
                            and int(sample["frame_index"]) == j
                            and int(sample["episode_index"]) == out_id,
                            "reader indices/task",
                        )
                        for k in scalar_keys:
                            x = expected[k][j].as_py()
                            if isinstance(x, str):
                                require(sample[k] == x, f"reader {k}")
                            else:
                                np.testing.assert_allclose(
                                    np.asarray(sample[k]).reshape(-1),
                                    np.asarray(x).reshape(-1),
                                    rtol=1e-6,
                                    atol=1e-7,
                                )
                        samples[j] = sample
                        checked += 1
                for key in original.videos:
                    with (
                        closing(decode(original, src_ep, key, a, b)) as before,
                        closing(decode(result, out_ep, key, 0, b - a)) as after,
                    ):
                        for j, (x, y) in enumerate(zip(before, after, strict=True)):
                            mae = image_error(x, y, f"{key} episode {out_id} frame {j}")
                            peak_mae = max(peak_mae, mae)
                            images += 1
                            if j in samples:
                                tensor = samples[j][key].numpy().transpose(1, 2, 0)
                                if tensor.dtype != np.uint8:
                                    tensor = tensor * 255
                                require(
                                    np.abs(tensor.astype(float) - y).mean() < 0.1,
                                    "reader video alignment",
                                )
                total += len(rows)
                episodes += 1
        require(
            next(manifest, None) is None
            and next(actual, None) is None
            and next(segments, None) is None,
            "trailing rows",
        )
    require(
        not audit["severity"]["ERROR"]
        and all(report[k] == audit[k] for k in ("frames", "episodes", "authority", "segments")),
        "source totals",
    )
    for end, count in ends.values():
        require(count == round(end * result.fps), "video coverage")
    check_aggregate(result, total)
    require(total == len(ds) and episodes == ds.num_episodes, "source coverage")
    batch = next(iter(DataLoader(ds, batch_size=min(2, total), num_workers=0)))
    require(len(batch["frame_index"]) == min(2, total), "DataLoader")
    return dict(
        episodes=episodes,
        frames=total,
        reader_samples=checked,
        camera_frames=images,
        worst_frame_mean_abs_rgb=round(peak_mae, 4),
        batch_size=len(batch["frame_index"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.dataset, args.export)))
