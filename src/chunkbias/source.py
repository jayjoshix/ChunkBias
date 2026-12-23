"""Project control columns and keep only the current episode's frame data."""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def metadata_rows(root: Path, include_stats: bool = False) -> Iterator[dict]:
    path = root / "meta/episodes.jsonl"
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    else:
        for file in sorted((root / "meta/episodes").rglob("*.parquet")):
            obj = pq.ParquetFile(file)
            keys = [
                k for k in obj.schema_arrow.names if include_stats or not k.startswith("stats/")
            ]
            for batch in obj.iter_batches(columns=keys, batch_size=512):
                yield from batch.to_pylist()


def tasks(root: Path) -> dict[int, str]:
    path = root / "meta/tasks.jsonl"
    if path.exists():
        entries = map(json.loads, path.read_text(encoding="utf-8").splitlines())
    elif (root / "meta/tasks.parquet").exists():
        entries = pq.ParquetFile(root / "meta/tasks.parquet").read().to_pylist()
    else:
        return {}
    result = {}
    for row in entries:
        name = row.get("task", row.get("__index_level_0__"))
        if (
            not isinstance(name, str)
            or type(row["task_index"]) is not int
            or row["task_index"] < 0
            or row["task_index"] in result
        ):
            raise ValueError("Invalid or duplicated task in meta/tasks")
        result[row["task_index"]] = name
    return result


class Source:
    def __init__(self, root: Path, *, include_stats: bool = False):
        self.root = root.resolve()
        self.info = json.loads((self.root / "meta/info.json").read_text(encoding="utf-8"))
        if not isinstance(self.info, dict) or self.info.get("codebase_version") not in (
            "v2.1",
            "v3.0",
        ):
            raise ValueError("Expected LeRobot v2.1 or v3.0 in meta/info.json")
        self.fps = self.info.get("fps")
        if type(self.fps) not in (int, float) or not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("A positive, finite fps is required")
        self.files = sorted((self.root / "data").rglob("*.parquet"))
        if not self.files:
            raise ValueError("No data/*.parquet shards. Select a task directory")
        self.schema = pq.read_schema(self.files[0])
        for key in ["episode_index", "frame_index"]:
            if key not in self.schema.names or not pa.types.is_integer(self.schema.field(key).type):
                raise ValueError(f"Require integer column {key}")
        self.features = self.info["features"]
        if not isinstance(self.features, dict) or not all(
            isinstance(f, dict) for f in self.features.values()
        ):
            raise ValueError("Expected feature definitions in meta/info.json")
        self.videos = [k for k, f in self.features.items() if f["dtype"] == "video"]
        self.tasks = tasks(self.root)
        self.meta = {}
        self.duplicates = set()
        for row in metadata_rows(self.root, include_stats):
            i = row["episode_index"]
            if type(i) is not int or i < 0:
                raise ValueError("Expected nonnegative integer episode_index in metadata")
            if i in self.meta:
                self.duplicates.add(i)
            self.meta[i] = row
        origin = self.root / "source.json"
        self.origin = (
            json.loads(origin.read_text(encoding="utf-8"))
            if origin.exists()
            else {"dataset": str(self.root), "revision": None, "partial": False}
        )
        if (
            not isinstance(self.origin, dict)
            or not isinstance(self.origin.get("dataset"), str)
            or not self.origin["dataset"].strip()
            or not isinstance(self.origin.get("folder", ""), str)
            or (
                self.origin.get("revision") is not None
                and not isinstance(self.origin["revision"], str)
            )
            or type(self.origin.get("partial", False)) is not bool
        ):
            raise ValueError("Invalid dataset identity or partial marker in source.json")

    def episodes(self, columns: list[str] | None) -> Iterator[tuple[int, pa.Table]]:
        """Shards must be in recording order. Do not sort or repair rows."""
        parts = []
        current = None
        for file in self.files:
            reader = pq.ParquetFile(file)
            if not reader.schema_arrow.equals(self.schema, check_metadata=False):
                raise ValueError(f"Schema changed at {file.name}. Split incompatible shards")
            for batch in reader.iter_batches(batch_size=8192, columns=columns):
                ids = batch.column("episode_index")
                if ids.null_count:
                    raise ValueError(f"Null episode_index in {file.name}")
                ids = ids.to_numpy()
                edges = np.flatnonzero(ids[1:] != ids[:-1]) + 1
                for start, stop in zip([0, *edges], [*edges, len(ids)], strict=True):
                    if not len(ids):
                        continue
                    number = int(ids[start])
                    if current is not None and current != number:
                        yield current, pa.Table.from_batches(parts)
                        parts = []
                    current = number
                    parts.append(batch.slice(int(start), int(stop - start)))
        if parts:
            yield current, pa.Table.from_batches(parts)

    def video(self, number: int, key: str) -> tuple[Path, float, float | None]:
        m = self.meta.get(number, {})
        if not isinstance(self.info.get("video_path"), str):
            raise ValueError("Expected a video_path template")
        if self.info["codebase_version"] == "v2.1":
            chunk_size = self.info.get("chunks_size", 1000)
            if type(chunk_size) is not int or chunk_size <= 0:
                raise ValueError("Expected a positive integer chunks_size")
            rel = self.info["video_path"].format(
                video_key=key,
                episode_index=number,
                episode_chunk=number // chunk_size,
            )
            offset, end = 0.0, None
        else:
            prefix = "videos/" + key + "/"
            rel = self.info["video_path"].format(
                video_key=key,
                chunk_index=m[prefix + "chunk_index"],
                file_index=m[prefix + "file_index"],
            )
            offset, end = m[prefix + "from_timestamp"], m[prefix + "to_timestamp"]
            if type(offset) not in (float, int) or type(end) not in (float, int):
                raise ValueError("Missing or invalid camera offsets")
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root / "videos"):
            raise ValueError("Camera path must stay under the dataset videos directory")
        return path, offset, end
