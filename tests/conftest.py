import hashlib
import itertools
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest


@pytest.fixture
def make(tmp_path):
    return dataset_factory(tmp_path)


def dataset_factory(tmp_path):
    paths = itertools.count()

    def dataset(*episodes, fps=10, columns=None, drop=(), split=None, meta=None, totals=None):
        root = tmp_path / str(next(paths))
        (root / "meta").mkdir(parents=True)
        (root / "data/chunk-000").mkdir(parents=True)
        n = sum(map(len, episodes))
        ids = [i for i, e in enumerate(episodes) for _ in e]
        frame = [i for e in episodes for i in range(len(e))]
        fields = {
            "episode_index": ids,
            "frame_index": frame,
            "index": list(range(n)),
            "timestamp": [i / fps for i in frame],
            "task_index": [0] * n,
            "intervention": pa.array([x for e in episodes for x in e], type=pa.bool_()),
            "observation.state": [[float(i), float(-i)] for i in range(n)],
            "action": [[float(i + 1), 2.0] for i in range(n)],
        }
        fields.update(columns or {})
        t = pa.table({k: v for k, v in fields.items() if k not in drop})
        for j, part in enumerate([t] if split is None else [t.slice(0, split), t.slice(split)]):
            pq.write_table(part, root / f"data/chunk-000/file-{j:03}.parquet", row_group_size=2)
        features = {
            k: dict(dtype=dtype, shape=[dim], names=None)
            for k, dtype, dim in [
                ("observation.state", "float32", 2),
                ("action", "float32", 2),
                ("intervention", "bool", 1),
            ]
            if k not in drop
        }
        info = dict(
            codebase_version="v3.0",
            total_episodes=len(episodes),
            total_frames=n,
            fps=fps,
            features=features,
        )
        info.update(totals or {})
        (root / "meta/info.json").write_text(json.dumps(info))
        (root / "meta/episodes/chunk-000").mkdir(parents=True)
        rows = []
        for i, e in enumerate(episodes):
            at = sum(len(s) for s in episodes[:i])
            row = dict(
                episode_index=i,
                length=len(e),
                dataset_from_index=at,
                dataset_to_index=at + len(e),
                tasks=["test"],
            )
            row.update((meta or {}).get(i, {}))
            rows.append(row)
        pq.write_table(
            pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet"
        )
        pq.write_table(pa.table({"task": ["test"], "task_index": [0]}), root / "meta/tasks.parquet")
        return root

    return dataset


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def digests(root):
    return {
        p.relative_to(root): hashlib.sha256(p.read_bytes()).digest()
        for p in root.rglob("*")
        if p.is_file()
    }
