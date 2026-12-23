import errno
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import digests, jsonl

from chunkbias.cli import main
from chunkbias.pipeline import run
from chunkbias.verify import verify


def test_split_leakage(make, tmp_path):
    src = make([False, True, False, True, False], [True])
    out = tmp_path / "out"
    report = run(src, output=out)
    groups = [set() for _ in range(3)]
    for row in jsonl(out / "frames.jsonl"):
        original = row["source"]
        groups[row["output_episode"]].add((original["episode_index"], original["frame_index"]))
        assert report["tasks"][str(original["task_index"])] == "test"
    assert groups[0] & groups[1] == {(0, 2)}
    assert not (groups[0] | groups[1]) & groups[2]


def test_explicit_flag_disagreement(make):
    src = make([True, False], columns={"is_intervention": [0, 0]})
    report = run(src, flag="is_intervention")
    assert report["authority"] == {"POLICY": 2}
    assert any(
        x["code"] == "control.alternate_flag" and x["frames"] == [0] for x in report["issues"]
    )


@pytest.mark.parametrize("bad", ["[]", "{", "null", '{"codebase_version":"v99"}'])
def test_invalid_metadata_and_path(make, tmp_path, capsys, bad):
    src = make([True])
    (src / "meta/info.json").write_text(bad)
    for path in [src, tmp_path / "missing"]:
        assert main(["inspect", str(path), "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("failure", [KeyboardInterrupt, OSError])
def test_interruption_and_disk_full(make, tmp_path, monkeypatch, failure):
    root = make([True])
    before = digests(root)
    out = tmp_path / "out"
    write = Path.write_text

    def fail(self, *args, **kwargs):
        if self.name == "manifest.json":
            raise failure(errno.ENOSPC, "simulated full disk")
        return write(self, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", fail)
        with pytest.raises(failure):
            run(root, output=out)
    assert list(tmp_path.iterdir()) == [root]
    assert digests(root) == before
    assert run(root, output=out)["output_frames"] == 1


@pytest.mark.export
def test_training_chunks_and_padding(make, tmp_path):
    pytest.importorskip("lerobot")
    from examples.masked_actions import chunk_batch

    root = make([False, True, False], [True, True])
    out = tmp_path / "out"
    run(root, output=out, lerobot=True)
    batch, mask = chunk_batch(out, horizon=3)
    assert "correction" not in batch
    assert batch["intervention"].reshape(-1).tolist() == [False, True, False, True, True]
    assert batch["action"][1, :, 0].tolist() == [2.0, 3.0, 3.0]
    assert batch["action_is_pad"][1].tolist() == [False, False, True]
    assert mask.tolist() == [
        [False, True, False],
        [True, False, False],
        [False, False, False],
        [True, True, False],
        [True, False, False],
    ]
    assert batch["action"][mask][:, 0].tolist() == [2.0, 2.0, 4.0, 5.0, 5.0]
    assert batch["action"][mask].abs().mean().isfinite()


@pytest.mark.export
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_metadata_batches(make, tmp_path, reverse):
    pytest.importorskip("lerobot")
    lengths = [1] * 10 + [3] if not reverse else [3] * 10 + [1]
    src = make(*[[True] * n for n in lengths])
    out = tmp_path / "out"
    run(src, output=out, lerobot=True)
    assert verify(src, out)["frames"] == sum(lengths)


@pytest.mark.export
def test_capture_time_and_tampered_metadata(make, tmp_path):
    pytest.importorskip("lerobot")
    times = np.array([1.78e9 + i / 15 for i in range(8)])
    src = make([True] * 3, [True] * 5, columns={"capture_time": times})
    path = src / "meta/info.json"
    info = json.loads(path.read_text())
    info["features"]["capture_time"] = dict(dtype="float64", shape=[1], names=None)
    path.write_text(json.dumps(info))
    out = tmp_path / "out"
    run(src, output=out, lerobot=True)
    verify(src, out)
    ep = pq.read_table(out / "meta/episodes").to_pylist()
    assert ep[0]["stats/capture_time/std"] == pytest.approx([times[:3].std()])
    stats_path = out / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    assert stats["capture_time"]["std"] == pytest.approx([times.std()], abs=1e-6)
    path = out / "windows.jsonl"
    text = path.read_text()
    path.write_text(text + '{"episode":99}\n')
    with pytest.raises(ValueError, match="trailing"):
        verify(src, out)
    path.write_text(text)
    stats["action"]["mean"][0] = 777
    stats_path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="aggregate mean"):
        verify(src, out)


@pytest.mark.export
def test_ranges_only_and_singleton_flag(make, tmp_path):
    pytest.importorskip("lerobot")
    ranges = [dict(start_frame=1, end_frame=1)]
    src = make([False] * 3, drop=["intervention"], meta={0: {"intervention_ranges": ranges}})
    out = tmp_path / "ranges"
    run(src, output=out, lerobot=True, ranges=True)
    assert verify(src, out)["frames"] == 3
    assert [r["correction"] for r in jsonl(out / "frames.jsonl")] == [False, True, False]
    src = make([False, True], columns={"intervention": [[False], [True]]})
    out = tmp_path / "flag"
    run(src, output=out, lerobot=True, flag="intervention")
    assert verify(src, out)["frames"] == 2


@pytest.mark.export
def test_large_integer_rounding_is_not_lossless(make, tmp_path):
    pytest.importorskip("lerobot")
    src = make([True], columns={"action": [[2**53 + 1, 0]]})
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Lossy numeric"):
        run(src, output=out, lerobot=True)
    assert not out.exists()


@pytest.mark.export
def test_reindexed_tasks_and_data_file(make, tmp_path):
    pytest.importorskip("lerobot")
    src = make(
        [False, True, False],
        [True],
        columns={"task_index": [9, 9, 3, 3]},
        meta={0: {"tasks": ["place", "pick"]}, 1: {"tasks": ["pick"]}},
    )
    pq.write_table(
        pa.table({"task_index": [3, 9], "task": ["pick", "place"]}), src / "meta/tasks.parquet"
    )
    out = tmp_path / "out"
    report = run(src, output=out, lerobot=True)
    assert report["tasks"] == {"3": "pick", "9": "place"}
    assert verify(src, out)["frames"] == 4
    tasks = {
        r["task_index"]: r["task"] for r in pq.read_table(out / "meta/tasks.parquet").to_pylist()
    }
    assert set(tasks) == {0, 1}
    assert [tasks[r["task_index"]] for r in pq.read_table(out / "data").to_pylist()] == [
        "place",
        "place",
        "pick",
        "pick",
    ]
    (file,) = (out / "meta/episodes").rglob("*.parquet")
    table = pq.read_table(file)
    rows = table.to_pylist()
    rows[0]["data/file_index"] = 10
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), file)
    with pytest.raises(ValueError, match="data shard"):
        verify(src, out)


@pytest.mark.export
def test_final_metadata_flush_failure(make, tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    src = make(*[[True, True]] * 11)
    flush = LeRobotDatasetMetadata._flush_metadata_buffer

    def fail(self):
        if self._pq_writer is not None and self._metadata_buffer:
            raise OSError(errno.ENOSPC, "injected metadata flush")
        return flush(self)

    out = tmp_path / "out"
    with monkeypatch.context() as m:
        m.setattr(LeRobotDatasetMetadata, "_flush_metadata_buffer", fail)
        with pytest.raises(OSError, match="injected metadata flush"):
            run(src, output=out, lerobot=True)
    assert list(tmp_path.iterdir()) == [src]
    assert run(src, output=out, lerobot=True)["output_frames"] == 22
