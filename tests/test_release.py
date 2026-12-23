import json

import pyarrow.parquet as pq
import pytest
from conftest import dataset_factory

from chunkbias.cli import main
from chunkbias.pipeline import run


def test_missing_lower_offset(tmp_path):
    root = dataset_factory(tmp_path)([True], meta={0: {"dataset_to_index": 4}})
    path = root / "meta/episodes/chunk-000/file-000.parquet"
    rows = pq.read_table(path).drop(["dataset_from_index"])
    pq.write_table(rows, path)
    assert any(i["code"] == "episode.offsets" for i in run(root)["issues"])


def test_invalid_video_chunk_size(tmp_path):
    root = dataset_factory(tmp_path)([True])
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info.update(codebase_version="v2.1", chunks_size=0, video_path="videos/cam.mp4")
    info["features"]["cam"] = {"dtype": "video", "shape": [16, 16, 3]}
    path.write_text(json.dumps(info))
    assert any(
        i["code"] == "video.alignment" and i["severity"] == "ERROR" for i in run(root)["issues"]
    )


def test_invalid_sidecar_object(tmp_path, capsys):
    (tmp_path / "manifest.json").write_text("[]")
    assert main(["exposure", str(tmp_path), "--json"]) == 2
    assert "manifest" in json.loads(capsys.readouterr().out)["error"]


def test_blank_identity(tmp_path):
    root = dataset_factory(tmp_path)([True])
    (root / "source.json").write_text('{"dataset":" "}')
    with pytest.raises(ValueError, match="identity"):
        run(root, output=tmp_path / "out")
