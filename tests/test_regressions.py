import json

import pytest
from conftest import jsonl

from chunkbias.pipeline import run


def test_confirmed_ranges_cannot_replace_unknown(make):
    root = make(
        [True, None, False], meta={0: {"intervention_ranges": [dict(start_frame=0, end_frame=0)]}}
    )
    assert "ranges.conflict" in {i["code"] for i in run(root, ranges=True)["issues"]}


def test_boundary_exactly_meets_request(make, tmp_path):
    root = make([False, True, False])
    run(root, pre=0.1, post=0.1, output=tmp_path / "out")
    assert jsonl(tmp_path / "out/windows.jsonl")[0]["labels"] == ["full_context"]


def test_all_policy_produces_empty_manifest(make, tmp_path):
    root = make([False, False])
    report = run(root, output=tmp_path / "out")
    assert report["output_episodes"] == 0
    assert jsonl(tmp_path / "out/frames.jsonl") == []


def test_pure_corrections_and_no_context_requested(make, tmp_path):
    root = make([True], [True, True], [False, True, False])
    run(root, pre=0, post=0, output=tmp_path / "out")
    segments = jsonl(tmp_path / "out/windows.jsonl")
    assert [w["stop"] - w["start"] for w in segments] == [1, 2, 1]
    assert "correction_only" in segments[0]["labels"]


def test_same_camera_overlapping_reference(make):
    video = {
        "videos/cam/from_timestamp": 0.0,
        "videos/cam/to_timestamp": 0.1,
        "videos/cam/chunk_index": 0,
        "videos/cam/file_index": 0,
    }
    root = make([True], [True], meta={0: video, 1: video})
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info.update(video_path="videos/{video_key}/chunk-{chunk_index}/file-{file_index}.mp4")
    info["features"]["cam"] = dict(dtype="video", shape=[8, 8, 3])
    path.write_text(json.dumps(info))
    report = run(root)
    assert any(i["code"] == "video.alignment" and i["episode"] == 1 for i in report["issues"])


def test_global_index_is_never_an_implicit_control_id(make):
    root = make([True], drop=["intervention"], columns={"intervention_segment_index": [0]})
    with pytest.raises(ValueError, match="authority"):
        run(root)
    with pytest.raises(ValueError, match="binary"):
        run(root, flag="intervention_segment_index")


def test_mislabeled_numeric_flag_is_unknown(make, tmp_path):
    root = make([False] * 3, drop=["intervention"], columns={"operator": [1.0, 9.0, 0.0]})
    result = run(root, flag="operator", output=tmp_path / "out")
    assert result["output_frames"] == 1
    assert result["authority"]["UNKNOWN"] == 1
