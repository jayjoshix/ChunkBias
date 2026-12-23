import json

import pytest
from conftest import digests, jsonl

from chunkbias.cli import main
from chunkbias.pipeline import run


def codes(report):
    return {i["code"] for i in report["issues"]}


def test_shards_episodes_provenance_and_determinism(make, tmp_path):
    root = make([False, True, True], [True, False, None, True], split=2)
    before = digests(root)
    out = tmp_path / "output"
    result = run(root, output=out)
    assert (result["segments"], result["frames"], result["output_frames"]) == (3, 7, 6)
    assert result["authority"] == {"UNKNOWN": 1, "HUMAN": 4, "POLICY": 2}
    frames = jsonl(out / "frames.jsonl")
    assert [f["source"]["index"] for f in frames] == [0, 1, 2, 3, 4, 6]
    assert all(f["correction"] == f["labels"]["intervention"] for f in frames)
    assert [f["output_index"] for f in frames] == list(range(6))
    assert [w["episode"] for w in jsonl(out / "windows.jsonl")] == [0, 1, 1]
    assert result == run(root, output=tmp_path / "other")
    assert digests(root) == before
    assert digests(tmp_path / "other") == digests(out)


@pytest.mark.parametrize(
    ("columns", "code"),
    [
        ({"frame_index": [0, 0, 1]}, "frame.sequence"),
        ({"frame_index": [0, None, 2]}, "frame.sequence"),
        ({"frame_index": [0, 2, 3]}, "frame.sequence"),
        ({"timestamp": [0.0, 0.2, 0.1]}, "timestamp.order"),
        ({"timestamp": [0.0, 0.0, 0.1]}, "timestamp.order"),
        ({"timestamp": [0.0, float("nan"), 0.1]}, "timestamp.invalid"),
        ({"index": [2, 3, 4]}, "index.boundary"),
        ({"task_index": [0, 1, 0]}, "task.reference"),
        ({"episode_index": [0, 1, 0]}, "episode.order"),
        ({"control_source": ["human", "human", "policy"]}, "control.conflict"),
    ],
)
def test_fail_closed(make, tmp_path, columns, code):
    root = make([False, True, False], columns=columns)
    out = tmp_path / "out"
    report = run(root, output=out)
    assert code in codes(report)
    assert report["severity"]["ERROR"] > 0
    assert not out.exists()
    assert all(i["action"] and i["explanation"] for i in report["issues"])


def test_source_ids_are_not_control(make, tmp_path):
    root = make(
        [True, False, True, True],
        columns={
            "intervention_segment_index": [0, -1, 0, 7],
            "control_source": ["intervention", "policy", "intervention", "intervention"],
        },
    )
    report = run(root, output=tmp_path / "out")
    assert "segment.source_id" in codes(report)
    assert report["segments"] == 2 and not report["severity"]["ERROR"]
    assert jsonl(tmp_path / "out/frames.jsonl")[-1]["labels"]["intervention_segment_index"] == 7


def test_fps_fallback_preserves_missing_time(make, tmp_path):
    root = make([False, False, True, False], drop=["timestamp"])
    report = run(root, pre=0.1, output=tmp_path / "out")
    assert "timestamp.fallback" in codes(report)
    assert report["output_frames"] == 3
    assert "timestamp" not in jsonl(tmp_path / "out/frames.jsonl")[0]["source"]


def test_timestamp_gap_and_null_barrier(make, tmp_path):
    root = make([False, True, True, False], columns={"timestamp": [0.0, 0.1, 1.0, 1.1]})
    result = run(root, output=tmp_path / "out")
    assert "timestamp.gap" in codes(result)
    assert [(w["start"], w["stop"]) for w in jsonl(tmp_path / "out/windows.jsonl")] == [
        (0, 2),
        (2, 4),
    ]
    root = make([False, True, True], columns={"timestamp": [0.0, None, 0.2]})
    assert run(root)["segments"] == 2


def test_inclusive_ranges_and_adjacent_spans(make):
    intervals = [dict(start_frame=0, end_frame=0), dict(start_frame=1, end_frame=1)]
    root = make([False] * 3, drop=["intervention"], meta={0: {"intervention_ranges": intervals}})
    with pytest.raises(ValueError, match="authority"):
        run(root)
    result = run(root, ranges=True)
    assert result["segments"] == 1
    assert "ranges.adjacent" in codes(result)


@pytest.mark.parametrize(
    ("meta", "code"),
    [
        ({"intervention_frames": 0}, "episode.summary"),
        ({"length": 2}, "episode.length"),
        ({"dataset_to_index": 5}, "episode.offsets"),
        ({"intervention_ranges": []}, "ranges.conflict"),
        ({"intervention_ranges": [dict(start_frame=0, end_frame=5)]}, "ranges.invalid"),
    ],
)
def test_bad_metadata(make, meta, code):
    assert code in codes(run(make([True], meta={0: meta})))


def test_fail_after_partial_output(make, tmp_path):
    root = make([True], totals={"total_frames": 2})
    assert "dataset.frames" in codes(run(root, output=tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_explicit_flag_and_control_source(make):
    source = make(
        [False] * 3,
        drop=["intervention"],
        columns={"control_source": ["policy", "remote", "human"]},
    )
    assert run(source)["authority"] == {"POLICY": 1, "UNKNOWN": 1, "HUMAN": 1}
    source = make([False] * 3, drop=["intervention"], columns={"is_intervention": [0.0, 1.0, None]})
    with pytest.raises(ValueError, match="--flag"):
        run(source)
    assert run(source, flag="is_intervention")["authority"]["HUMAN"] == 1
    ambiguous = make([False], columns={"is_intervention": [True]})
    with pytest.raises(ValueError, match="Multiple"):
        run(ambiguous)


def test_no_overwrite_or_nesting(make, tmp_path):
    root = make([True])
    for path in [root, root / "new", tmp_path]:
        with pytest.raises(ValueError, match="outside"):
            run(root, output=path)
    for bad in [-1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            run(root, pre=bad)


def test_missing_video(make, tmp_path):
    root = make([True])
    info = root / "meta/info.json"
    desc = json.loads(info.read_text())
    desc.update(codebase_version="v2.1", video_path="videos/{video_key}/{episode_index}.mp4")
    desc["features"]["cam"] = {"dtype": "video", "shape": [8, 8, 3]}
    info.write_text(json.dumps(desc))
    assert "video.unavailable" in codes(run(root))
    assert run(root, check_videos=True, output=tmp_path / "out")["severity"]["ERROR"] == 1
    assert not (tmp_path / "out").exists()


def test_cli(make, capsys, tmp_path):
    root = make([True])
    for command in ["inspect", "validate", "extract"]:
        extra = ["--output", str(tmp_path / "out")] if command == "extract" else []
        assert main([command, str(root), "--json", *extra]) == 0
        assert json.loads(capsys.readouterr().out)["segments"] == 1
    assert main(["validate", str(make([True], meta={0: {"length": 4}}))]) == 1
    assert main(["inspect", str(root), "--flag", "missing"]) == 2


@pytest.mark.export
def test_official_round_trip(make, tmp_path):
    pytest.importorskip("lerobot")
    from chunkbias.verify import verify

    root = make([False, True, True, False], [True, True, True])
    path = tmp_path / "out"
    run(root, output=path, lerobot=True)
    assert verify(root, path)["frames"] == 7
