"""Only reads local samples obtained with examples/fetch.py."""

import json
from itertools import groupby
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from conftest import digests, jsonl
from reference import H, P, reference

from chunkbias.pipeline import run

pytestmark = pytest.mark.real


@pytest.mark.parametrize("name", ["pick", "boden", "tissue", "toys"])
def test_raw_authority_and_ranges(tmp_path, name):
    path = Path("samples") / name
    fps = json.loads((path / "meta/info.json").read_text())["fps"]
    publisher = path / "meta/episodes.jsonl"
    meta = {r["episode_index"]: r for r in jsonl(publisher)} if publisher.exists() else {}
    raw = [
        row
        for file in sorted((path / "data").rglob("*.parquet"))
        for row in pq.read_table(file).to_pylist()
    ]
    expected = []
    mismatches = 0
    for number, grouped in groupby(raw, key=lambda r: r["episode_index"]):
        rows = list(grouped)
        if name == "pick":
            flags = [r["human_intervention"] for r in rows]
            assert flags == [r["action"] != r["policy_action"] for r in rows]
        elif name == "toys":
            assert {r["is_intervention"] for r in rows} <= {0.0, 1.0}
            flags = [r["is_intervention"] == 1 for r in rows]
        else:
            flags = [r["intervention"] for r in rows]
            assert [r["control_source"] for r in rows] == [
                "intervention" if f else "policy" for f in flags
            ]
        cuts = list(
            reference([H if f else P for f in flags], [r["timestamp"] for r in rows], fps, 2, 3)
        )
        if name == "toys":
            assert all(b == len(rows) for _, _, b, _ in cuts)
        if meta:
            assert [(a, b - 1) for _, a, b, _ in cuts] == [
                (r["start_frame"], r["end_frame"]) for r in meta[number]["intervention_ranges"]
            ]
            ids = [-1] * len(rows)
            for idx, (_, a, b, _) in enumerate(cuts):
                ids[a:b] = [idx] * (b - a)
            mismatches += sum(
                row["intervention_segment_index"] != ids[i] for i, row in enumerate(rows)
            )
            if name == "tissue" and number == 28:
                assert [
                    (r["frame_index"], r["intervention"], r["intervention_segment_index"])
                    for r in rows[79:82]
                ] == [(79, True, 0), (80, False, -1), (81, True, 0)]
                assert [(a, b) for _, a, b, _ in cuts] == [(79, 80), (81, 98), (251, 317)]
        expected.extend((number, *cut) for cut in cuts)
    assert mismatches == (1020 if name == "tissue" else 0)
    out = tmp_path / "out"
    run(path, flag="is_intervention" if name == "toys" else None, output=out)
    assert [
        (w["episode"], w["start"], w["human_start"], w["human_stop"], w["stop"])
        for w in jsonl(out / "windows.jsonl")
    ] == expected


@pytest.mark.parametrize(
    ("name", "flag", "episodes", "frames", "human", "runs", "exported"),
    [
        ("pick", None, 5, 1863, 756, 6, 1206),
        ("boden", None, 12, 17111, 5292, 39, 7838),
        ("toys", "is_intervention", 18, 5133, 1607, 13, 2387),
        ("tissue", None, 10, 8585, 1116, 27, 2411),
    ],
)
def test_real_manifest(tmp_path, name, flag, episodes, frames, human, runs, exported):
    path = Path("samples") / name
    before = digests(path)
    out = tmp_path / "out"
    result = run(path, flag=flag, output=out)
    assert not result["severity"]["ERROR"]
    assert (
        result["episodes"],
        result["frames"],
        result["authority"]["HUMAN"],
        result["segments"],
        result["output_frames"],
    ) == (episodes, frames, human, runs, exported)
    assert sum(f["correction"] for f in jsonl(out / "frames.jsonl")) == human
    assert digests(path) == before
    if name == "tissue":
        first, second, *_ = jsonl(out / "windows.jsonl")
        assert (first["start"], first["stop"], second["start"], second["stop"]) == (49, 81, 80, 143)
        assert first["labels"] == ["interrupted_handback"]
        assert result["severity"]["WARNING"] == 10
        assert any(
            i["code"] == "segment.source_id" and i["frames"][0] == 81 for i in result["issues"]
        )
    if name == "toys":
        assert result["severity"]["INFO"] == 31
    if name == "pick":
        assert (
            json.loads((out / "manifest.json").read_text())["source"]["revision"]
            == "13597dfe3c74002913e1ce2096569e309be25852"
        )


def check_linear_video(source, output, flag):
    """The two pinned video samples have one MP4 per camera and monotone source cuts."""
    import av

    fps = 15
    raw = pq.read_table(
        source / "data", columns=["episode_index", "index", "timestamp", flag]
    ).to_pylist()
    positions = []
    base = 0
    for _, group in groupby(raw, key=lambda row: row["episode_index"]):
        rows = list(group)
        for start, _, _, stop in reference(
            [H if row[flag] else P for row in rows], [row["timestamp"] for row in rows], fps, 2, 3
        ):
            positions.extend(range(base + start, base + stop))
        base += len(rows)
    assert positions == sorted(positions)
    assert [row["source"]["index"] for row in jsonl(output / "frames.jsonl")] == [
        raw[i]["index"] for i in positions
    ]
    for src in (source / "videos").rglob("*.mp4"):
        key = next(part for part in src.parts if part.startswith("observation.images."))
        (dest,) = (output / "videos" / key).rglob("*.mp4")
        with av.open(str(src)) as original, av.open(str(dest)) as result:
            frames = original.decode(video=0)
            consumed = 0
            for j, (i, after) in enumerate(zip(positions, result.decode(video=0), strict=True)):
                # For a repeated policy row reuse the previous decoded picture.
                while consumed <= i:
                    before = next(frames)
                    consumed += 1
                assert before.time == pytest.approx(i / fps, abs=1e-5)
                assert after.time == pytest.approx(j / fps, abs=1e-5)
                x = before.to_ndarray(format="rgb24").astype(np.int16)
                y = after.to_ndarray(format="rgb24")
                assert np.abs(x - y).mean() < 12
            assert consumed + sum(1 for _ in frames) == len(raw)


@pytest.mark.export
@pytest.mark.parametrize(
    ("name", "episodes", "frames", "images"), [("pick", 6, 1206, 2412), ("takeover", 3, 236, 708)]
)
def test_camera_roundtrip(tmp_path, name, episodes, frames, images):
    from chunkbias.verify import verify

    path = Path("samples") / name
    before = digests(path)
    out = tmp_path / "result"
    result = run(path, output=out, lerobot=True)
    assert not result["severity"]["ERROR"]
    moved = out.rename(tmp_path / "relocated")
    checks = verify(path, moved)
    assert (checks["episodes"], checks["frames"], checks["camera_frames"]) == (
        episodes,
        frames,
        images,
    )
    assert checks["batch_size"] == 2
    check_linear_video(path, moved, "human_intervention" if name == "pick" else "intervention")
    assert digests(path) == before
