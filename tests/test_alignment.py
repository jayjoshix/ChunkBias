"""Presentation-order oracle. No ChunkBias decoder, clock or window helpers."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from conftest import jsonl

from chunkbias.pipeline import run
from chunkbias.verify import verify

av = pytest.importorskip("av")
pytest.importorskip("lerobot")
pytestmark = pytest.mark.export

CAMERAS = ("observation.images.left", "observation.images.right")
HUMAN = ({0, 3, 4, 9}, {2, 3, 11})
# Two frames of context on each side. Frame 2 repeats, cuts at 7 touch.
CUTS = [(0, 0, 3), (0, 1, 7), (0, 7, 12), (1, 0, 6), (1, 9, 12)]
EXPECTED = [(e, i) for e, a, b in CUTS for i in range(a, b)]
SHAPE = (96, 160, 3)


def picture(camera, episode, frame):
    # Six 16-pixel tiles on a stationary ramp. Flipping one bit changes
    # under 2% of the image, well below the global mean-error guard.
    rgb = np.broadcast_to(np.arange(160, dtype=np.uint8)[None, :, None], SHAPE).copy()
    code = camera * 32 + episode * 16 + frame
    for bit in range(6):
        x = 16 + 16 * bit
        rgb[32:48, x : x + 16] = 235 if code & (1 << bit) else 16
    return rgb


def identity(rgb):
    cells = rgb[36:44, 20:116].reshape(8, 6, 16, 3)[:, :, :8]
    bits = cells.mean(axis=(0, 2, 3))
    assert np.all(abs(bits - 128) > 60)
    value = sum(1 << i for i, b in enumerate(bits) if b > 128)
    return (value >> 5, value >> 4 & 1, value & 15)


def encode(path, frames, fps, codec="libx264", timescale="90000"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w", options={"video_track_timescale": timescale}) as movie:
        stream = movie.add_stream(codec, rate=fps)
        stream.height, stream.width, _ = SHAPE
        stream.pix_fmt = "yuv420p"
        stream.gop_size = 6
        if codec == "libx264":
            stream.options = {"crf": "15", "x264-params": "bframes=2:b-adapt=0:scenecut=0"}
        else:
            stream.options = {"cpu-used": "8", "crf": "22"}
        for rgb in frames:
            movie.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        movie.mux(stream.encode())


def recording(make, fps=15, codec="libx264", shift=0):
    meta = {0: {}, 1: {}}
    for e in meta:
        for k in CAMERAS:
            prefix = f"videos/{k}/"
            start = e * 12
            meta[e].update(
                {
                    prefix + "chunk_index": 0,
                    prefix + "file_index": 0,
                    prefix + "from_timestamp": start / fps,
                    prefix + "to_timestamp": (start + 12) / fps,
                }
            )
    # Leave enough room after the shifted correction for the bad seek to succeed.
    flags = [[i in h for i in range(12)] for h in HUMAN]
    if shift:
        flags = [[i == 3 for i in range(12)], [False] * 12]
    root = make(
        *flags,
        meta=meta,
        fps=fps,
        columns={
            "timestamp": [(i + shift) / fps for i in range(12)] + [i / fps for i in range(12)]
        },
    )
    path = root / "meta/info.json"
    info = json.loads(path.read_text())
    info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    for camera, k in enumerate(CAMERAS):
        info["features"][k] = dict(
            dtype="video", shape=SHAPE, names=["height", "width", "channels"]
        )
        video = root / f"videos/{k}/chunk-000/file-000.mp4"
        encode(video, (picture(camera, e, i) for e in range(2) for i in range(12)), fps, codec)
        with av.open(str(video)) as movie:
            assert movie.streams.video[0].time_base == Fraction(1, 90000)
            frames = list(movie.decode(video=0))
            assert [identity(f.to_ndarray(format="rgb24")) for f in frames] == [
                (camera, e, i) for e in range(2) for i in range(12)
            ]
            if codec == "libx264":
                assert any(f.pict_type == av.video.frame.PictureType.B for f in frames)
                assert frames[0].key_frame and frames[12].key_frame
                assert not frames[1].key_frame and not frames[7].key_frame
    path.write_text(json.dumps(info))
    return root


def assert_timeline(root, fps):
    rows = pq.read_table(root / "data").to_pylist()
    links = jsonl(root / "frames.jsonl")
    assert [(r["source"]["episode_index"], r["source"]["frame_index"]) for r in links] == EXPECTED
    assert [r["action"][0] for r in rows] == [e * 12 + i + 1 for e, i in EXPECTED]
    assert [r["correction"] for r in links] == [i in HUMAN[e] for e, i in EXPECTED]
    episodes = pq.read_table(root / "meta/episodes").to_pylist()
    for camera, key in enumerate(CAMERAS):
        (path,) = (root / "videos" / key).rglob("*.mp4")
        with av.open(str(path)) as movie:
            stream = movie.streams.video[0]
            assert stream.time_base != Fraction(1, 90000)
            frames = list(movie.decode(video=0))
            assert [identity(f.to_ndarray(format="rgb24")) for f in frames] == [
                (camera, e, i) for e, i in EXPECTED
            ]
            assert [f.time for f in frames] == pytest.approx(
                [i / fps for i in range(len(EXPECTED))], abs=0.001
            )
        pos = 0
        for ep, (_, a, b) in zip(episodes, CUTS, strict=True):
            assert ep[f"videos/{key}/from_timestamp"] == pytest.approx(pos / fps, abs=0.001)
            pos += b - a
            assert ep[f"videos/{key}/to_timestamp"] == pytest.approx(pos / fps, abs=0.001)


@pytest.mark.parametrize(("fps", "codec"), [(15, "libx264"), (30, "libx264"), (25, "libaom-av1")])
def test_visual_identity(make, tmp_path, fps, codec):
    if codec not in av.codecs_available:
        pytest.skip(f"{codec} encoder unavailable")
    src = recording(make, fps, codec)
    out = tmp_path / "out"
    run(src, output=out, pre=2 / fps, post=2 / fps, lerobot=True)
    moved = out.rename(tmp_path / "moved")
    assert_timeline(moved, fps)
    assert verify(src, moved)["camera_frames"] == 2 * len(EXPECTED)


def test_encoder_cannot_write_to_open_sidecars(make, tmp_path, monkeypatch):
    """Simulate native diagnostics sent to a reused open file handle."""
    from chunkbias import export

    src = recording(make)
    out = tmp_path / "out"
    handles = []
    original_open = Path.open
    encode_episode = export.write_episode

    def track(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path.name in {"frames.jsonl", "windows.jsonl"} and stream.writable():
            handles.append(stream)
        return stream

    def noisy_encoder(*args):
        for stream in handles:
            if not stream.closed:
                stream.write("[libx264] frame I:1\n")
        encode_episode(*args)

    monkeypatch.setattr(Path, "open", track)
    monkeypatch.setattr(export, "write_episode", noisy_encoder)
    run(src, output=out, pre=2 / 15, post=2 / 15, lerobot=True)
    assert handles and all(stream.closed for stream in handles)
    assert len(jsonl(out / "windows.jsonl")) == len(CUTS)
    assert_timeline(out, 15)


def test_reject_nonlocal_video_clock(make, tmp_path):
    src = recording(make, shift=1)
    out = tmp_path / "out"
    report = run(src, output=out, pre=0, post=0, lerobot=True)
    assert any(x["code"] == "video.alignment" for x in report["issues"])
    assert not out.exists()
    assert run(src, output=out, pre=2 / 15, post=2 / 15)["output_frames"] == 5


@pytest.mark.parametrize("failure", ["corrupt", "encoding", "metadata"])
def test_camera_failure_can_retry(make, tmp_path, monkeypatch, failure):
    from lerobot.datasets import dataset_writer
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    src = recording(make)
    out = tmp_path / "out"

    def fail(*args, **kwargs):
        raise OSError("injected failure")

    if failure == "corrupt":
        video = next(src.rglob("*.mp4"))
        original = video.read_bytes()
        video.write_bytes(original[:64])
        result = run(src, output=out, lerobot=True)
        assert result["severity"]["ERROR"]
        video.write_bytes(original)
    else:
        with monkeypatch.context() as m:
            if failure == "encoding":
                m.setattr(dataset_writer, "encode_video_frames", fail)
            else:
                m.setattr(LeRobotDatasetMetadata, "save_episode", fail)
            with pytest.raises(OSError, match="injected failure"):
                run(src, output=out, lerobot=True)
    assert list(tmp_path.iterdir()) == [src]
    assert run(src, output=out, lerobot=True, pre=0, post=0)["output_frames"] == 7
    assert verify(src, out)["camera_frames"] == 14


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    # Reuse the clean export, but mutate private copies in each test.
    from conftest import dataset_factory

    base = tmp_path_factory.mktemp("cameras")
    src = recording(dataset_factory(base))
    out = base / "pristine"
    run(src, output=out, pre=2 / 15, post=2 / 15, lerobot=True)
    return src, out


@pytest.mark.parametrize(
    "fault", ["offset", "duplicate", "missing", "swapped", "order", "episode", "provenance"]
)
def test_negative_controls(exported, tmp_path, fault):
    import shutil

    src, pristine = exported
    out = tmp_path / "bad"
    shutil.copytree(pristine, out)
    if fault == "provenance":
        path = out / "frames.jsonl"
        rows = jsonl(path)
        rows[0]["source"]["frame_index"] += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    elif fault == "episode":
        (path,) = (out / "meta/episodes").rglob("*.parquet")
        table = pq.read_table(path)
        rows = table.to_pylist()
        for field in ("from_timestamp", "to_timestamp"):
            rows[1][f"videos/{CAMERAS[0]}/{field}"] += 1 / 15
        pq.write_table(table.from_pylist(rows, schema=table.schema), path)
    else:
        for camera, key in enumerate(CAMERAS):
            (path,) = (out / "videos" / key).rglob("*.mp4")
            ids = [(1 - camera if fault == "swapped" else camera, e, i) for e, i in EXPECTED]
            if camera == 0:
                if fault == "offset":
                    ids = ids[1:] + ids[:1]
                elif fault == "duplicate":
                    ids[1] = ids[0]
                elif fault == "missing":
                    ids.pop(1)
                elif fault == "order":
                    ids[0], ids[1] = ids[1], ids[0]
            encode(path, (picture(*x) for x in ids), 15, timescale="15360")
    with pytest.raises(AssertionError):
        assert_timeline(out, 15)
    with pytest.raises(ValueError, match="Round-trip mismatch"):
        verify(src, out)
