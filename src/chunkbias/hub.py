"""Anonymous, bounded downloads. Only standard data files, pinned by commit."""

import json
import re
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen


def fetch(
    repo: str,
    output: Path,
    revision: str = "main",
    folder: str = "",
    paths: list[str] | None = None,
    videos: bool = False,
    cap: int = 64_000_000,
) -> Path:
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or ".." in repo:
        raise ValueError("Expected a local directory or a public Hub owner/dataset")
    if output.exists():
        raise ValueError(f"Choose an unused download directory: {output}")
    host = "https://huggingface.co"
    with urlopen(
        f"{host}/api/datasets/{repo}/revision/{quote(revision, safe='')}?blobs=true", timeout=60
    ) as response:
        info = json.load(response)
    sha = info["sha"]
    prefix = folder.strip("/") + "/" if folder else ""
    sizes = {
        x["rfilename"][len(prefix) :]: x.get("size")
        for x in info["siblings"]
        if x["rfilename"].startswith(prefix)
    }
    if paths is None:
        paths = [
            p
            for p in sizes
            if p
            in ("meta/info.json", "meta/tasks.parquet", "meta/tasks.jsonl", "meta/episodes.jsonl")
            or (p.startswith(("data/", "meta/episodes/")) and p.endswith(".parquet"))
            or (videos and p.startswith("videos/") and p.endswith(".mp4"))
        ]
    if "meta/info.json" not in paths:
        raise ValueError("No meta/info.json here. Select a LeRobot task with --subdir")
    if any(
        not isinstance(sizes.get(p), int)
        or not re.fullmatch(r"[\w.\-/]+", p)
        or ".." in p
        or p.startswith("/")
        for p in paths
    ):
        raise ValueError("Missing file, unsupported path or unknown size in Hub selection")
    total = sum(sizes[p] for p in paths)
    if total > cap:
        raise ValueError(
            f"Selection exceeds {cap} bytes. Use a smaller local sample or examples/fetch.py"
        )
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "sample"
        for p in paths:
            dest = root / p
            dest.parent.mkdir(exist_ok=True, parents=True)
            url = f"{host}/datasets/{repo}/resolve/{sha}/{quote(prefix + p)}"
            with urlopen(url, timeout=90) as stream, dest.open("xb") as f:
                while block := stream.read(1 << 20):
                    if f.tell() + len(block) > sizes[p]:
                        raise ValueError(f"Unexpected payload size for {p}")
                    f.write(block)
                if f.tell() != sizes[p]:
                    raise ValueError(f"Incomplete download of {p}")
        source = dict(
            dataset=repo,
            revision=sha,
            folder=folder,
            bytes=total,
            license=[t[8:] for t in info.get("tags", []) if t.startswith("license:")],
            partial=any(
                p.startswith("data/") and p.endswith(".parquet") and p not in paths for p in sizes
            ),
        )
        (root / "source.json").write_text(json.dumps(source, indent=2), encoding="utf-8")
        root.rename(output)
    return output
