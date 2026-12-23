"""Fetch only pinned, small inputs. Does not modify an existing sample."""

import argparse
from pathlib import Path

from chunkbias.hub import fetch

PICK = "Zahardk/pick_hil", "13597dfe3c74002913e1ce2096569e309be25852"
TOYS = (
    "TakuyaHiraoka/so101_pick_diverse_objects_hil_round1",
    "9c6638fd71027d26b98524134436d7443030c48d",
)
BODEN = "BodenAI/RW-RL-HIL-Dataset", "9290f5a96dc91ea58256e81d9ce2dd9621890b51"


def download(name: str, root: Path) -> None:
    target = root / name
    if name == "pick":
        fetch(PICK[0], target, PICK[1], videos=True)
    elif name == "toys":
        fetch(
            TOYS[0],
            target,
            TOYS[1],
            paths=[
                "meta/info.json",
                "meta/tasks.parquet",
                "meta/episodes/chunk-000/file-000.parquet",
                "data/chunk-000/file-000.parquet",
            ],
        )
    elif name == "boden":
        paths = ["meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl"]
        paths.extend(
            f"data/chunk-000/episode_{i:06d}.parquet"
            for i in [0, 36, 92, 96, 102, 112, 125, 129, 132, 135, 136, 150]
        )
        fetch(BODEN[0], target, BODEN[1], "clean_stains_off_tabletop", paths)
    elif name in {"tissue", "takeover"}:
        ids = [28] if name == "takeover" else [28, 77, 117, 134, 167, 175, 276, 290, 302, 358]
        paths = ["meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl"]
        paths.extend(f"data/chunk-000/episode_{i:06d}.parquet" for i in ids)
        if name == "takeover":
            paths.extend(
                f"videos/chunk-000/observation.images.cam_{camera}/episode_000028.mp4"
                for camera in ("high", "left_wrist", "right_wrist")
            )
        fetch(BODEN[0], target, BODEN[1], "replace_tissue_box_and_pull_out_first_tissue", paths)
    print(target, (target / "source.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "samples", nargs="+", choices=["pick", "toys", "boden", "tissue", "takeover"]
    )
    parser.add_argument("--root", type=Path, default=Path("samples"))
    args = parser.parse_args()
    for name in args.samples:
        download(name, args.root)
