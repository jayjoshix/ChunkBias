"""Build a CPU batch of forward action chunks from a verified export."""

import argparse
import json
from pathlib import Path

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader


def chunk_batch(root: Path, horizon: int = 4, batch_size: int = 32):
    """Use the same integer offsets for action lookup and mask lookup."""
    if horizon < 1:
        raise ValueError("Choose a positive chunk length")
    corrections = []
    with (root / "frames.jsonl").open(encoding="utf-8") as stream:
        for index, row in enumerate(map(json.loads, stream)):
            if row["output_index"] != index or type(row["correction"]) is not bool:
                raise ValueError("Invalid correction sidecar")
            corrections.append(row["correction"])
    fps = json.loads((root / "meta/info.json").read_text())["fps"]
    ds = LeRobotDataset(
        "local/windows",
        root=root,
        video_backend="pyav",
        delta_timestamps={"action": [i / fps for i in range(horizon)]},
    )
    if len(corrections) != len(ds):
        raise ValueError("Mask length differs from dataset")
    batch = next(iter(DataLoader(ds, batch_size=batch_size, num_workers=0)))
    # The loader clamps out-of-episode positions, marking them as padding.
    indices = batch["index"].reshape(-1, 1) + torch.arange(horizon)
    valid = ~batch["action_is_pad"]
    supervised = torch.zeros_like(valid)
    supervised[valid] = torch.tensor(corrections)[indices[valid]]
    return batch, supervised


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    batch, mask = chunk_batch(args.root.resolve())
    print(f"{int(mask.sum())} human targets in {mask.numel()} action slots")
