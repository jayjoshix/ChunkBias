"""Build the self-contained objective explorer from a full replay directory."""

import argparse
import csv
import json
from pathlib import Path


def render(root):
    result = json.loads((root / "results.json").read_text())
    if "partition" not in result or "exclusion" not in result:
        raise ValueError("Run reproduce_objectives.py with --summaries first")
    with (root / "replay.csv").open() as f:
        rows = [
            {k: v if k == "dataset" else float(v) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]
    if len(rows) != 270 or len(result["partition"]["rows"]) != 120:
        raise ValueError("Incomplete study")
    data = json.dumps(dict(replay=rows, **result), separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return (
        Path(__file__)
        .with_name("objective_template.html")
        .read_text(encoding="utf-8")
        .replace("__DATA__", data)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(render(args.root), encoding="utf-8", newline="\n")
