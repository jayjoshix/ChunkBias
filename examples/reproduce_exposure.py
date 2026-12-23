"""Verify pinned summaries, count literal windows and cross-check the native analysis."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from urllib.request import urlopen

from chunkbias.bias import compare
from chunkbias.exposure import HORIZONS, STRATEGIES
from chunkbias.exposure_io import analyze, load_traces
from chunkbias.rebalance import ExposurePlan

if __package__:
    from .check_bias import check_mix, sample_short
else:
    from check_bias import check_mix, sample_short

REPO = "BodenAI/RW-RL-HIL-Dataset"
REVISION = "9290f5a96dc91ea58256e81d9ce2dd9621890b51"
DIGESTS = {
    "clean_stains_off_tabletop": "780a1712f20666d629a291d36c3d5d3d393ed5fdbe109b03dce763a910e20c8a",
    "fold_and_stack_scattered_clothes_neatly": "7399be86da4a97ca11153f9bbacc956e0c65f5c6aa91ceffa5e52f6902cc9cc9",
    "hang_clothes_on_drying_rack": "a5802acd9bb2acc3584f751e52b0964df78533d8b27f25fd1ef10b0babf6cddb",
    "install_spray_nozzle_onto_bottle": "42a5ef2e39332b7260eae029fb26c20f19c8c34ba643434f0a412290e0051d3c",
    "line_trash_can_with_trash_bag": "56549ec4da1bf7d68d49bad80f1e993451b22a60e0e026105e95a2ab8e71c7f9",
    "plug_charger_into_power_strip": "d40449e98c6ba7bda0f6e616355d06cf4d114db68316ad369d1445491ea7a6a7",
    "pour_water_from_kettle_to_make_tea": "0f4a0b1f6a1f23c6371d1cedee5c386d12aab7976a7c73413c2003f48c49a39a",
    "replace_tissue_box_and_pull_out_first_tissue": "471db6a3024fbfef0809196ce94745a2a6db68d98f212cea213ce33cb1d59be0",
    "scoop_cat_litter_into_trash_can": "819de925dac59b9a88c5284c9fc687f8cd220e550a6f015ff48053a0aaa229ea",
}
TISSUE = "replace_tissue_box_and_pull_out_first_tissue"


def read_pinned(root, download):
    paths = {p.parents[1].name for p in root.glob("*/meta/episodes.jsonl")}
    if paths - DIGESTS.keys() or (root / "meta/episodes.jsonl").exists():
        raise ValueError("Unexpected additional task")
    result = {}
    for task, expected in DIGESTS.items():
        rel = f"{task}/meta/episodes.jsonl"
        path = root / rel
        if download and not path.exists():
            url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{rel}"
            with urlopen(url, timeout=60) as response:
                data = response.read(2_000_000)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected payload for {rel}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(data)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {rel}")
        episodes = result[task] = []
        for i, line in enumerate(data.splitlines()):
            entry = json.loads(line)
            spans = entry["intervention_ranges"]
            if entry["episode_index"] != i or [r["segment_index"] for r in spans] != list(
                range(len(spans))
            ):
                raise ValueError(f"Unexpected numbering in {task}/{i}")
            episodes.append(
                [i, entry["length"], [[r["start_frame"], r["end_frame"] + 1] for r in spans]]
            )
    return result


def literal(episodes):
    """String slicing, direct counts and a backwards search for each K=100 target."""
    results = {k: Counter() for k in HORIZONS}
    reuse = Counter()
    for _, n, ranges in episodes:
        flags = bytearray(b"P" * n)
        for a, b in ranges:
            flags[a:b] = b"H" * (b - a)
        runs = list(filter(None, flags.split(b"P")))
        starts = [i for i, f in enumerate(flags) if f == ord("H")]
        reuse.update(flags[max(0, i - 99) : i + 1].count(b"H") for i in range(n))
        for k, result in results.items():
            chunks = [flags[i : i + k] for i in starts]
            full = [c for c in chunks if len(c) == k]
            short = [len(r) for r in runs if len(r) < k]
            result.update(
                episodes=1,
                frames=n,
                runs=len(runs),
                excluded_runs=len(short),
                excluded_human_frames=sum(short),
                pure_full_starts=full.count(b"H" * k),
                padding_slots=sum(k - len(c) for c in chunks),
            )
            for prefix, windows in [("", chunks), ("full_", full)]:
                result.update(
                    {
                        prefix + "starts": len(windows),
                        prefix + "mixed": sum(b"P" in c for c in windows),
                        prefix + "majority_policy": sum(
                            2 * c.count(b"P") > len(c) for c in windows
                        ),
                        prefix + "policy_slots": sum(c.count(b"P") for c in windows),
                        prefix + "human_slots": sum(c.count(b"H") for c in windows),
                    }
                )
    reuse.pop(0, None)
    return results, reuse


def check(tasks, rows, prototype):
    oracle = {}
    pooled = {k: Counter() for k in HORIZONS}
    frequencies = {"ALL": Counter()}
    for task, episodes in tasks.items():
        by_k, hist = literal(episodes)
        frequencies[task] = hist
        frequencies["ALL"].update(hist)
        for k, counts in by_k.items():
            oracle[task, k] = counts
            pooled[k].update(counts)
    oracle.update({("ALL", k): v for k, v in pooled.items()})
    if prototype:
        with gzip.open(prototype / "bodenai_ranges.json.gz") as stream:
            if tasks != json.load(stream):
                raise ValueError("Normalized episode data differs from prototype")
        with (prototype / "counts.csv").open(encoding="utf-8") as stream:
            saved = list(csv.DictReader(stream))
        copy = {
            (r["task"], int(r["horizon"])): {
                k: int(v) for k, v in r.items() if k not in ("task", "horizon")
            }
            for r in saved
        }
        if len(copy) != len(saved) or copy != {key: dict(c) for key, c in oracle.items()}:
            raise ValueError("Prototype count mismatch")
        print(f"All normalized episodes and {len(copy)} supplied CSV rows agree")
    mapping = dict(
        starts="windows",
        human_slots="human_targets",
        policy_slots="policy_targets",
        padding_slots="padding",
        pure_full_starts="strict_chunks",
        excluded_runs="short_runs",
        excluded_human_frames="short_human_frames",
    )
    index = {(r["task"] or "ALL", r["horizon"], r["strategy"]): r for r in rows}
    for (task, k), counts in oracle.items():
        human = index[task, k, "human"]
        strict = index[task, k, "strict"]
        for key, value in counts.items():
            if value != human[mapping.get(key, key)]:
                raise ValueError(f"Mismatch {task} K={k} {key}")
        if (
            strict["windows"] != counts["pure_full_starts"]
            or strict["excluded_runs"] != counts["excluded_runs"]
            or strict["excluded_human_frames"] != counts["excluded_human_frames"]
        ):
            raise ValueError(f"Strict retention mismatch {task} K={k}")
        if k == 100 and human["reuse_histogram"] != frequencies[task]:
            raise ValueError(f"Source action frequency mismatch {task}")
    print(f"Verified {len(oracle)} task/pooled rows and all K=100 human-start reuse histograms")
    for k, c in pooled.items():
        print(k, dict(c))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing pinned episode summaries only"
    )
    parser.add_argument(
        "--prototype", type=Path, help="Optional directory with reference data and counts.csv"
    )
    parser.add_argument("--output", type=Path, help="New portable JSON results file")
    parser.add_argument(
        "--task-reference", type=Path, help="Optional reference intervals and task_mix.csv"
    )
    parser.add_argument("--manifest", type=Path, help="New pinned K=100 uniform action manifest")
    args = parser.parse_args()
    tasks = read_pinned(args.root, args.download)
    rows = analyze(args.root, summaries=True, strategies=STRATEGIES)["rows"]
    check(tasks, rows, args.prototype)
    traces = [
        replace(t, dataset=REPO, revision=REVISION)
        for t in load_traces(args.root, summaries=True)[0]
    ]
    bias = compare(traces)
    mix = check_mix(tasks, bias, args.task_reference)
    index = {(r["horizon"], r["strategy"]): r for r in rows if r["scope"] == "pooled"}
    for row in bias:
        if row["strategy"] == "original":
            continue
        legacy = index[row["horizon"], row["strategy"]]
        for key, old in (
            ("human_targets", "supervised_human"),
            ("supervised", "supervised"),
            ("retained_runs", "retained_runs"),
            ("retained_actions", "unique_human"),
        ):
            if row[key] != legacy[old]:
                raise ValueError(f"Disagreement at K={row['horizon']} {key}")
    plan = ExposurePlan(traces, 100)
    sampling = sample_short(plan)
    print(json.dumps(dict(mix=mix, sampling=sampling), indent=2))
    if args.manifest:
        plan.weights().write(
            args.manifest,
            provenance="SHA-256 checked summaries, complete policy complement assumed",
        )
    if args.output:
        for row in rows:
            row.update(
                dataset=REPO,
                revision=REVISION,
                warnings=[],
                provenance="Digest-verified summaries. Inclusive ranges with assumed policy complement.",
            )
        _, _, spans = tasks[TISSUE][28]
        timeline = "".join(
            "H" if any(a <= i < b for a, b in spans) else "P" for i in range(79, 207)
        )
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(
                dict(rows=rows, timeline=timeline, bias=bias, sampling=sampling),
                out,
                allow_nan=False,
            )


if __name__ == "__main__":
    main()
