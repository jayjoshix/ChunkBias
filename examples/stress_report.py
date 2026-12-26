"""Render an offline HTML file from the two verified study outputs."""

import argparse
import json
from pathlib import Path

from chunkbias.exposure import Trace
from chunkbias.stress import analyze_stress

FIELDS = """task mode horizon shift episodes runs human baseline windows retained incorrect lost
    empty covered occurrence window source tv coverage_loss empty_rate loss unreachable added_human
    before_share after_share introduced shared new_hh new_ph new_hp new_pp
    policy_start_share policy_target_share occurrence_overlap window_overlap source_overlap""".split()


def example(k):
    """Enumerate the toy matrices and reconcile every category with the sampler."""
    human = set(range(1, 5))
    trace = Trace(0, bytes(int(i not in human) for i in range(6)))
    rows = analyze_stress([trace], [k], shifts=[-1, 0, 1])["rows"]

    def pairs(d):
        return {(s + d, t + d) for s in human for t in human if 0 <= t - s < k}

    baseline = pairs(0)
    result = {}
    for row in rows:
        if row["scope"] != "pooled":
            continue
        d = row["shift"]
        after = pairs(d)
        cells = []
        for s, t in sorted(baseline | after):
            if (s, t) not in after:
                kind = "lost"
            elif (s, t) in baseline:
                kind = "shared"
            else:
                kind = "new_" + "".join("h" if x in human else "p" for x in (s, t))
            cells.append([s, t, kind])
        for field in ("lost", "shared", "new_hh", "new_ph", "new_hp", "new_pp"):
            if sum(x[2] == field for x in cells) != row[field]:
                raise ValueError(f"Toy {field} disagrees with the stress engine")
        result[d] = dict(
            cells=cells,
            selected=sorted(t + d for t in human),
            total=len(after),
            policy=row["incorrect"],
            lost=row["lost"],
            counts=[sum(t == i for _, t in after) for i in range(6)],
        )
    return result


def figure(rows):
    """Render the paired comparison at README width without external fonts."""
    a, b = sorted(
        (
            r
            for r in rows
            if r["scope"] == "pooled"
            and r["mode"] == "coupled"
            and r["horizon"] == 100
            and r["shift"]
        ),
        key=lambda r: r["shift"],
    )
    if a["introduced"] != b["introduced"] or a["lost"] != a["introduced"] or b["lost"] != a["lost"]:
        raise ValueError("Expected matched coupled shifts")
    ratio = b["incorrect"] / a["incorrect"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 590" role="img" aria-labelledby="title desc">',
        f'<title id="title">{a["introduced"]:,} pairs replaced in either direction</title>',
        f'<desc id="desc">At horizon 100, {a["incorrect"]:,} early and {b["incorrect"]:,} late target occurrences are policy actions.</desc>',
        '<rect width="1080" height="590" fill="#fafaf7"/>',
        '<g font-family="Arial, sans-serif" fill="#112f3e">',
    ]

    def label(x, y, txt, size=22, color="#112f3e", weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{weight}">{txt}</text>'
        )

    label(40, 43, "CHUNKBIAS   /   ANNOTATION TIMING", 19, "#006f65", 700)
    label(1040, 43, f"{a['episodes']:,} episodes   ·   Horizon 100", 20, anchor="end")
    label(40, 98, f"{a['introduced']:,} pairs replaced in either direction", 42, weight=700)
    label(40, 139, "Each bar groups the new pairs by who controlled the start and target.", 25)
    groups = [
        ("new_ph", "Policy → human", "#006f65"),
        ("new_hp", "Human → policy", "#ae3b11"),
        ("new_pp", "Policy → policy", "#5f4789"),
    ]
    for i, (_, title, color) in enumerate(groups):
        x = 240 + 280 * i
        svg.append(f'<rect x="{x}" y="177" width="18" height="18" fill="{color}"/>')
        label(x + 28, 194, title, 22, color, 700)
    for y, title, r in [(220, "1 frame early", a), (337, "1 frame late", b)]:
        label(40, y + 32, title, 25, weight=700)
        x = 240
        for i, (key, _, color) in enumerate(groups):
            width = 800 * r[key] / r["introduced"]
            svg.append(
                f'<rect x="{x:.3f}" y="{y}" width="{width:.3f}" height="46" fill="{color}"/>'
            )
            x += width
            label(240 + 280 * i, y + 82, f"{r[key]:,}", 28, color, 700)
    svg.append('<path d="M40 449H1040" stroke="#bccccc"/>')
    label(40, 493, f"{ratio:.2f}× as many policy targets late", 32, weight=700)
    label(
        40,
        530,
        f"{b['incorrect']:,} late vs {a['incorrect']:,} early. Both include pairs with policy at both ends.",
        22,
    )
    label(
        40,
        568,
        "BodenAI · RW-RL-HIL-Dataset (2026) · CC BY 4.0 · Simulated shifts of starts and masks",
        18,
        "#456071",
    )
    return "\n".join([*svg, "</g></svg>", ""])


def render(root):
    data = {}
    for name in ("paired", "grid"):
        study = json.loads((root / name / "stress.json").read_text(encoding="utf-8"))
        data[name] = [[row[key] for key in FIELDS] for row in study["rows"]]
    template = Path(__file__).with_name("stress_template.html").read_text(encoding="utf-8")
    toy = {k: example(k) for k in (1, 2, 4)}
    payload = json.dumps(
        dict(fields=FIELDS, toy=toy, **data), separators=(",", ":"), allow_nan=False
    )
    return template.replace("__STUDY__", payload.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--svg", type=Path, help="Also render a new README figure")
    args = parser.parse_args()
    html = render(args.root)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(html)
    if args.svg:
        rows = json.loads((args.root / "paired/stress.json").read_text(encoding="utf-8"))["rows"]
        with args.svg.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(figure(rows))
