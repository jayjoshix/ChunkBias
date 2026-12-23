"""Render standalone views of the verified BodenAI experiment. No browser dependencies."""

import argparse
import csv
import json
from pathlib import Path

from chunkbias.exposure_io import bias_table

TASKS = {
    "clean_stains_off_tabletop": "Clean tabletop",
    "fold_and_stack_scattered_clothes_neatly": "Fold clothes",
    "hang_clothes_on_drying_rack": "Hang clothes",
    "install_spray_nozzle_onto_bottle": "Fit spray nozzle",
    "line_trash_can_with_trash_bag": "Line trash can",
    "plug_charger_into_power_strip": "Plug in charger",
    "pour_water_from_kettle_to_make_tea": "Pour water",
    "replace_tissue_box_and_pull_out_first_tissue": "Replace tissues",
    "scoop_cat_litter_into_trash_can": "Scoop litter",
}
INK = "#112f3e"
MUTED = "#456071"
HUMAN = "#007c70"
POLICY = "#bb461d"
PAPER = "#fafaf7"
TRACK = "#e2e9ea"


def overview(rows, timeline):
    pooled = {(r["horizon"], r["strategy"]): r for r in rows if r["scope"] == "pooled"}
    main = pooled[100, "human"]
    timeline = timeline[:100]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 774" width="1200" height="774" role="img" aria-labelledby="title desc">',
        '<title id="title">Who taught the robot?</title>',
        '<desc id="desc">Policy majorities rise as forward chunks grow longer. Requiring complete human chunks reduces human frame coverage.</desc>',
        "<style>text{font-family:Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums}</style>",
    ]

    def box(x, y, w, h, fill):
        svg.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>')

    def text(x, y, label, size=19, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{label}</text>'
        )

    box(0, 0, 1200, 774, PAPER)
    box(0, 0, 1200, 8, INK)
    text(52, 51, "CHUNKBIAS    /    TRAINING EXPOSURE", 17, MUTED, True)
    text(
        1148,
        51,
        f"BodenAI    /    {main['episodes']:,} episodes    /    {len(TASKS)} tasks",
        18,
        MUTED,
        False,
        "end",
    )
    text(50, 119, "Who taught the robot?", 54, INK, True)
    text(
        52,
        163,
        "Start once at each human-controlled frame. Look ahead up to 100 actions, including the first.",
        24,
    )
    text(52, 223, f"{main['majority_policy_share']:.1%}", 44, POLICY, True)
    text(201, 219, "of windows have a policy majority", 23, INK, True)
    text(644, 223, f"{main['policy_exposure']:.1%}", 44, POLICY, True)
    text(793, 219, "of valid targets are policy actions", 22, INK, True)
    text(
        52,
        256,
        f"{main['majority_policy']:,} of {main['windows']:,} windows  ·  ties excluded from numerator",
        18,
        MUTED,
    )
    text(
        644,
        256,
        f"{main['policy_targets']:,} of {main['valid']:,} targets  ·  padding excluded",
        18,
        MUTED,
    )
    box(52, 284, 1096, 2, TRACK)
    text(52, 326, "Policy-majority windows", 24, POLICY, True)
    text(52, 354, "Share of all human starts", 18, MUTED)
    text(600, 326, "Horizon", 21, INK, True, "middle")
    text(600, 354, "actions", 18, MUTED, False, "middle")
    text(1148, 326, "Human frames retained", 24, HUMAN, True, "end")
    text(1148, 354, "Share of unique human frames in pure, full chunks", 18, MUTED, False, "end")
    for i, k in enumerate(sorted({k for k, _ in pooled})):
        left = pooled[k, "human"]["majority_policy_share"]
        right = pooled[k, "strict"]["human_retention"]
        y = 386 + i * 32
        if k == 100:
            box(40, y - 15, 1120, 30, "#eaece4")
        text(600, y + 7, k, 20, INK, k == 100, "middle")
        for x, v, c in [(148, left, POLICY), (660, right, HUMAN)]:
            box(x, y - 9, 392, 18, TRACK)
            box(x, y - 9, 392 * v, 18, c)
        text(52, y + 7, f"{left:.1%}", 20, POLICY, True)
        text(1148, y + 7, f"{right:.1%}", 20, HUMAN, True, "end")
    text(52, 632, "Tissue box   /   Episode 28   /   Source frames 79–178", 21, INK, True)
    text(950, 632, f"{timeline.count('H')} human", 20, HUMAN, True, "end")
    text(1148, 632, f"{timeline.count('P')} policy", 20, POLICY, True, "end")
    for j, tag in enumerate(timeline):
        box(52 + j * 10.96, 649, 9.1, 30, HUMAN if tag == "H" else POLICY)
    text(52, 706, "79", 17, HUMAN, True)
    text(260, 706, "98", 17, POLICY, True)
    text(1148, 706, "178", 17, POLICY, True, "end")
    text(
        52,
        750,
        "BodenAI / RW-RL-HIL-Dataset · 9290f5a · CC BY 4.0   |   Overlapping windows share actions. Counts describe labels only.",
        18,
        MUTED,
    )
    return "\n".join(svg + ["</svg>", ""])


def compact(rows, bias=()):
    """Pack measured series for the offline plot. No paths or executable input."""
    result = {}
    for r in rows:
        k = r["horizon"]
        dst = result.setdefault(k, dict(tasks=[], modes={}))
        if r["scope"] == "task":
            if r["strategy"] == "human":
                dst["tasks"].append(
                    [TASKS[r["task"]], r["majority_policy"], r["windows"], r["policy_exposure"]]
                )
        else:
            dst["modes"][r["strategy"]] = {
                f: r[f]
                for f in (
                    "windows",
                    "majority_policy_share",
                    "human_retention",
                    "supervised",
                    "supervised_human",
                    "supervised_policy",
                    "unique_actions",
                    "reuse_histogram",
                    "duration_histogram",
                    "effective_actions",
                    "top_10",
                    "padding",
                    "valid",
                    "runs",
                    "retained_runs",
                )
            }
    for row in bias:
        mode = row["objective"] or row["strategy"]
        if mode not in (
            "original",
            "masked",
            "strict",
            "uniform-source-actions",
            "uniform-interventions",
        ):
            continue
        item = result[row["horizon"]].setdefault("bias", {})
        item[mode] = dict(
            tasks={
                TASKS[t["task"]]: [
                    t["share"],
                    t["human_frames"],
                    t["human_targets"],
                    t["mean_reuse"],
                ]
                for t in row["tasks"]
            },
            lengths=[
                [g["share"], g["runs"], g["mean_reuse"], g["median_reuse"]] for g in row["lengths"]
            ],
            tv=row["task_metrics"]["tv"],
            action=row["action"],
        )
    return result


class Figure:
    """Standalone charts with the same palette and type scale as the overview."""

    def __init__(self, title, caption, context):
        self.parts = [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 766" width="1200" height="766" role="img" aria-labelledby="title">',
            f'<title id="title">{title}</title>',
            "<style>text{font-family:Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums}</style>",
        ]
        self.box(0, 0, 1200, 766, PAPER)
        self.box(0, 0, 1200, 8, INK)
        self.label(48, 52, "CHUNKBIAS    /    HUMAN SUPERVISION", 17, MUTED, True)
        self.label(1152, 52, context, 18, MUTED, end=True)
        self.label(48, 118, title, 46, INK, True)
        self.label(48, 160, caption, 23)
        self.box(48, 700, 1104, 2, TRACK)
        self.label(
            48,
            738,
            "BodenAI / RW-RL-HIL-Dataset   ·   9290f5a   ·   CC BY 4.0      /      Simulated forward windows, no model training",
            18,
            MUTED,
        )

    def box(self, x, y, w, h, color):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')

    def label(self, x, y, value, size=20, color=INK, bold=False, end=False):
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{"end" if end else "start"}">{value}</text>'
        )

    def finish(self):
        return "\n".join([*self.parts, "</svg>", ""])


def task_figure(bias):
    action = "uniform-source-actions"
    names = sorted(bias["original"]["tasks"], key=lambda t: -bias["original"]["tasks"][t][0])
    columns = [
        ("original", "Original", MUTED),
        ("masked", "Masked", HUMAN),
        ("strict", "Strict", POLICY),
        (action, "Reweighted", INK),
    ]

    def share(mode):
        return sum(bias[mode]["tasks"][t][0] for t in names[:2])

    f = Figure(
        "Filtering changes the task mix",
        f"The first two tasks supply {share('original'):.1%} of human frames and {share('strict'):.1%} of strict targets.",
        "BodenAI    /    100-action horizon",
    )
    f.label(48, 219, "Task", 21, INK, True)
    for i, name in enumerate(names):
        y = 266 + i * 43
        if i < 2:
            f.box(36, y - 28, 1128, 42, "#ebf0ed")
        f.label(48, y, name, 20, INK, i < 2)
    for j, (mode, title, color) in enumerate(columns):
        x = 274 + j * 228
        f.label(x, 219, title, 21, color, True)
        for i, name in enumerate(names):
            y = 266 + i * 43
            value = bias[mode]["tasks"][name][0]
            f.box(x, y - 15, 128, 16, TRACK)
            f.box(x, y - 15, 128 * value / 0.5, 16, color)
            f.label(x + 194, y, f"{value:.1%}", 19, color, i < 2, True)
    f.label(
        48,
        657,
        "Bars span 0–50%. Columns sum to 100% before rounding. Masking keeps each human target.",
        19,
        MUTED,
    )
    f.label(
        48,
        684,
        "Strict requires a full human chunk. Reweighting splits each action’s original mass across its masked occurrences.",
        19,
        MUTED,
    )
    return f.finish()


def length_figure(series):
    k = 100
    data = series[k]["bias"]
    short, long = data["masked"]["lengths"]
    action = "uniform-source-actions"
    f = Figure(
        "Longer corrections get more repeats",
        f"At {k} actions, mean reuse is {short[2]:.1f} for short runs and {long[2]:.1f} for long runs ({long[2] / short[2]:.2f}×).",
        "BodenAI    /    Masked human targets",
    )
    f.label(48, 223, "Short runs", 24, INK, True)
    f.label(48, 254, "Share of human supervision", 18, MUTED)
    for i, (mode, title, color) in enumerate(
        [("original", "Frames", MUTED), ("masked", "Masked", POLICY), (action, "Reweighted", HUMAN)]
    ):
        x = 420 + i * 250
        f.label(x, 221, title, 20, color, True)
        f.label(x, 254, f"{data[mode]['lengths'][0][0]:.2%}", 30, color, True)
    f.box(48, 281, 1104, 2, TRACK)
    f.label(48, 326, "Horizon", 20, INK, True)
    f.label(210, 326, "Original frame share", 20, MUTED, True)
    f.label(700, 326, "Masked target share", 20, POLICY, True)
    for i, key in enumerate(sorted(series)):
        y = 372 + i * 41
        if key == k:
            f.box(38, y - 28, 1124, 40, "#ebf0ed")
        f.label(48, y, f"{key} action" if key == 1 else f"{key} actions", 20, INK, key == k)
        for x, mode, color in [(210, "original", MUTED), (700, "masked", POLICY)]:
            v = series[key]["bias"][mode]["lengths"][0][0]
            f.box(x, y - 15, 338, 16, TRACK)
            f.box(x, y - 15, 338 * v, 16, color)
            f.label(x + 432, y, f"{v:.2%}", 19, color, True, True)
    f.label(
        48,
        673,
        "Short runs have fewer frames than the selected horizon. Each target belongs to its own run. Bars span 0–100%.",
        19,
        MUTED,
    )
    return f.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--events", type=Path, help="Verified events.json from reproduce_events.py")
    args = parser.parse_args()
    data = json.loads(args.results.read_text(encoding="utf-8"))
    rows = data["rows"]
    dst = args.destination
    dst.mkdir(parents=True, exist_ok=True)
    html = Path(__file__).with_name("exposure_template.html").read_text(encoding="utf-8")
    series = compact(rows, data.get("bias", ()))
    payload = json.dumps(
        dict(series=series, timeline=data["timeline"]), separators=(",", ":")
    ).replace("<", "\\u003c")
    files = {
        "training-exposure.html": html.replace("/*MEASUREMENTS*/", payload),
        "training-exposure.svg": overview(rows, data["timeline"]),
    }
    if args.events:
        if __package__:
            from .event_figures import add_events
        else:
            from event_figures import add_events
        add_events(files, json.loads(args.events.read_text(encoding="utf-8")), TASKS, rows)
    if "bias" in data:
        files["task-mix.svg"] = task_figure(series[100]["bias"])
        files["length-bias.svg"] = length_figure(series)
        table = list(bias_table(data["bias"]))
        fields = list(dict.fromkeys(k for row in table for k in row))
        with (dst / "exposure-bias.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    for name, body in files.items():
        (dst / name).write_text(body, encoding="utf-8", newline="\n")
    keys = """scope task horizon strategy episodes frames human_frames runs windows human_starts
        requested valid human_targets policy_targets padding mixed majority_policy majority_human tied
        fully_human full_starts full_mixed full_majority_policy full_policy_slots full_human_slots
        short_runs short_human_frames strict_chunks retained_runs retained_human_frames supervised
        supervised_human supervised_policy unique_actions reuse_mean reuse_median reuse_p95 reuse_max
        top_1 top_5 top_10 herfindahl effective_actions effective_episodes effective_human_runs effective_tasks""".split()
    with (dst / "training-exposure.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
