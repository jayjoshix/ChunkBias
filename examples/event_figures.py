"""Embed a compact projection of the event tables and render a standalone article figure."""

import json
from pathlib import Path

from chunkbias.event_report import WIDTHS
from chunkbias.exposure import HORIZONS
from chunkbias.rebalance import FILTERS, OBJECTIVES


def compact_events(study, names):
    data = {}
    for r in study["cross"]:
        key = f"{r['horizon']}/{r['strategy']}"
        item = data.setdefault(key, dict(pairs={}, curves={}, cross={}))
        obj = r["objective"] or "ordinary"
        item["cross"][obj] = {
            k: r[k]
            for k in (
                "actions",
                "windows",
                "affected_actions",
                "affected_runs",
                "runs",
                "occurrences",
                "earlier",
                "onset_earlier",
                "onset_occurrences",
                "weighted_share",
                "weighted_onset_share",
                "mean_run_share",
                "unreachable_mass",
                "missing_actions",
                "multi_windows",
            )
        }
    for r in study["paired"] + study["tasks"]:
        key = f"{r['horizon']}/{r['strategy']}"
        name = r["group"] if "group" in r else names[r["task"]]
        pair = data[key]["pairs"].setdefault(r["width"], {}).setdefault(name, {})
        if not r["objective"]:
            pair.update(
                {
                    k: r[k]
                    for k in ("runs", "first", "last", "first_supported", "last_supported", "ratio")
                }
            )
        else:
            pair[r["objective"]] = [r["first_mass"], r["last_mass"], r["mass_ratio"]]
    for r in study["curves"]:
        key = f"{r['horizon']}/{r['strategy']}"
        group = data[key]["curves"].setdefault(r["alignment"] + "/" + r["cohort"], {})
        if not r["objective"]:
            group.setdefault("raw", []).append(
                [r["runs"], r["actions"], r["occurrences"], r["earlier"]]
            )
            if r["alignment"] == "position":
                group.setdefault("runs", []).append(r["run_mean"])
        else:
            # Display normalized mass as a multiple of 1 / all original human actions.
            def relative(value):
                return round(value * study["source"]["actions"], 9) if value is not None else None

            mass = relative(r["action_mass_mean"])
            group.setdefault(r["objective"], []).append(
                [mass, relative(r["run_mass_mean"])] if r["alignment"] == "position" else mass
            )
    return dict(
        data=data, case=study["case"], tasks=list(names.values()), widths=study["config"]["widths"]
    )


def headline(data):
    """Paired means on one zero-based scale, sized for the README column."""
    mask, stop = (data[f"100/{mode}"]["pairs"][10]["all"] for mode in ("masked", "stop"))
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 460" width="760" height="460" role="img" aria-labelledby="title desc">',
        '<title id="title">Later actions appear more often in overlapping windows</title>',
        '<desc id="desc">Each bar shows mean target appearances per action. Both comparisons use the same corrections, ignoring padding.</desc>',
        '<rect width="760" height="460" fill="#fafaf7"/>',
        '<g font-family="Arial,Helvetica,sans-serif" fill="#112f3e">',
    ]

    def label(x, y, content, size=20, tone="#112f3e", bold=False, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{tone}">{content}</text>'
        )

    label(30, 43, "How often does each action appear as a target?", 30, bold=True)
    label(
        30,
        77,
        f"{mask['runs']:,} corrections   /   Human starts   /   Up to 100 actions",
        21,
        "#456071",
    )
    for i, (title, p) in enumerate([("Mask policy actions", mask), ("Stop at hand-back", stop)]):
        y = 132 + i * 150
        label(30, y, title, 24, bold=True)
        label(728, y, f"{p['ratio']:.2f}×", 30, "#006e63", True, "end")
        for j, (side, color) in enumerate([("first", "#456071"), ("last", "#007c70")]):
            mean = p[side] / (p["runs"] * 10)
            top = y + 18 + j * 42
            label(30, top + 22, side.title() + " 10", 21, color, True)
            parts.append(
                f'<rect x="132" y="{top}" width="{mean * 7.6:.3f}" height="28" fill="{color}"/>'
            )
            label(144 + mean * 7.6, top + 22, f"{mean:.2f}", 21, color, True)
    parts.append('<path d="M30 400H730" stroke="#bbc9ca"/>')
    label(
        30,
        436,
        "ChunkBias   /   Adapted from BodenAI RW-RL-HIL-Dataset   /   CC BY 4.0",
        18,
        "#456071",
    )
    return "".join(parts) + "</g></svg>\n"


def figure(data):
    mask = data["100/masked"]["pairs"][10]["all"]
    stop = data["100/stop"]["pairs"][10]["all"]
    c = data["100/masked"]["curves"]["takeover/available"]["raw"]
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="590" viewBox="0 0 1140 590" role="img" aria-labelledby="title desc">
    <title id="title">Exposure within a human correction at horizon 100</title>
    <desc id="desc">Mean target counts at both ends of matched runs, followed by the takeover curve with its contributing population.</desc>
    <rect width="1140" height="590" fill="#fafaf7"/><g font-family="system-ui,sans-serif" fill="#112f3e">
    <path d="M36 28H1104" stroke="#112f3e" stroke-width="5"/>"""
    ]

    def label(x, y, s, size=18, color="#112f3e", weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'
        )

    label(36, 82, "Which part of a correction gets repeated?", 36, weight=700)
    label(
        36,
        120,
        f"First and last 10 actions in the same {mask['runs']:,} corrections  ·  K = 100  ·  no padding targets",
        21,
    )
    for row, (title, p) in enumerate([("Mask policy", mask), ("Stop at hand-back", stop)]):
        y = 177 + row * 150
        label(36, y, title, 22, weight=700)
        label(530, y, f"{p['ratio']:.2f}×", 25, "#007c70", 700, "end")
        for j, (side, color) in enumerate([("first", "#456071"), ("last", "#007c70")]):
            mean = p[side] / (10 * p["runs"])
            top = y + 19 + j * 40
            label(36, top + 20, side.title())
            parts.append(
                f'<rect x="104" y="{top}" width="{mean * 5:.3f}" height="24" fill="{color}"/>'
            )
            label(104 + mean * 5 + 10, top + 20, f"{mean:.2f}", 19)
    label(36, 471, "Mean appearances per action  ·  same scale", 18, "#456071")
    label(620, 177, "From takeover, masking policy", 22, weight=700)
    for tick in [0, 50, 100]:
        y = 420 - tick * 2
        parts.append(f'<path d="M665 {y}H1090" stroke="#bbc9ca"/>')
        label(653, y + 5, tick, 16, anchor="end")
        x = 665 + 4.25 * tick
        label(x, 444, tick, 16, anchor="middle")
        label(x, 471, f"{c[tick][0]:,}", 16, "#007c70", 600, "middle")
    label(610, 471, "n", 16)
    points = " ".join(
        f"{665 + i * 4.25:.2f},{420 - 2 * total / n:.2f}" for i, (n, _, total, _) in enumerate(c)
    )
    parts.append(f'<polyline points="{points}" fill="none" stroke="#007c70" stroke-width="4"/>')
    label(620, 503, "Offset in actions  ·  n contributing runs", 17, "#456071")
    label(
        36,
        557,
        "ChunkBias   /   BodenAI RW-RL-HIL-Dataset 9290f5a   /   Derived from control annotations   /   CC BY 4.0",
        17,
        "#456071",
    )
    return "".join(parts) + "</g></svg>\n"


def add_events(files, study, names, rows):
    expected = dict(
        padding="clip",
        max_offset=100,
        bins=20,
        horizons=list(HORIZONS),
        strategies=list(FILTERS),
        objectives=[None, *OBJECTIVES],
        widths=list(WIDTHS),
    )
    if (
        study["schema"] not in ("chunkbias.events.v1", "recoveryforge.events.v1")
        or study["config"] != expected
    ):
        raise ValueError("Use the full pinned event study for this article")
    source = study["source"]
    prior = {(r["horizon"], r["strategy"]): r for r in rows if r["scope"] == "pooled"}
    for row in study["cross"]:
        r = prior[row["horizon"], row["strategy"]]
        if (
            r["supervised_human"] != row["occurrences"]
            or r["windows"] != row["windows"]
            or any(
                (t["dataset"], t["revision"]) != (r["dataset"], r["revision"])
                for t in source["tasks"]
            )
        ):
            raise ValueError("Mismatched exposure studies")
    payload = compact_events(study, names)
    html = files["training-exposure.html"]
    extra = Path(__file__).with_name("event_template.html").read_text(encoding="utf-8")
    extra = extra.replace(
        "/*EVENTS*/",
        json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
    )
    html = html.replace(
        "<main>",
        '<main>\n<p><a href="#events">Explore the timing of human corrections ↓</a> &nbsp; · &nbsp; <a href="#bias">Task mix and weighting ↓</a></p>',
    )
    files["training-exposure.html"] = html.replace("</main>", extra + "\n</main>")
    files["first-last.svg"] = headline(payload["data"])
    files["event-exposure.svg"] = figure(payload["data"])
