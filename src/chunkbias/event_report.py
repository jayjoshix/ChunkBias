"""Deterministic event summaries. Occurrence totals and globally normalized mass stay separate."""

import csv
import json
from pathlib import Path

import numpy as np

from .bias import compare_mass
from .event_exposure import EventExposure, occurrence_weights
from .exposure import HORIZONS, _ratio
from .rebalance import FILTERS, OBJECTIVES, ExposurePlan

WIDTHS = (1, 5, 10, 20, 32)
DEFINITIONS = {
    "window": "One eligible clip-local human start, offsets 0..K-1. No padding targets. Drop excludes incomplete starts.",
    "runs": "Maximal observed human spans split by authority, coordinate or clock gaps. IDs are dataset, revision, task, episode and run start.",
    "origins": "Same or earlier source run of the supervising start. Gap excludes both endpoints. Multiple hand-backs count observed H to P transitions anywhere in a contributing masked window.",
    "weights": "Null objective gives equal mass per active occurrence. Otherwise ExposurePlan q_i/c_i on actual support, globally normalized. Missing objective mass is measured before redistribution.",
    "curves": "Takeover and reverse end offsets include zero. Handback requires observed policy next. Episode_end is censored. Fixed offsets use L > max_offset.",
    "position": "j/(L-1), singleton excluded. Equal bins closed on left, 1 in last. Fixed L >= max(2,bins). Short L<K. Long L>=K.",
    "averaging": "Totals pool distinct actions, including zeros. action_* averages actions. run_* first averages within each contributing run. Quantiles interpolate ranks (n-1)p. Empty means and zero-divisor ratios are null.",
    "paired": "First and last width actions of each L >= 2*width run. Ratios of pooled means including zeros. Nearby means earlier masked origin at onset. Isolated means sole observed run in episode. Length bands inclusive.",
    "cross": "Affected runs have any earlier contribution. Mean run share averages earlier/total within supported runs. Onset refers to offset zero across all runs.",
}


def _quantiles(values):
    if not len(values):
        return [None] * 3
    return np.percentile(values, [10, 50, 90]).tolist()


def _per_run(values, boundaries, lengths):
    if boundaries is None:
        return values
    return np.add.reduceat(values, boundaries) / lengths


def _curves(index, counts, earlier, weights, max_offset, bins):
    for name, cohort, j, idx in index.curve_groups(max_offset, bins):
        c = counts[idx]
        x = earlier[idx]
        n = len(c)
        if name == "position" and n:
            boundaries = np.r_[0, 1 + np.flatnonzero(np.diff(index.run_id[idx]))]
            lengths = np.diff(np.r_[boundaries, n])
        else:
            boundaries = lengths = None

        run_c = _per_run(c, boundaries, lengths)
        r = len(run_c)
        total = int(c.sum())
        cross = int(x.sum())
        ap = _quantiles(c)
        rp = _quantiles(run_c) if boundaries is not None else ap
        row = dict(
            alignment=name,
            cohort=cohort,
            offset=j,
            runs=r,
            actions=n,
            supported_actions=int(np.count_nonzero(c)),
            occurrences=total,
            same=total - cross,
            earlier=cross,
            action_mean=_ratio(total, n),
            action_p10=ap[0],
            action_median=ap[1],
            action_p90=ap[2],
            run_mean=float(run_c.mean()) if r else None,
            run_p10=rp[0],
            run_median=rp[1],
            run_p90=rp[2],
            run_earlier_mean=float(_per_run(x, boundaries, lengths).mean()) if r else None,
        )
        for objective, w in weights.items():
            active = w[idx]
            mass = active * c
            amount = float(mass.sum())
            earlier_mass = float((active * x).sum())
            yield dict(
                objective=objective,
                **row,
                mass=amount,
                same_mass=float((active * (c - x)).sum()),
                earlier_mass=earlier_mass,
                action_mass_mean=_ratio(amount, n),
                run_mass_mean=float(_per_run(mass, boundaries, lengths).mean()) if r else None,
            )


def _pair_totals(values, starts, ends, width):
    # Reduce two sets of non-overlapping slices without expanding width x runs.
    # The final range must stop at its own endpoint, even when shorter runs follow.
    def measured(first):
        if not len(first):
            return values[:0]
        bounds = np.column_stack((first, first + width)).ravel()
        return np.add.reduceat(values[: bounds[-1]], bounds[:-1])[::2]

    return measured(starts), measured(ends - width)


def _paired(index, width, counts, mass, groups):
    p = index.plan
    ok = p.lengths >= 2 * width
    a = p.offsets[ok]
    b = a + p.lengths[ok]
    first, last = _pair_totals(counts, a, b, width)
    fm, lm = _pair_totals(mass, a, b, width)
    fs, ls = _pair_totals((counts > 0).astype(np.int64), a, b, width)
    for fields, mask in groups:
        take = mask[ok]
        runs = int(take.sum())
        n = runs * width
        u, v = int(first[take].sum()), int(last[take].sum())
        x, y = float(fm[take].sum()), float(lm[take].sum())
        yield dict(
            **fields,
            width=width,
            runs=runs,
            actions_per_side=n,
            first_supported=int(fs[take].sum()),
            last_supported=int(ls[take].sum()),
            first=u,
            last=v,
            first_mean=_ratio(u, n),
            last_mean=_ratio(v, n),
            ratio=_ratio(v, u),
            first_mass=x,
            last_mass=y,
            first_mass_mean=_ratio(x, n),
            last_mass_mean=_ratio(y, n),
            mass_ratio=_ratio(y, x),
            last_higher=int(np.sum(last[take] > first[take])),
            tied=int(np.sum(last[take] == first[take])),
            first_higher=int(np.sum(last[take] < first[take])),
        )


def _cross(index, strategy, c, x, mass, w, missing):
    p = index.plan
    totals = p.by_run(c)
    earlier = p.by_run(x)
    exposed = totals > 0
    runs = len(totals)
    actions = len(c)
    hits = int(np.count_nonzero(earlier))
    affected = int(np.count_nonzero(x))
    start = p.offsets
    count = int(c.sum())
    onset = int(c[start].sum())
    crossing = int(x.sum())
    first = int(x[start].sum())
    weighted = x * w
    masked = strategy == "masked"
    windows = p.windows[strategy]["windows"]
    concentration = compare_mass(np.ones(actions), mass)
    return dict(
        actions=actions,
        runs=runs,
        windows=windows,
        occurrences=count,
        same=count - crossing,
        earlier=crossing,
        earlier_share=_ratio(crossing, count),
        affected_actions=affected,
        affected_action_share=_ratio(affected, actions),
        affected_runs=hits,
        affected_run_share=_ratio(hits, runs),
        mean_run_share=float((earlier[exposed] / totals[exposed]).mean())
        if exposed.any()
        else None,
        multi_windows=index.multi_windows if masked else 0,
        multi_handback_windows=index.multi_handback_windows if masked else 0,
        max_runs=index.max_runs if masked else int(windows > 0),
        onset_occurrences=onset,
        onset_earlier=first,
        onset_share=_ratio(first, onset),
        affected_onsets=int(np.count_nonzero(x[start])),
        mass=float(mass.sum()),
        earlier_mass=float(weighted.sum()),
        weighted_share=_ratio(float(weighted.sum()), float(mass.sum())),
        weighted_onset_share=_ratio(float(weighted[start].sum()), float(mass[start].sum())),
        missing_runs=runs - int(exposed.sum()),
        missing_actions=actions - int(np.count_nonzero(c)),
        missing_tasks=int(np.count_nonzero((p.task_sizes > 0) & (p.by_task(totals) == 0))),
        unreachable_mass=missing,
        hhi=concentration["hhi"],
        effective_actions=concentration["effective"],
    )


def _summarize(index, report, config):
    p = index.plan
    groups = [(dict(group=name), mask) for name, mask in index.groups()]
    tasks = [
        (dict(dataset=d, revision=v, task=t), p.task_ids == i)
        for i, (d, v, t) in enumerate(p.tasks)
    ]
    for strategy in config["strategies"]:
        c = p.counts[strategy]
        x = index.earlier if strategy == "masked" else np.zeros_like(c)
        weights = {}
        base = dict(horizon=p.horizon, strategy=strategy)
        for objective in config["objectives"]:
            key = dict(**base, objective=objective)
            w, missing = occurrence_weights(p, strategy, objective)
            weights[objective] = w
            mass = w * c
            cross = _cross(index, strategy, c, x, mass, w, missing)
            report["cross"].append(dict(**key, **cross))
            run_c = p.by_run(c)
            run_x = p.by_run(x)
            run_mass = p.by_run(mass)
            supported = p.by_run((c > 0).astype(np.int64))
            for label, selected in groups + tasks:
                totals = dict(
                    **key,
                    **label,
                    runs=int(selected.sum()),
                    actions=int(p.lengths[selected].sum()),
                    supported_runs=int(np.count_nonzero(run_c[selected])),
                    supported_actions=int(supported[selected].sum()),
                    occurrences=int(run_c[selected].sum()),
                    earlier=int(run_x[selected].sum()),
                    mass=float(run_mass[selected].sum()),
                )
                report["groups"].append(totals)
            for width in config["widths"]:
                for row in _paired(index, width, c, mass, groups + tasks):
                    report["tasks" if "task" in row else "paired"].append(dict(**key, **row))
        report["curves"].extend(
            dict(**base, **row)
            for row in _curves(index, c, x, weights, config["max_offset"], config["bins"])
        )


def analyze_events(
    traces,
    horizons=HORIZONS,
    *,
    strategies=FILTERS,
    objectives=(None, *OBJECTIVES),
    padding="clip",
    widths=WIDTHS,
    max_offset=100,
    bins=20,
):
    """Compute a portable study over Trace objects. None means ordinary occurrences."""
    traces = tuple(traces)
    config = dict(padding=padding, max_offset=max_offset, bins=bins)
    for name, values in (
        ("horizons", horizons),
        ("strategies", strategies),
        ("objectives", objectives),
        ("widths", widths),
    ):
        values = list(values)
        if not values or (
            name in ("horizons", "widths") and any(type(v) is not int or v <= 0 for v in values)
        ):
            raise ValueError("Choose nonempty settings and positive integer horizons and widths")
        config[name] = list(dict.fromkeys(values))
    if not set(config["strategies"]) <= set(FILTERS) or not set(config["objectives"]) <= {
        None,
        *OBJECTIVES,
    }:
        raise ValueError("Choose human target filters and supported objectives")
    report = dict(
        schema="chunkbias.events.v1",
        config=config,
        definitions=DEFINITIONS.copy(),
        curves=[],
        paired=[],
        cross=[],
        tasks=[],
        groups=[],
    )
    for k in config["horizons"]:
        index = EventExposure(ExposurePlan(traces, k, padding=padding))
        if "source" not in report:
            p = index.plan
            report["source"] = dict(
                tasks=[dict(dataset=d, revision=v, task=t) for d, v, t in p.tasks],
                episodes=index.episodes,
                clips=len(traces),
                frames=int(p.frames.sum()),
                unknown=p.unknown,
                actions=len(index.offset),
                runs=len(p.runs),
                singletons=int(np.sum(p.lengths == 1)),
                handbacks=int(np.sum(index.right == "policy")),
                episode_ends=int(np.sum(index.right == "episode")),
                episode_starts=int(np.sum(index.left == "episode")),
            )
        _summarize(index, report, config)
    return report


def write_csv(rows, stream):
    writer = csv.DictWriter(
        stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)


def write_events(report, destination):
    """Create a fresh directory. CSVs join to the settings and source in events.json."""
    root = Path(destination)
    root.mkdir(parents=True)
    for name in ("curves", "cross", "paired", "tasks", "groups"):
        with (root / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            write_csv(report[name], f)
    with (root / "events.json").open("x", encoding="utf-8", newline="") as f:
        json.dump(report, f, separators=(",", ":"), allow_nan=False)
