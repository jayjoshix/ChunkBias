"""Independent, literal forward slices for the pinned translation experiments."""

import csv
import gzip
import json
import math
from bisect import bisect_left
from collections import Counter

import numpy as np


def literal(tasks, horizons):
    """Byte strings encode the reference and moved masks independently of Trace."""
    rows = {}
    clusters = []
    for task, episodes in tasks.items():
        for _, n, runs in episodes:
            original = bytearray(n)
            for a, b in runs:
                original[a:b] = bytes([1]) * (b - a)
            if not any(original) or original[0] or original[-1]:
                continue
            cluster = []
            human = [i for i, v in enumerate(original) if v]
            for shift in (-1, 1):
                moved = [i + shift for i in human]
                # One byte per target. 0 absent, 1 human lost, 2 policy added, 3 shared.
                labels = original.copy()
                for i in moved:
                    labels[i] += 2
                for mode, starts in (("coupled", moved), ("mask", human), ("starts", moved)):
                    for k in horizons:
                        r = rows.setdefault((task, mode, k, shift), Counter())
                        slots = wrong = empty = shared = 0
                        hp = ph = pp = 0
                        mass = 0.0
                        reached = bytearray(n)
                        for s in starts:
                            window = labels[s : s + k]
                            bad = window.count(2) if mode != "starts" else 0
                            both = window.count(3)
                            count = both + bad + (window.count(1) if mode == "starts" else 0)
                            slots += count
                            wrong += bad
                            if original[s]:
                                shared += count if mode == "starts" else both
                                hp += bad
                            else:
                                ph += count - bad
                                pp += bad
                            if not count:
                                empty += 1
                            if bad:
                                mass += bad / count
                            # A selected target is reachable iff it lies in a sampled window.
                            if mode == "mask":
                                reached[s : s + k] = b"\1" * len(window)
                        if mode == "mask":
                            exposed = [t for t in moved if reached[t]]
                        elif mode == "starts":
                            exposed = [
                                t
                                for t in human
                                if 2 in labels[max(0, t - k + 1) : t + 1]
                                or 3 in labels[max(0, t - k + 1) : t + 1]
                            ]
                        else:
                            exposed = moved
                        r.update(
                            new_hp=hp,
                            new_ph=ph,
                            new_pp=pp,
                            introduced=hp + ph + pp,
                            episodes=1,
                            runs=len(runs),
                            human=len(human),
                            retained=slots,
                            incorrect=wrong,
                            empty=empty,
                            shared=shared,
                            window_bad=mass,
                            exposed=len(exposed),
                            policy_exposed=sum(not original[t] for t in exposed),
                        )
                        if mode == "coupled" and k == 100:
                            cluster.append((wrong, slots, mass, len(starts)))
            if cluster:
                clusters.append(cluster)
    for (_, mode, k, d), r in list(rows.items()):
        rows.setdefault(("ALL", mode, k, d), Counter()).update(r)
    return rows, clusters


def boundary_groups(tasks, rows, k=100):
    """Attribute new pairs to the original run of the translated target.

    Before translation, only a first (early) or last (late) endpoint
    can move onto policy. Count such endpoints by binary search.
    """
    groups = {}
    for episodes in tasks.values():
        for _, n, runs in episodes:
            if not runs or runs[0][0] == 0 or runs[-1][1] == n:
                continue
            times = [t for a, b in runs for t in range(a, b)]
            for d, endpoints in [(-1, [a for a, b in runs]), (1, [b - 1 for a, b in runs])]:
                for j, (a, b) in enumerate(runs):
                    gap = a - runs[j - 1][1] if j else math.inf
                    following = runs[j + 1][0] - b if j + 1 < len(runs) else math.inf
                    isolated = min(gap, following) >= k - 1
                    t = endpoints[j]
                    policy = bisect_left(times, t + 1) - bisect_left(times, t - k + 1)
                    pp = j + 1 - bisect_left(endpoints, t - k + 1)
                    from_policy = sum(max(0, min(b, s + k) - max(a, s)) for s in endpoints[: j + 1])
                    labels = [
                        "all",
                        "short" if b - a < k else "long",
                        "first" if not j else "near" if gap < k - 1 else "far",
                    ]
                    if isolated:
                        labels.append("isolated")
                    for label in labels:
                        groups.setdefault((label, d), Counter()).update(
                            runs=1,
                            human=b - a,
                            new_hp=policy - pp,
                            new_ph=from_policy - pp,
                            new_pp=pp,
                        )
    for row in rows:
        if (
            row["scope"] == "pooled"
            and row["mode"] == "coupled"
            and row["horizon"] == k
            and row["shift"]
        ):
            for field, value in groups["all", row["shift"]].items():
                if row[field] != value:
                    raise ValueError(f"Boundary analysis differs for {field}")
    return [dict(group=g, shift=d, horizon=k, **c) for (g, d), c in groups.items()]


def bootstrap(clusters):
    """Paired resampling of complete original episodes, including all runs and windows."""
    data = np.asarray(clusters)
    rng = np.random.default_rng(2026)
    samples = []
    for _ in range(2000):
        total = data[rng.integers(len(data), size=len(data))].sum(axis=0)
        rates = total[:, ::2] / total[:, 1::2]
        samples.append(rates[1] / rates[0])
    return np.percentile(samples, [2.5, 97.5], axis=0).T.tolist()


def check_reference(root, tasks, rows):
    with gzip.open(root / "bodenai_ranges.json.gz") as stream:
        assert json.load(stream) == tasks
    with (root / "timing.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert len({(r["task"], r["horizon"]) for r in table}) == len(table) == 70
    for r in table:
        for shift, key in [(-1, "early"), (1, "late")]:
            obs = rows[r["task"], "coupled", int(r["horizon"]), shift]
            for a, b in zip(
                ("episodes", "runs", "human", "retained", "incorrect"),
                ("episodes", "runs", "human", "slots", key),
                strict=True,
            ):
                assert obs[a] == int(r[b]), (r, a, obs)
    with (root / "weighting.csv").open() as stream:
        weights = list(csv.DictReader(stream))
    assert sorted(int(r["shift"]) for r in weights) == [-1, 1]
    for r in weights:
        obs = rows["ALL", "coupled", 100, int(r["shift"])]
        for key, val in dict(
            retained_slots=obs["retained"],
            wrong_slots=obs["incorrect"],
            equal_occurrence_fraction=obs["incorrect"] / obs["retained"],
            equal_window_fraction=obs["window_bad"] / obs["human"],
            equal_selected_source_fraction=obs["policy_exposed"] / obs["exposed"],
        ).items():
            assert math.isclose(val, float(r[key]), rel_tol=1e-12), (r, key, val)


def verify(tasks, report, reference=None):
    if not __debug__:
        raise ValueError("Reproduction requires assertions enabled")
    rows, clusters = literal(tasks, report["settings"]["horizons"])
    if reference:
        check_reference(reference, tasks, rows)
    for result in report["rows"]:
        if not result["shift"]:
            continue
        key = (result["task"] or "ALL", result["mode"], result["horizon"], result["shift"])
        oracle = rows.pop(key)
        for field, value in oracle.items():
            if field == "window_bad":
                assert math.isclose(result[field], value, rel_tol=1e-12), (key, field)
            else:
                assert result[field] == value, (key, field)
    assert not rows
    return dict(zip(("occurrence", "window"), bootstrap(clusters), strict=True))
