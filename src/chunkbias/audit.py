"""Direct coefficients of matched temporal errors, in the original source coordinates."""

import hashlib
import heapq
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path

import numpy as np


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key {key!r}")
        result[key] = value
    return result


def _float(token):
    # A nonzero serialized weight must not silently become a zero-weight draw.
    value = float(token)
    if value == 0 and token.lower().partition("e")[0].strip("-0."):
        raise ValueError("Trace number underflows floating-point range")
    return value


@contextmanager
def read_trace(path: Path):
    """JSON object or a header followed by one group array per NDJSON line."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique, parse_float=_float)
    with path.open(encoding="utf-8-sig") as f:
        if path.suffix in (".ndjson", ".jsonl"):
            header = decoder.decode(f.readline())
            if not isinstance(header, dict) or "groups" in header or "group_count" not in header:
                raise ValueError("Expected a trace header with group_count")
            header["groups"] = map(decoder.decode, f)
            yield header
        else:
            yield decoder.decode(f.read())


def _fields(obj, allowed, name):
    if not isinstance(obj, dict):
        raise ValueError(f"Expected {name} object")
    extra = obj.keys() - set(allowed.split())
    if extra:
        raise ValueError(f"Unsupported {name} fields {extra}")


def _number(x, name, *, signed=False):
    if type(x) not in (int, float) or not math.isfinite(x) or (not signed and x < 0):
        raise ValueError(f"Invalid {name} {x!r}")
    return float(x)


def _integer(x, minimum=0):
    return type(x) is int and x >= minimum


def _label(x):
    return isinstance(x, str) and bool(x.strip())


def _row(lengths, key):
    if not isinstance(key, (list, tuple)) or len(key) != 2:
        raise ValueError("Expected a [source, frame] pair")
    src, t = key
    if not _label(src) or src not in lengths or not _integer(t) or t >= lengths[src]:
        raise ValueError(f"Unknown source or invalid frame {key!r}")
    return src, t


def region(lengths, rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of source rows")
    result = {_row(lengths, key) for key in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate region row")
    return result


def validate_header(data):
    _fields(
        data, "schema lengths origins focus groups scales group_count dimensions observed", "trace"
    )
    if data.get("schema", "chunkbias.trace/1") != "chunkbias.trace/1":
        raise ValueError("Unsupported trace schema")
    if "observed" in data and data["observed"] not in ("pooled", "window", "provided", "explicit"):
        raise ValueError("Unknown observed reduction")
    lengths = data.get("lengths")
    if (
        not isinstance(lengths, dict)
        or not lengths
        or any(not _label(src) or not _integer(n, 1) for src, n in lengths.items())
    ):
        raise ValueError("Expected positive source episode lengths")
    if "origins" in data:
        origins = data["origins"]
        if not isinstance(origins, dict) or origins.keys() != lengths.keys():
            raise ValueError("Provide provenance for every source")
        seen = set()
        for origin in origins.values():
            _fields(origin, "dataset revision task episode", "origin")
            key = tuple(origin.get(k) for k in ("dataset", "revision", "task", "episode"))
            if not (
                all(map(_label, key[:2]))
                and key[1].strip() not in ("main", "master")
                and isinstance(key[2], str)
                and _integer(key[3])
            ):
                raise ValueError("Missing original dataset, revision, task or episode")
            if key in seen:
                raise ValueError("Repeated origin must use a single source key")
            seen.add(key)
    groups = data.get("groups")
    if not isinstance(groups, (list, Iterator)):
        raise ValueError("Expected groups")
    count = data.get("group_count", len(groups) if isinstance(groups, list) else None)
    if not _integer(count, 1) or not _integer(data.get("dimensions", 1), 1):
        raise ValueError("Expected positive group_count and fixed action dimensions")
    if "scales" in data:
        scales = data["scales"]
        if not isinstance(scales, list) or len(scales) != count:
            raise ValueError("Require an absolute outer scale for every group")
        for scale in scales:
            _number(scale, "outer scale")
    return count, region(lengths, data.get("focus", []))


def validated_groups(data, count):
    """Check final masks and all IDs, including inactive copies. Preserve draw order."""
    mode = None
    seen = 0
    for seen, group in enumerate(data["groups"], 1):
        if seen > count or not isinstance(group, list) or not group:
            raise ValueError(f"Unexpected or empty group {seen - 1}")
        for sample in group:
            _fields(sample, "source start ids mask weight errors explicit offsets", "draw")
            src = sample.get("source")
            _row(data["lengths"], (src, sample.get("start")))
            ids = sample.get("ids")
            if not isinstance(ids, list) or not ids:
                raise ValueError("Expected nonempty target ids")
            fields = sample.keys() & {"weight", "errors", "explicit"}
            if mode is None:
                mode = fields
                if (data.get("observed") == "provided" and "weight" not in mode) or (
                    data.get("observed") == "explicit" and "explicit" not in mode
                ):
                    raise ValueError("Missing inputs for observed reduction")
            if mode != fields:
                raise ValueError("Provide weights, errors or explicit coefficients for every draw")
            if "weight" in sample:
                _number(sample["weight"], "sample weight")
            for k in ("mask", "offsets", "errors", "explicit"):
                if k == "mask" or k in sample:
                    if not isinstance(sample.get(k), list) or len(sample[k]) != len(ids):
                        raise ValueError(f"Invalid {k} shape")
            for j, (t, active) in enumerate(zip(ids, sample["mask"], strict=True)):
                if type(active) is not bool:
                    raise ValueError("Expected Boolean mask")
                if active or t is not None:
                    _row(data["lengths"], (src, t))
                if "offsets" in sample and type(sample["offsets"][j]) is not int:
                    raise ValueError("Expected integer offsets")
                if "errors" in sample:
                    _number(sample["errors"][j], "error", signed=True)
                if "explicit" in sample:
                    value = _number(sample["explicit"][j], "explicit coefficient")
                    if not active and value:
                        raise ValueError("Explicit coefficient on a masked slot")
        yield group
    if seen != count:
        raise ValueError(f"Expected {count} groups, read {seen}")


def coefficients(valid, total, size, scale, weight=None):
    """Coefficient per active slot. Accept scalars or broadcastable NumPy counts.

    valid counts one draw, total and size count active slots and draws in its group.
    The caller supplies the outer scalar and omits inactive slots.
    """
    maximum = max if isinstance(valid, int) else np.maximum
    pooled = scale / maximum(total, 1)
    window = scale / (size * maximum(valid, 1))
    result = {"pooled": pooled, "window": window}
    if weight is not None:
        result["provided"] = window * weight
    return result


def _compare(names, a, b, totals, masses, histogram, witness):
    i, j = names.index(a), names.index(b)
    x, y = totals[a], totals[b]
    example = witness.get((a, b))
    result = dict(
        reference=a,
        candidate=b,
        scale_delta=y - x,
        source_tv=None,
        occurrence_tv=None,
        hidden_tv=None,
        example=example,
        source_deltas=[],
    )
    if x and y:

        def delta(values):
            return values[j] / y - values[i] / x

        occurrence = min(1.0, math.fsum(n * abs(delta(v)) for v, n in histogram.items()) / 2)
        source = math.fsum(abs(delta(v)) for v in masses.values()) / 2
        # Summing in source order can differ by a few ulps from occurrence order.
        result.update(
            occurrence_tv=occurrence,
            source_tv=min(source, occurrence),
            hidden_tv=max(0.0, occurrence - source),
        )
        changed = ((delta(v), key) for key, v in masses.items() if delta(v))
        for d, (src, t) in heapq.nlargest(5, changed, key=lambda kv: abs(kv[0])):
            v = masses[src, t]
            result["source_deltas"].append(
                dict(source=src, frame=t, delta=d, reference_mass=v[i], candidate_mass=v[j])
            )
    return result


def audit(data: dict, *, emit: Callable[[dict], None] | None = None) -> dict:
    """Audit a single matched stream. emit receives each slot including masked ones."""
    return _audit(data, emit=emit, alternative=None)


def _audit(data, *, emit, alternative):
    count, focus = validate_header(data)
    registry = data["lengths"]
    histogram = Counter()
    active = Counter()
    starts = Counter()
    observed = set()
    masses = {}
    losses = defaultdict(float)
    witness = {}
    digest = hashlib.sha256()
    ordinal = slots = empty = zero_weight = 0
    names = []
    for g, group in enumerate(validated_groups(data, count)):
        scale = data["scales"][g] if "scales" in data else 1 / count
        counts = [sum(s["mask"]) for s in group]
        total = sum(counts)
        digest.update(json.dumps([scale, group], sort_keys=True, separators=(",", ":")).encode())
        for i, (s, v) in enumerate(zip(group, counts, strict=True)):
            src, start = s["source"], s["start"]
            starts[src, start] += 1
            empty += v == 0
            weight = s.get("weight")
            if weight == 0:
                zero_weight += v
            local = coefficients(v, total, len(group), scale, weight)
            if (
                v
                and scale
                and (
                    not local["pooled"] or not local["window"] or (weight and not local["provided"])
                )
            ):
                raise ValueError("Active coefficient underflow")
            if alternative is not None:
                reducer, values_by_draw, new_group = alternative
                local = {reducer: local[reducer], "scheduled": float(values_by_draw[ordinal])}
                if v and reducer == "provided" and weight and not local["scheduled"]:
                    raise ValueError("Scheduled coefficient underflow")
            if not names:
                names = list(local)
                if "explicit" in s and alternative is None:
                    names.append("explicit")
                if "errors" in s:
                    losses.update(dict.fromkeys(names, 0.0))
                pairs = list(combinations(names, 2))
            for j, (t, use) in enumerate(zip(s["ids"], s["mask"], strict=True)):
                slots += 1
                key = src, t
                if t is not None:
                    observed.add(key)
                if not use and emit is None:
                    continue
                if "explicit" in s and alternative is None:
                    local["explicit"] = scale * s["explicit"][j]
                    if scale and s["explicit"][j] and not local["explicit"]:
                        raise ValueError("Explicit coefficient underflow")
                values = tuple(local.values()) if use else (0.0,) * len(names)
                if use:
                    active[key] += 1
                    histogram[values] += 1
                    if key not in masses:
                        masses[key] = [0.0] * len(names)
                    row = masses[key]
                    for k, value in enumerate(values):
                        row[k] += value
                        if "errors" in s:
                            losses[names[k]] += value * s["errors"][j]
                if emit is not None or (
                    len(witness) < len(pairs)
                    and any((a, b) not in witness and local[a] != local[b] for a, b in pairs)
                ):
                    slot = dict(
                        group=g,
                        sample=i,
                        draw=ordinal,
                        source=src,
                        origin=data.get("origins", {}).get(src),
                        start=start,
                        slot=j,
                        offset=s["offsets"][j] if "offsets" in s else j,
                        frame=t,
                        active=use,
                        weight=weight,
                        valid=v,
                        batch_valid=total,
                        batch_size=len(group),
                        outer_scale=scale,
                        coefficients=dict(zip(names, values, strict=True)),
                    )
                    if "errors" in s:
                        slot["error"] = s["errors"][j]
                    if alternative is not None:
                        slot["scheduled_group"] = int(new_group[ordinal])
                    for a, b in pairs:
                        if use and local[a] != local[b]:
                            witness.setdefault((a, b), slot)
                    if emit:
                        emit(slot)
            ordinal += 1

    objectives = {}
    totals = {}
    for i, name in enumerate(names):
        mass = totals[name] = math.fsum(v[i] * n for v, n in histogram.items())
        absolute = min(mass, math.fsum(masses[k][i] for k in focus if k in masses))
        positive = sum(v[i] > 0 for v in masses.values())
        if not all(math.isfinite(v) for v in (mass, absolute, losses.get(name, 0))):
            raise ValueError("Nonfinite coefficient or loss")
        objectives[name] = dict(
            total=mass,
            focus_mass=absolute,
            focus_share=absolute / mass if mass else None,
            positive=positive,
            zero_active=len(active) - positive,
            unsupported=sum(registry.values()) - positive,
            zero_examples=[
                list(k) for k in heapq.nsmallest(5, (k for k, v in masses.items() if not v[i]))
            ],
            loss=losses.get(name),
        )
    comparisons = {
        f"{a}_to_{b}": _compare(names, a, b, totals, masses, histogram, witness) for a, b in pairs
    }
    return dict(
        schema="chunkbias.audit/1",
        observed=data.get("observed"),
        groups=count,
        draws=ordinal,
        slots=slots,
        dimensions=data.get("dimensions"),
        provenance="original" if "origins" in data else "local",
        origins=data.get("origins"),
        group_sha256=digest.hexdigest(),
        outer="explicit" if "scales" in data else "equal_mean",
        distinct_starts=len(starts),
        empty_draws=empty,
        zero_weight_slots=zero_weight,
        active_slots=active.total(),
        inactive_slots=slots - active.total(),
        active_rows=len(active),
        inactive_only=len(observed) - len(active),
        absent=sum(registry.values()) - len(observed),
        repeated=sum(n > 1 for n in active.values()),
        focus_rows=len(focus),
        focus_starts=sum(starts[k] for k in focus),
        objectives=objectives,
        comparisons=comparisons,
    )
