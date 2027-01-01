"""User-selected contracts for paired objective comparisons."""

import argparse
import json
import math
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path

from .audit import audit, read_trace
from .exclusion import exclusion
from .partition import partition

ARMS = ("pooled", "window", "provided", "explicit")
LIMITS = ("source_tv", "occurrence_tv", "scale_delta", "focus")


class _Once(argparse.Action):
    """A second contract argument must never silently replace the first."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "specify only once")
        setattr(namespace, self.dest, values)


def options(commands):
    cmd = commands.add_parser(
        "audit", help="Compare loss coefficients on identical draws and final masks"
    )
    cmd.add_argument("dataset", type=Path, metavar="TRACE")
    cmd.add_argument("--json", action="store_true")
    cmd.add_argument("--slots", type=Path, help="New NDJSON file with every slot and coefficient")
    cmd.add_argument(
        "--require-provenance", action="store_true", help="Reject local-only source IDs"
    )
    cmd.add_argument("--reference", choices=ARMS, action=_Once)
    cmd.add_argument("--candidate", choices=ARMS, action=_Once)
    thresholds(cmd)
    cmd = commands.add_parser(
        "partition", help="Regroup the same draws under a declared outer reduction"
    )
    cmd.add_argument("dataset", type=Path, metavar="TRACE")
    cmd.add_argument("--json", action="store_true")
    cmd.add_argument(
        "--batch-size",
        type=int,
        required=True,
        action=_Once,
        help="Draws per update, keeping the short tail",
    )
    cmd.add_argument(
        "--accumulation",
        type=int,
        action=_Once,
        help="Local microbatches per full update (default 1)",
    )
    cmd.add_argument("--outer", choices=("mean", "sum", "valid"), required=True, action=_Once)
    cmd.add_argument(
        "--bucket", action="store_true", help="Stable sort by valid count before grouping"
    )
    cmd.add_argument(
        "--reducer",
        choices=ARMS[:3],
        action=_Once,
        help="Override the recorded reduction. Required for checks on unlabelled traces. "
        "Diagnostics without an observed rule default to pooled.",
    )
    thresholds(cmd)
    cmd = commands.add_parser(
        "exclude", help="Test target exclusion using nonnegative start weights"
    )
    cmd.add_argument("dataset", type=Path, metavar="TRACE")
    cmd.add_argument(
        "exclude", type=Path, metavar="ROWS", help="JSON array of [source, frame] pairs"
    )
    cmd.add_argument(
        "--complete",
        action="store_true",
        help="Attest complete enumeration of eligible starts and masks",
    )
    cmd.add_argument(
        "--max-collateral",
        type=int,
        action=_Once,
        help="Maximum desired rows lost to exact exclusion",
    )
    cmd.add_argument(
        "--max-residual",
        type=float,
        action=_Once,
        help="Maximum unwanted share after zeroing marked starts under unit window weights",
    )
    cmd.add_argument(
        "--unit-windows",
        action="store_true",
        help="Confirm the residual check replaces any recorded objective with unit window weights",
    )
    cmd.add_argument("--json", action="store_true")


def thresholds(cmd):
    for key in LIMITS:
        cmd.add_argument(
            "--max-" + key.replace("_", "-"),
            type=float,
            action=_Once,
            help="Maximum absolute scale difference"
            if key == "scale_delta"
            else "Maximum candidate focus share"
            if key == "focus"
            else "Maximum normalized TV",
        )


def gate(report, args, reference, candidate):
    gates = {k: args["max_" + k] for k in LIMITS if args["max_" + k] is not None}
    if not gates and not (reference or candidate):
        return
    if gates and report.get("schedule", {}).get("reducer_source") == "default":
        raise ValueError("Partition checks require an observed reduction or an explicit --reducer")
    if not reference or not candidate or reference == candidate:
        raise ValueError("Choose distinct --reference and --candidate for checks")
    arms = report["objectives"]
    if reference not in arms or candidate not in arms:
        raise ValueError("Requested objective unavailable on this trace")
    pairs = report["comparisons"]
    diff = pairs.get(f"{reference}_to_{candidate}") or pairs[f"{candidate}_to_{reference}"]
    failures = []
    for key, limit in gates.items():
        if not math.isfinite(limit) or limit < 0 or (key != "scale_delta" and limit > 1):
            raise ValueError(f"Invalid {key} threshold")
        if key == "focus" and not report["focus_rows"]:
            raise ValueError("A focus check needs a nonempty declared focus")
        value = arms[candidate]["focus_share"] if key == "focus" else diff[key]
        if value is None:
            raise ValueError(f"Undefined {key} with zero total coefficient")
        if abs(value) > limit:
            failures.append(key)
    report["check"] = dict(
        reference=reference,
        candidate=candidate,
        limits=gates,
        failures=failures,
        example=diff["example"],
    )


def fmt(x):
    return "undefined" if x is None else f"{x:.8g}"


def summary(report):
    if report["observed"]:
        print("Recorded reduction", report["observed"])
    if "schedule" in report:
        schedule = report["schedule"]
        print(f"Comparing {schedule['reducer']} on both schedules ({schedule['reducer_source']})")
    print(
        f"{report['draws']} draws in {report['groups']} groups | {report['active_slots']} active slots | "
        f"{report['absent']} absent rows | {report['inactive_only']} masked only | {report['provenance']} IDs"
    )
    for name, arm in report["objectives"].items():
        print(
            f"{name}  total {fmt(arm['total'])}  focus {fmt(arm['focus_share'])}  "
            f"active rows with zero mass {arm['zero_active']}  loss {fmt(arm['loss'])}"
        )
    for pair in report["comparisons"].values():
        print(
            f"{pair['reference']} -> {pair['candidate']}  source TV {fmt(pair['source_tv'])}  "
            f"occurrence TV {fmt(pair['occurrence_tv'])}  hidden {fmt(pair['hidden_tv'])}  "
            f"scale change {fmt(pair['scale_delta'])}"
        )
        x = pair["example"]
        if x:
            c = x["coefficients"]
            print(
                f"  group {x['group']} draw {x['draw']} start {x['start']} slot {x['slot']} "
                f"-> {x['source']} frame {x['frame']}  {fmt(c[pair['reference']])} -> {fmt(c[pair['candidate']])}"
            )
    if "check" in report and report["check"]["limits"]:
        print(
            "Failed " + ", ".join(report["check"]["failures"])
            if report["check"]["failures"]
            else "Passed"
        )
    else:
        print("Diagnostic only. No limits requested.")


def run(command, path, as_json, args):
    target = args.get("slots")
    with (
        read_trace(path) as data,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", dir=target.parent)
        if target
        else nullcontext() as f,
    ):

        def write(slot):
            print(json.dumps(slot, allow_nan=False), file=f)

        if command == "exclude":
            return support(data, args, as_json)
        if command == "partition":
            report = partition(
                data,
                **{
                    k: args[k]
                    for k in ("reducer", "batch_size", "accumulation", "outer", "bucket")
                    if args[k] is not None
                },
            )
            gate(report, args, report["schedule"]["reducer"], "scheduled")
        else:
            if args["require_provenance"] and (not isinstance(data, dict) or "origins" not in data):
                raise ValueError("Original source registry required")
            report = audit(data, emit=write if f else None)
            gate(report, args, args["reference"], args["candidate"])
            if f:
                f.seek(0)
                with target.open("x", encoding="utf-8") as out:
                    shutil.copyfileobj(f, out)
    if as_json:
        print(json.dumps(report, allow_nan=False))
    else:
        summary(report)
    return int(bool(report.get("check", {}).get("failures")))


def support(data, args, as_json):
    rows = json.loads(args["exclude"].read_text(encoding="utf-8-sig"))
    result = exclusion(data, rows, complete=args["complete"])
    failures = []
    limit = args["max_collateral"]
    if limit is not None:
        if limit < 0 or not args["complete"]:
            raise ValueError(
                "Collateral gate requires a nonnegative limit and --complete enumeration"
            )
        if result["collateral"] > limit:
            failures.append("collateral")
    threshold = args["max_residual"]
    if threshold is not None:
        counterfactual = result["observed"] not in (None, "window") or (
            result["observed"] is None and result["replaced_weights"]
        )
        if counterfactual and not args["unit_windows"]:
            raise ValueError(
                "Residual checks use equal windows and replace supplied coefficients. "
                "Use --unit-windows to confirm this counterfactual."
            )
        share = result["rules"]["zero_starts"]["unwanted_share"]
        if not 0 <= threshold <= 1 or share is None:
            raise ValueError("Residual gate needs positive mass and a limit in [0,1]")
        if share > threshold:
            failures.append("residual")
    result["failures"] = failures
    result["limits"] = {
        k: v for k, v in (("collateral", limit), ("residual", threshold)) if v is not None
    }
    if as_json:
        print(json.dumps(result, allow_nan=False))
    else:
        print(
            "Equal-window interventions with unit baseline weights. Recorded reduction",
            result["observed"] or "unspecified",
        )
        print(
            f"{result['scope']} | preserve all reachable desired rows {result['feasible']} | "
            f"maximum retained {result['max_retained']} | collateral {result['collateral']}"
        )
        for rule, r in result["rules"].items():
            print(
                f"{rule}  unwanted share {fmt(r['unwanted_share'])}  marked hit {r['hit']}  "
                f"retained {r['retained']}  total {fmt(r['total'])}"
            )
        if failures:
            print("Failed " + ", ".join(failures))
        elif result["limits"]:
            print("Passed")
        else:
            print("Diagnostic only. No limits requested.")
    return int(bool(failures))
