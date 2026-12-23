"""Explicit mappings only. Unknown is a barrier, never a default negative."""

from dataclasses import dataclass

import pyarrow as pa

from .models import Control
from .source import Source

FLAGS = (
    "intervention",
    "human_intervention",
    "is_intervention",
    "complementary_info.is_intervention",
)
SEGMENT = "intervention_segment_index"
CONTROL = "control_source"
SOURCES = {"policy": Control.POLICY, "human": Control.HUMAN, "intervention": Control.HUMAN}
BASE = ("episode_index", "frame_index", "timestamp", "task_index", "index")


@dataclass(frozen=True)
class Adapter:
    name: str
    flag: str | None
    labels: list[str]

    def authority(self, row: dict, inside: bool | None) -> Control:
        if self.flag:
            value = row[self.flag]
            if isinstance(value, list) and len(value) == 1:
                value = value[0]
            if value in (0, 1):
                return Control.HUMAN if value == 1 else Control.POLICY
            return Control.UNKNOWN
        if self.name == "ranges":
            return (
                Control.UNKNOWN if inside is None else (Control.HUMAN if inside else Control.POLICY)
            )
        value = row[CONTROL]
        return SOURCES.get(value, Control.UNKNOWN) if isinstance(value, str) else Control.UNKNOWN


def detect(src: Source, flag: str | None = None, ranges: bool = False) -> Adapter:
    names = src.schema.names
    if CONTROL in names and not (
        pa.types.is_string(src.schema.field(CONTROL).type)
        or pa.types.is_large_string(src.schema.field(CONTROL).type)
        or pa.types.is_null(src.schema.field(CONTROL).type)
    ):
        raise ValueError("Expected scalar strings in control_source")
    candidates = [k for k in FLAGS if k in names]
    if flag and ranges:
        raise ValueError("Choose either --flag or --ranges")
    if ranges and any(k != "intervention" for k in candidates):
        raise ValueError("Cannot override alternate flag columns with --ranges. Choose --flag")
    if ranges:
        name = "ranges"
    elif flag:
        if flag in (*BASE, SEGMENT, CONTROL):
            raise ValueError(
                "Choose a binary human-control flag, not an index, clock or authority string"
            )
        if flag not in names:
            raise ValueError(f"Missing --flag column {flag}")
        name = "explicit"
    elif len(candidates) > 1:
        raise ValueError(
            f"Multiple possible flags {candidates}. Choose --flag after checking semantics"
        )
    elif candidates:
        flag = candidates[0]
        dtype = src.schema.field(flag).type
        if flag == "intervention" and pa.types.is_boolean(dtype):
            name = "boden" if {SEGMENT, CONTROL} <= set(names) else "dagger"
        elif (
            flag == "human_intervention"
            and pa.types.is_boolean(dtype)
            and (
                src.features.get(flag, {}).get("names") == ["is_human_intervention"]
                and "policy_action" in names
            )
        ):
            name = "human_intervention"
        else:
            raise ValueError(f"Confirm that 1 means human and 0 policy with --flag {flag}")
    elif CONTROL in names:
        name = "control_source"
    else:
        raise ValueError(
            "No unambiguous authority. Specify --flag COLUMN or --ranges (inclusive ends)"
        )
    labels = list(dict.fromkeys(k for k in [flag, *candidates, CONTROL, SEGMENT] if k in names))
    return Adapter(name, flag, labels)
