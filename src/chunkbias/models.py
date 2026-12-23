from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import pyarrow as pa


class Control(StrEnum):
    POLICY = "POLICY"
    HUMAN = "HUMAN"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Issue:
    code: str
    severity: str
    episode: int | None
    frames: list[int]
    explanation: str
    evidence: dict[str, Any]
    action: str


@dataclass(frozen=True)
class Window:
    episode: int
    start: int
    stop: int
    human_start: int
    human_stop: int
    labels: list[str]
    left_boundary: str
    right_boundary: str


@dataclass
class Episode:
    number: int
    rows: pa.Table
    meta: dict
    labels: list[dict]
    controls: list[Control]
    times: list[float]
    breaks: set[int]
    issues: list[Issue]
    clock: str
    runs: list[tuple[int, int]]
