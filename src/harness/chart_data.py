"""What the charts show: the result files under ``results/``, reduced to one Measurement per configuration.

Read from ``results/`` only, so the charts can be rebuilt on any machine from the repo.

- ``results/MACHINE_ID/*.json`` with ``kind: benchmark-run`` are local runs, one entry per Runtime.
- ``results/reference/*.json`` with ``kind: benchmark-run`` are Reference results (#8): the same
  shape, and the ``model`` field names the Reference model.
- ``kind: speed-run`` files (#10) hold speed measurements: one entry per Runtime and concurrency
  level, each with ``runtime``, ``concurrency`` and ``tokens_per_second``.

A configuration seen in several runs is shown once, from its largest problem selection (the full
split beats a Subset, a larger Subset beats a smaller one), the newest run on a tie. Ranges
(``range-a-b``) are not Subsets and are left out, and so is anything that is not the ``vendor``
Sampling profile, the pinned default.
"""

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

REFERENCE_DIR = "reference"
DEFAULT_SAMPLING = "vendor"


@dataclass(frozen=True)
class Configuration:
    """What one bar on a chart stands for: everything fixed about a run except the problems asked."""

    benchmark: str
    model: str
    runtime: str | None
    """None for a Reference model, which runs behind the Claude API, not a Runtime."""
    thinking_mode: str
    machine_id: str | None

    @property
    def is_reference(self) -> bool:
        return self.runtime is None


@dataclass(frozen=True)
class Measurement:
    configuration: Configuration
    selection: str
    questions: int
    correct: int
    accuracy: float
    truncated: int
    seconds_per_question: float | None
    started_at: datetime

    @property
    def day(self) -> date:
        return self.started_at.date()


@dataclass(frozen=True)
class SpeedMeasurement:
    runtime: str
    model: str
    concurrency: int
    tokens_per_second: float
    started_at: datetime
    machine_id: str | None


@dataclass(frozen=True)
class Results:
    measurements: list[Measurement]
    speed: list[SpeedMeasurement]


def load_results(results_dir: Path, machine_id: str | None = None) -> Results:
    """Every chartable result under ``results_dir``; ``machine_id`` keeps one machine's local runs only."""
    files = sorted(results_dir.rglob("*.json"))
    documents = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in files]
    measurements: list[Measurement] = []
    speed: list[SpeedMeasurement] = []
    for path, document in documents:
        reference = path.parent.name == REFERENCE_DIR
        if not reference and machine_id is not None and _machine_id(document) != machine_id:
            continue
        if document.get("kind") == "benchmark-run":
            measurements.extend(_benchmark_measurements(document, reference))
        elif document.get("kind") == "speed-run":
            speed.extend(_speed_measurements(document))
    return Results(measurements=best_per_configuration(measurements), speed=speed)


def best_per_configuration(measurements: Iterable[Measurement]) -> list[Measurement]:
    """One Measurement per configuration: the largest selection, then the newest run."""
    best: dict[Configuration, Measurement] = {}
    for m in measurements:
        current = best.get(m.configuration)
        if current is None or (m.questions, m.started_at) > (current.questions, current.started_at):
            best[m.configuration] = m
    return sorted(best.values(), key=_display_order)


def _display_order(m: Measurement) -> tuple[Any, ...]:
    c = m.configuration
    return (c.benchmark, c.is_reference, c.model, c.runtime or "", c.thinking_mode != "on", c.machine_id or "")


def _benchmark_measurements(document: dict[str, Any], reference: bool) -> list[Measurement]:
    benchmark = document.get("benchmark")
    sampling = document.get("sampling")
    if not isinstance(benchmark, dict) or not isinstance(sampling, dict):
        return []  # the earliest runs, before the Thinking mode and Sampling profile were pinned
    selection = benchmark.get("selection")
    if not selection or selection.startswith("range-") or sampling.get("profile") != DEFAULT_SAMPLING:
        return []
    started_at = datetime.fromisoformat(document["started_at"])
    measurements = []
    for entry in document.get("results", []):
        answered = entry.get("answered") or 0
        seconds = entry.get("performance", {}).get("generation_seconds")
        configuration = Configuration(
            benchmark=benchmark["name"],
            model=document["model"],
            runtime=None if reference else entry["runtime"],
            thinking_mode=document["thinking_mode"],
            machine_id=None if reference else _machine_id(document),
        )
        measurements.append(
            Measurement(
                configuration=configuration,
                selection=selection,
                questions=benchmark["questions"],
                correct=entry["correct"],
                accuracy=entry["accuracy"],
                truncated=entry.get("truncated", 0),
                seconds_per_question=seconds / answered if seconds and answered else None,
                started_at=started_at,
            )
        )
    return measurements


def _speed_measurements(document: dict[str, Any]) -> list[SpeedMeasurement]:
    started_at = datetime.fromisoformat(document["started_at"])
    return [
        SpeedMeasurement(
            runtime=entry["runtime"],
            model=document["model"],
            concurrency=entry["concurrency"],
            tokens_per_second=entry["tokens_per_second"],
            started_at=started_at,
            machine_id=_machine_id(document),
        )
        for entry in document.get("results", [])
        if entry.get("tokens_per_second") is not None
    ]


def _machine_id(document: dict[str, Any]) -> str | None:
    machine = document.get("machine")
    return machine.get("machine_id") if isinstance(machine, dict) else None
