"""The harness side of the Run monitor's file contract (ADR-0005, ``docs/run-monitor.md``).

A Measurement session writes three files under ``runs/MACHINE_ID/SESSION_ID/session/``:

- ``plan.json``: the Run plan, written once when the session is first started and never
  replaced, so a monitor reading it can never block the harness.
- ``events.jsonl``: what happened, one JSON object per line, appended.
- ``machine.jsonl``: machine-state samples every few seconds, appended. They are also the
  heartbeat: a session with no sample for ``HEARTBEAT_TIMEOUT_S`` and no ``session_ended``
  event was interrupted.

The monitor only reads these files. Writing them must never stop a run: a write that fails
is reported once through ``warn`` and otherwise ignored.
"""

import json
import statistics
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CONTRACT_VERSION = 1
SESSION_DIR = "session"
PLAN_FILE = "plan.json"
EVENTS_FILE = "events.jsonl"
MACHINE_FILE = "machine.jsonl"

HEARTBEAT_SECONDS = 5.0
HEARTBEAT_TIMEOUT_S = 30.0

# Why a session ended; anything without a session_ended event and without a heartbeat is interrupted too.
COMPLETED = "completed"
INTERRUPTED = "interrupted"
RUNTIME_LOST = "runtime_lost"
CRASHED = "crashed"

MachineSampler = Callable[[], dict[str, Any]]


def utc_now() -> datetime:
    return datetime.now(UTC)


def no_machine_state() -> dict[str, Any]:
    """A sampler with nothing to report: the samples still serve as the heartbeat."""
    return {}



@dataclass(frozen=True)
class PlannedConfiguration:
    """One Run configuration of the Run plan, with its ordered Work items."""

    id: str
    settings: dict[str, Any]
    items: Sequence[str]
    item_estimate_seconds: float
    """The kind of work's rough per-item duration, used before anything is measured."""
    prior_key: dict[str, Any] = field(default_factory=dict)
    """The settings an earlier result of this machine must share to serve as a prior."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "settings": self.settings,
            "items": list(self.items),
            "item_estimate_seconds": self.item_estimate_seconds,
            "prior_key": self.prior_key,
        }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every complete line of a JSON-lines file; a line cut short by a kill is dropped."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    records = []
    for line in lines[:-1]:
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


class MeasurementSession:
    """Writes one Measurement session's contract files."""

    def __init__(
        self,
        directory: Path,
        *,
        wall_clock: Callable[[], datetime] = utc_now,
        warn: Callable[[str], None] = lambda line: None,
    ) -> None:
        self.directory = directory
        self._clock = wall_clock
        self._warn = warn
        self._warned = False
        self._lock = threading.Lock()
        self._reported: set[tuple[str, str]] = {
            (e["configuration"], e["item"])
            for e in read_jsonl(directory / EVENTS_FILE)
            if e.get("type") in ("item_finished", "item_failed")
        }

    @classmethod
    def start(
        cls,
        directory: Path,
        *,
        session_id: str,
        kind: str,
        title: str,
        command: str,
        machine_id: str,
        configurations: Sequence[PlannedConfiguration],
        resumable: bool = True,
        wall_clock: Callable[[], datetime] = utc_now,
        warn: Callable[[str], None] = lambda line: None,
    ) -> "MeasurementSession":
        """Open the session, writing its Run plan if this is its first start.

        ``resumable`` says whether ``command`` continues the session where it stopped, or starts
        the work again from the beginning (``speed``, ``features``).
        """
        session = cls(directory, wall_clock=wall_clock, warn=warn)
        plan_path = directory / PLAN_FILE
        if not plan_path.exists():
            plan = {
                "contract_version": CONTRACT_VERSION,
                "session_id": session_id,
                "kind": kind,
                "title": title,
                "command": command,
                "resumable": resumable,
                "machine_id": machine_id,
                "created_at": wall_clock().isoformat(),
                "configurations": [c.to_dict() for c in configurations],
            }
            session._guarded(lambda: _write_new(plan_path, json.dumps(plan, indent=2, ensure_ascii=False) + "\n"))
        session.event("session_started")
        return session

    def reported(self, configuration: str, item: str) -> bool:
        """Whether this Work item's outcome is already in the events, e.g. from before a resume."""
        return (configuration, item) in self._reported

    def event(self, kind: str, **fields: Any) -> None:
        record = {"t": self._clock().isoformat(), "type": kind, **fields}
        if kind in ("item_finished", "item_failed"):
            self._reported.add((fields["configuration"], fields["item"]))
        self._append(EVENTS_FILE, record)

    def item_finished(
        self,
        configuration: str,
        item: str,
        *,
        seconds: float,
        metrics: dict[str, Any],
        from_journal: bool = False,
    ) -> None:
        extra = {"from_journal": True} if from_journal else {}
        self.event("item_finished", configuration=configuration, item=item, seconds=seconds, metrics=metrics, **extra)

    def sample(self, sampler: MachineSampler) -> None:
        """Write one machine-state sample; a failing sampler still writes the heartbeat."""
        try:
            state = sampler()
        except Exception:  # noqa: BLE001 - a broken sensor must never stop a run
            state = {}
        self._append(MACHINE_FILE, {"t": self._clock().isoformat(), **state})

    @contextmanager
    def heartbeat(self, sampler: MachineSampler, interval: float = HEARTBEAT_SECONDS) -> Iterator[None]:
        """Sample the machine now and then every ``interval`` seconds in the background."""
        self.sample(sampler)
        stop = threading.Event()

        def beat() -> None:
            # Keep to the interval even when a sample itself takes time (nvidia-smi can take a second).
            due = time.monotonic() + interval
            while not stop.wait(max(0.0, due - time.monotonic())):
                due += interval
                self.sample(sampler)

        thread = threading.Thread(target=beat, name="measurement-session-heartbeat", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=interval + 1)

    @contextmanager
    def running(
        self,
        sampler: MachineSampler,
        interval: float = HEARTBEAT_SECONDS,
        *,
        lost: tuple[type[BaseException], ...] = (),
    ) -> Iterator[None]:
        """Run the work with the heartbeat, and record why it stopped if it did not finish.

        Ctrl+C ends the session as ``interrupted``, one of the ``lost`` errors as
        ``runtime_lost``, anything else as ``crashed``; the error is raised again. A finished
        session is the caller's to end as ``completed``, once its result is written.
        """
        try:
            with self.heartbeat(sampler, interval):
                yield
        except KeyboardInterrupt:
            self.event("session_ended", reason=INTERRUPTED)
            raise
        except lost as error:
            self.event("session_ended", reason=RUNTIME_LOST, detail=str(error.__cause__ or error))
            raise
        except Exception as error:
            self.event("session_ended", reason=CRASHED, detail=f"{type(error).__name__}: {error}")
            raise

    def machine_state_summary(self) -> dict[str, Any]:
        return summarise_machine_state(read_jsonl(self.directory / MACHINE_FILE))

    def _append(self, name: str, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"

        def write() -> None:
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / name).open("a", encoding="utf-8") as file:
                file.write(line)
                file.flush()

        with self._lock:
            self._guarded(write)

    def _guarded(self, write: Callable[[], None]) -> None:
        try:
            write()
        except OSError as error:
            if not self._warned:
                self._warned = True
                self._warn(f"Run monitor files could not be written ({error}); the run goes on without them.")


def _write_new(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(content, encoding="utf-8")
    partial.replace(path)


def summarise_machine_state(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Mean and max temperature, and whether thermal throttling was ever seen, for the result file."""
    temperatures = [s["temperature_c"] for s in samples if s.get("temperature_c") is not None]
    throttling = [s["thermal_throttling"] for s in samples if s.get("thermal_throttling") is not None]
    return {
        "samples": len(samples),
        "temperature_c": (
            {"mean": round(statistics.fmean(temperatures), 1), "max": max(temperatures)} if temperatures else None
        ),
        "thermal_throttling": any(throttling) if throttling else None,
    }
