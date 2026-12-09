"""The Run monitor's view of Measurement sessions, read from their contract files only.

``SessionStore`` finds every session under ``runs/MACHINE_ID/SESSION_ID/session/`` that has a
Run plan (sessions from before the contract have none and are not shown), and turns its files
into JSON-ready snapshots: ``summaries()`` for the session list and ``detail()`` for one
session. Files are read incrementally, so polling a night-long session stays cheap. Nothing here
writes anything: any number of monitors can read the same session while it runs.
"""

import json
import statistics
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.measurement_session import (
    COMPLETED,
    EVENTS_FILE,
    HEARTBEAT_TIMEOUT_S,
    MACHINE_FILE,
    PLAN_FILE,
    SESSION_DIR,
)
from harness.monitor.eta import ZERO, Band, describe_band, item_band, remaining_band

RUNNING = "running"
INTERRUPTED = "interrupted"
FINISHED = "completed"

EVENT_LOG_LENGTH = 200
LOG_HIDDEN = frozenset({"item_started", "item_phase"})
MAX_CHART_POINTS = 1500
MACHINE_FIELDS = ("gpu_percent", "vram_used_mb", "temperature_c", "power_w", "ram_used_mb")
STOP_REASONS = {
    "completed": "completed",
    "interrupted": "stopped with Ctrl+C",
    "runtime_lost": "stopped after losing the Runtime",
    "crashed": "stopped by an error",
}


def _seconds(value: Any) -> str:
    return f"{value:g} s" if isinstance(value, (int, float)) else "?"


def describe_event(event: dict[str, Any]) -> tuple[str, bool]:
    """One event as a plain line for the event log, and whether it is a warning."""
    kind = str(event.get("type"))
    configuration = event.get("configuration")
    item = f"{configuration} #{event.get('item')}"
    if kind == "session_started":
        return "Session started", False
    if kind == "session_ended":
        reason = str(event.get("reason"))
        line = f"Session {STOP_REASONS.get(reason, reason)}"
        extra = event.get("result") or event.get("detail")
        return (f"{line}: {extra}" if extra else line), reason != "completed"
    if kind == "configuration_started":
        version = event.get("runtime_version")
        return f"Started {configuration}" + (f" ({version})" if version else ""), False
    if kind == "model_loaded":
        return f"{configuration}: loaded {event.get('model')} in {_seconds(event.get('seconds'))}", False
    if kind == "model_unloaded":
        return f"{configuration}: unloaded {event.get('model')}", False
    if kind == "item_started":
        return f"{item} started", False
    if kind == "item_phase":
        progress = f" {event['done']}/{event.get('total', '?')}" if event.get("done") is not None else ""
        return f"{item}: {event.get('phase')}{progress}", False
    if kind == "item_finished":
        metrics = event.get("metrics") or {}
        parts = [f"{event.get('seconds', 0):.1f} s"]
        if isinstance(metrics.get("correct"), bool):
            parts.append("correct" if metrics["correct"] else "wrong")
        parts += [name for name in ("truncated", "works", "partial") if metrics.get(name) is True]
        return f"{item}: {', '.join(parts)}", False
    if kind == "item_retried":
        return (
            f"{item}: attempt {event.get('attempt')} failed ({event.get('reason')}), "
            f"retrying in {_seconds(event.get('wait_seconds'))}"
        ), True
    if kind == "item_failed":
        return f"{item} failed after {event.get('attempts')} attempts: {event.get('error')}", True
    if kind == "runtime_unreachable":
        return (
            f"{event.get('runtime')} unreachable ({event.get('error')}), "
            f"retrying in {_seconds(event.get('wait_seconds'))}"
        ), True
    if kind == "rate_limited":
        return f"{configuration}: rate limited, waiting {_seconds(event.get('seconds'))}", True
    rest = " ".join(f"{k}={v}" for k, v in event.items() if k not in ("t", "type"))
    return f"{kind} {rest}".strip(), False


class _TailFile:
    """A JSON-lines file read incrementally: each ``read_new`` parses only what was appended."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._offset = 0
        self._partial = b""

    def read_new(self) -> list[dict[str, Any]]:
        try:
            with self.path.open("rb") as file:
                file.seek(self._offset)
                chunk = file.read()
        except FileNotFoundError:
            return []
        self._offset += len(chunk)
        data = self._partial + chunk
        *lines, self._partial = data.split(b"\n")
        records = []
        for line in lines:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records


@dataclass
class _Session:
    directory: Path
    plan: dict[str, Any]
    events_file: _TailFile
    machine_file: _TailFile
    events: list[dict[str, Any]] = field(default_factory=list)
    samples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def id(self) -> str:
        return str(self.plan["session_id"])

    def refresh(self) -> None:
        self.events.extend(self.events_file.read_new())
        self.samples.extend(self.machine_file.read_new())


def _time(value: str) -> datetime:
    return datetime.fromisoformat(value)


class SessionStore:
    def __init__(
        self,
        runs_dir: Path,
        results_dir: Path,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.runs_dir = runs_dir
        self.results_dir = results_dir
        self._clock = clock
        self._sessions: dict[Path, _Session] = {}
        self._priors = _Priors(results_dir)
        self._lock = threading.Lock()
        """The web view reads from several threads; the incremental readers are not shared safely."""

    def _discover(self) -> list[_Session]:
        for plan_path in self.runs_dir.glob(f"*/*/{SESSION_DIR}/{PLAN_FILE}"):
            directory = plan_path.parent
            if directory in self._sessions:
                continue
            try:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            self._sessions[directory] = _Session(
                directory, plan, _TailFile(directory / EVENTS_FILE), _TailFile(directory / MACHINE_FILE)
            )
        for session in self._sessions.values():
            session.refresh()
        return list(self._sessions.values())

    def summaries(self) -> list[dict[str, Any]]:
        """Every session on this machine, running ones first, then the most recently active."""
        with self._lock:
            now = self._clock()
            views = [_View(s, now, self._priors) for s in self._discover()]
        views.sort(key=lambda v: (v.state != RUNNING, -v.last_activity.timestamp()))
        return [v.summary() for v in views]

    def detail(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            now = self._clock()
            for session in self._discover():
                if session.id == session_id:
                    return _View(session, now, self._priors).detail()
        return None


class _Priors:
    """Seconds per Work item from this machine's earlier result files, by ``prior_key``."""

    def __init__(self, results_dir: Path) -> None:
        self._results_dir = results_dir
        self._cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

    def _results(self, machine_id: str) -> list[dict[str, Any]]:
        folder = self._results_dir / machine_id
        stamp = max((p.stat().st_mtime for p in folder.glob("*.json")), default=0.0) if folder.exists() else 0.0
        cached = self._cache.get(machine_id)
        if cached and cached[0] == stamp:
            return cached[1]
        results = []
        for path in sorted(folder.glob("*.json")) if folder.exists() else []:
            try:
                results.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        self._cache[machine_id] = (stamp, results)
        return results

    def seconds_per_item(self, machine_id: str, key: dict[str, Any]) -> float | None:
        if not key:
            return None
        seconds, items = 0.0, 0
        for result in self._results(machine_id):
            if result.get("kind") != "benchmark-run" or not _matches(result, key):
                continue
            for entry in result.get("results", []):
                if entry.get("runtime") == key.get("runtime") and entry.get("answered"):
                    performance = entry.get("performance", {})
                    seconds += (performance.get("generation_seconds") or 0.0) + (performance.get("scoring_seconds") or 0.0)
                    items += entry["answered"]
        return seconds / items if items and seconds else None


def _generation_seconds(event: dict[str, Any]) -> float | None:
    """The time an item spent generating: its ``generation_seconds`` metric when it also
    did other work (HumanEval+ runs tests), else its whole ``seconds``."""
    generating = (event.get("metrics") or {}).get("generation_seconds")
    value = generating if generating is not None else event.get("seconds")
    return float(value) if value else None


def _matches(result: dict[str, Any], key: dict[str, Any]) -> bool:
    fields = {
        "kind": result.get("benchmark", {}).get("name"),
        "model_file": result.get("model_file", {}).get("name"),
        "thinking_mode": result.get("thinking_mode"),
        "sampling_profile": result.get("sampling", {}).get("profile"),
    }
    return all(fields[name] == value for name, value in key.items() if name in fields)


@dataclass
class _Configuration:
    """What the events say about one Run configuration."""

    plan: dict[str, Any]
    finished: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed: dict[str, dict[str, Any]] = field(default_factory=dict)
    retries: int = 0
    loads: list[float] = field(default_factory=list)
    runtime_version: str | None = None
    started: bool = False

    @property
    def id(self) -> str:
        return str(self.plan["id"])

    @property
    def total(self) -> int:
        return len(self.plan["items"])

    @property
    def done(self) -> int:
        return len(self.finished) + len(self.failed)

    def measured_seconds(self) -> list[float]:
        """Item times measured while the run was watched, not replayed from an old journal."""
        return [e["seconds"] for e in self.finished.values() if e.get("seconds") is not None and not e.get("from_journal")]

    def all_seconds(self) -> list[float]:
        return [e["seconds"] for e in self.finished.values() if e.get("seconds") is not None]


class _View:
    """One session at one moment."""

    def __init__(self, session: _Session, now: datetime, priors: _Priors) -> None:
        self.session = session
        self.plan = session.plan
        self.now = now
        self.configurations = {c["id"]: _Configuration(c) for c in self.plan["configurations"]}
        self.running: dict[str, Any] | None = None
        self.phase: dict[str, Any] | None = None
        self.phases: list[str] = []
        self.ended: dict[str, Any] | None = None
        self.rate_limit_seconds = 0.0
        self._replay(session.events)
        self.last_heartbeat = _time(session.samples[-1]["t"]) if session.samples else None
        self.state, self.stop_reason, self.stop_detail = self._state()
        if self.state != RUNNING:
            self.running = None
        self.bands = {
            c.id: item_band(
                c.measured_seconds(),
                priors.seconds_per_item(self.plan.get("machine_id", ""), c.plan.get("prior_key", {})),
                float(c.plan.get("item_estimate_seconds") or 60.0),
            )
            for c in self.configurations.values()
        }

    def _replay(self, events: Sequence[dict[str, Any]]) -> None:
        for event in events:
            kind = event.get("type")
            configuration = self.configurations.get(event.get("configuration", ""))
            item = str(event.get("item"))
            if kind == "session_started":
                self.ended, self.running, self.phase = None, None, None
                for c in self.configurations.values():
                    c.failed.clear()  # a resumed session asks its failed items again
            elif kind == "session_ended":
                self.ended, self.running = event, None
            elif configuration is None:
                continue
            elif kind == "configuration_started":
                configuration.started = True
                configuration.runtime_version = event.get("runtime_version")
            elif kind == "model_loaded" and event.get("seconds") is not None:
                configuration.loads.append(event["seconds"])
            elif kind == "item_started":
                self.running, self.phase, self.phases = event, None, []
            elif kind == "item_phase" and self.running and self.running.get("item") == item:
                self.phase = event
                if not self.phases or self.phases[-1] != event.get("phase"):
                    self.phases.append(str(event.get("phase")))
            elif kind == "item_retried":
                configuration.retries += 1
            elif kind == "rate_limited":
                self.rate_limit_seconds += event.get("seconds") or 0.0
            elif kind in ("item_finished", "item_failed"):
                outcomes, other = (
                    (configuration.finished, configuration.failed)
                    if kind == "item_finished"
                    else (configuration.failed, configuration.finished)
                )
                outcomes[item] = event
                other.pop(item, None)
                if self.running and self.running.get("item") == item and self.running.get("configuration") == configuration.id:
                    self.running, self.phase = None, None

    def _state(self) -> tuple[str, str | None, str | None]:
        if self.ended is not None:
            reason = self.ended.get("reason")
            return (FINISHED if reason == COMPLETED else INTERRUPTED), reason, self.ended.get("detail")
        if (self.now - self.last_activity).total_seconds() > HEARTBEAT_TIMEOUT_S:
            return INTERRUPTED, None, f"no heartbeat for over {HEARTBEAT_TIMEOUT_S:g} s"
        return RUNNING, None, None

    @property
    def last_activity(self) -> datetime:
        times = [self.last_heartbeat] if self.last_heartbeat else []
        if self.session.events:
            times.append(_time(self.session.events[-1]["t"]))
        return max(times) if times else _time(self.plan["created_at"])

    # Progress and remaining time

    def _running_elapsed(self) -> float | None:
        return (self.now - _time(self.running["t"])).total_seconds() if self.running else None

    def _remaining(self, configuration: _Configuration) -> Band:
        running_here = self.running is not None and self.running.get("configuration") == configuration.id
        return remaining_band(
            self.bands[configuration.id],
            configuration.total - configuration.done,
            self._running_elapsed() if running_here else None,
        )

    def _eta(self) -> dict[str, Any] | None:
        if self.state == FINISHED:
            return None
        band = ZERO
        for configuration in self.configurations.values():
            band = band + self._remaining(configuration)
        local_now = self.now.astimezone()
        return {
            "low_seconds": round(band.low),
            "high_seconds": round(band.high),
            "finish_low": (local_now.timestamp() + band.low),
            "finish_high": (local_now.timestamp() + band.high),
            "source": band.source,
            "assumed": band.assumed,
            "text": describe_band(band, local_now),
        }

    def _progress(self) -> dict[str, Any]:
        configurations = list(self.configurations.values())
        per_runtime: dict[str, dict[str, int]] = {}
        for c in configurations:
            runtime = str(c.plan["settings"].get("runtime") or c.id)
            entry = per_runtime.setdefault(runtime, {"done": 0, "total": 0})
            entry["done"] += c.done
            entry["total"] += c.total
        return {
            "done": sum(c.done for c in configurations),
            "total": sum(c.total for c in configurations),
            "per_runtime": per_runtime,
        }

    # Snapshots

    def summary(self) -> dict[str, Any]:
        return {
            "id": self.session.id,
            "title": self.plan.get("title", self.session.id),
            "kind": self.plan.get("kind"),
            "machine_id": self.plan.get("machine_id"),
            "state": self.state,
            "stop_reason": self.stop_reason,
            "stop_detail": self.stop_detail,
            "resume_command": self.plan.get("command") if self.state == INTERRUPTED else None,
            "resumable": self.plan.get("resumable", True),
            "created_at": self.plan.get("created_at"),
            "last_activity": self.last_activity.isoformat(),
            "progress": self._progress(),
            "eta": self._eta(),
        }

    def detail(self) -> dict[str, Any]:
        return {
            **self.summary(),
            "configurations": [self._configuration(c) for c in self.configurations.values()],
            "running": self._running(),
            "speed": self._speed(),
            "machine": self._machine(),
            "cost": self._cost(),
            "events": self.session.events[-EVENT_LOG_LENGTH:],
            "log": self._log(),
        }

    def _log(self) -> list[dict[str, Any]]:
        """The event log, newest first. Item starts and phases are left out: the running item shows them."""
        shown = [e for e in self.session.events if e.get("type") not in LOG_HIDDEN][-EVENT_LOG_LENGTH:]
        return [
            {"t": e.get("t"), "text": text, "warn": warn}
            for e in reversed(shown)
            for text, warn in [describe_event(e)]
        ]

    def _configuration(self, c: _Configuration) -> dict[str, Any]:
        band = self.bands[c.id]
        is_running = self.running is not None and self.running.get("configuration") == c.id
        status = "running" if is_running else "done" if c.done >= c.total else "started" if c.started else "pending"
        remaining = self._remaining(c)
        return {
            "id": c.id,
            "settings": {**c.plan["settings"], "runtime_version": c.runtime_version},
            "status": status,
            "done": c.done,
            "total": c.total,
            "item_band": {"low": round(band.low, 1), "high": round(band.high, 1), "source": band.source},
            "remaining": {"low": round(remaining.low), "high": round(remaining.high), "assumed": remaining.assumed},
            "results": self._results(c),
        }

    def _results(self, c: _Configuration) -> dict[str, Any]:
        """Each kind of work's metrics, drawn generically: booleans are counted, numbers summed."""
        counts: Counter[str] = Counter()
        sums: dict[str, float] = {}
        for event in c.finished.values():
            for name, value in (event.get("metrics") or {}).items():
                if isinstance(value, bool):
                    counts[name] += value
                elif isinstance(value, (int, float)):
                    sums[name] = sums.get(name, 0.0) + value
        outcomes = len(c.finished) + len(c.failed)
        results: dict[str, Any] = {
            "finished": len(c.finished),
            "failed": len(c.failed),
            "retries": c.retries,
            "counts": dict(counts),
            "sums": {k: round(v, 4) for k, v in sums.items()},
        }
        if "correct" in counts or any("correct" in (e.get("metrics") or {}) for e in c.finished.values()):
            results["accuracy"] = round(counts["correct"] / outcomes, 4) if outcomes else None
        return results

    def _running(self) -> dict[str, Any] | None:
        if self.running is None:
            return None
        c = self.configurations.get(self.running.get("configuration", ""))
        if c is None:
            return None
        seconds = c.all_seconds()
        return {
            "configuration": c.id,
            "item": self.running.get("item"),
            "position": c.done + 1,
            "total": c.total,
            "started_at": self.running["t"],
            "elapsed_seconds": round(self._running_elapsed() or 0.0, 1),
            "usual_seconds": round(statistics.median(seconds), 1) if seconds else None,
            "usual_source": "measured" if seconds else self.bands[c.id].source,
            "expected_seconds": round((self.bands[c.id].low + self.bands[c.id].high) / 2, 1),
            "timeout_seconds": c.plan["settings"].get("request_timeout_seconds"),
            "phases": list(self.phases),
            "phase": None if self.phase is None else {k: v for k, v in self.phase.items() if k not in ("type", "configuration", "item")},
        }

    def _speed(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for c in self.configurations.values():
            for event in c.finished.values():
                seconds = event.get("seconds")
                tokens = (event.get("metrics") or {}).get("completion_tokens")
                generating = _generation_seconds(event)
                items.append(
                    {
                        "t": _time(event["t"]).timestamp(),
                        "configuration": c.id,
                        "item": event.get("item"),
                        "seconds": seconds,
                        "tokens_per_second": round(tokens / generating, 2) if tokens and generating else None,
                        "from_journal": bool(event.get("from_journal")),
                    }
                )
        items.sort(key=lambda i: float(i["t"]))
        per_configuration = {}
        for c in self.configurations.values():
            timed = [
                (float(e["metrics"]["completion_tokens"]), generating)
                for e in c.finished.values()
                if (e.get("metrics") or {}).get("completion_tokens") and (generating := _generation_seconds(e))
            ]
            tokens = sum(t for t, _ in timed)
            seconds = sum(s for _, s in timed)
            per_configuration[c.id] = {
                "tokens_per_second": round(tokens / seconds, 2) if seconds else None,
                "load_seconds": c.loads,
                "median_item_seconds": round(statistics.median(c.all_seconds()), 1) if c.all_seconds() else None,
            }
        return {"items": items, "per_configuration": per_configuration}

    def _machine(self) -> dict[str, Any]:
        samples = self.session.samples
        step = max(1, len(samples) // MAX_CHART_POINTS)
        shown = samples[::step]
        if samples and shown[-1] is not samples[-1]:
            shown.append(samples[-1])
        series: dict[str, list[Any]] = {"t": [_time(s["t"]).timestamp() for s in shown]}
        for name in (*MACHINE_FIELDS, "vram_total_mb", "ram_total_mb"):
            series[name] = [s.get(name) for s in shown]
        throttled = [s.get("thermal_throttling") for s in samples if s.get("thermal_throttling") is not None]
        return {
            "latest": samples[-1] if samples else None,
            "last_heartbeat": self.last_heartbeat.isoformat() if self.last_heartbeat else None,
            "series": series,
            "thermal_throttling_seen": any(throttled) if throttled else None,
        }

    def _cost(self) -> dict[str, Any] | None:
        """API cost so far and the expected total, for sessions whose items report ``cost_usd``."""
        so_far, remaining_low, remaining_high, seen = 0.0, 0.0, 0.0, False
        for c in self.configurations.values():
            costs = [
                e["metrics"]["cost_usd"]
                for e in c.finished.values()
                if isinstance((e.get("metrics") or {}).get("cost_usd"), (int, float))
            ]
            if not costs:
                continue
            seen = True
            so_far += sum(costs)
            mean = statistics.fmean(costs)
            left = c.total - c.done
            remaining_low += left * mean * 0.85
            remaining_high += left * mean * 1.15
        if not seen:
            return None
        return {
            "so_far_usd": round(so_far, 4),
            "expected_total_usd": {"low": round(so_far + remaining_low, 4), "high": round(so_far + remaining_high, 4)},
            "rate_limit_wait_seconds": round(self.rate_limit_seconds, 1),
        }
