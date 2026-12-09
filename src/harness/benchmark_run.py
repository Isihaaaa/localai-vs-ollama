"""Resumable, fault-tolerant Runtime comparisons.

A run keeps its progress in a journal under ``raw_dir`` (local only, ignored
by git), next to the raw model responses. Starting the same run again reads
the journal and asks only the questions that have no answer yet, so a run
killed in the middle of the night continues where it stopped.

Transient errors (connection drops, timeouts, HTTP 408/429/5xx) are retried
with backoff; a timeout is retried only once. A question that still fails is recorded as failed and the run
goes on; a Runtime that stays unreachable stops the run, keeping the journal
for the next attempt. What goes to ``results_dir`` is aggregates and a
checksum of the raw responses, written once every question has an outcome.
"""

import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from harness.benchmark import BenchmarkQuestion
from harness.machine import MachineDescription
from harness.measurement_session import (
    COMPLETED,
    CRASHED,
    HEARTBEAT_SECONDS,
    INTERRUPTED,
    RUNTIME_LOST,
    MachineSampler,
    MeasurementSession,
    PlannedConfiguration,
    SESSION_DIR,
    no_machine_state,
    utc_now,
)
from harness.model_file import ModelFile
from harness.results import (
    machine_field,
    model_fields,
    score_response,
    stamp,
    tokens_per_second,
    write_result,
)
from harness.runtimes import (
    CONTEXT_WINDOW,
    MAX_TOKENS,
    Runtime,
    RuntimeRequestFailed,
    RuntimeTimeout,
    RuntimeUnavailable,
    ThinkingMode,
    has_reasoning,
)
from harness.sampling import SamplingProfile

# 2: Thinking mode, Sampling profile, Context window, problem selection, reasoned
# answers; truncated answers count as wrong.
# 3: unparseable answers, and per-subject accuracy for Benchmarks with subjects (MMLU).
# 4: the reasoning effort sent for the Thinking mode (#29).
# 5: a machine-state summary (temperature, thermal throttling) from the Run monitor's samples (#27).
# 6: the time spent scoring answers, ``performance.scoring_seconds`` (HumanEval+'s test execution, #6).
RUN_SCHEMA_VERSION = 6

# How the model sits on the machine. Every run so far loads it fully into VRAM.
DEFAULT_HARDWARE_PROFILE = "vram"
# The kind of work's rough per-item duration, used by the Run monitor before anything is measured.
DEFAULT_ITEM_ESTIMATE_SECONDS = 60.0

# Waits before each retry: a restarting container usually answers within two minutes.
DEFAULT_BACKOFF_SECONDS = (10.0, 30.0, 90.0)
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
# A timed-out generation usually times out again: with a fixed seed a model that
# thinks without end does so on every attempt, and each try costs the full
# request timeout. So a timeout gets one retry, not the whole backoff.
MAX_TIMEOUTS_PER_CALL = 2

T = TypeVar("T")


class RunInterrupted(RuntimeError):
    """A Runtime stayed unreachable; the progress so far is kept for resuming."""


@dataclass(frozen=True)
class RunConfiguration:
    """The fixed parameters of one run: one Runtime answering one Benchmark.

    The machine is not part of it: it describes where the run happens, not
    what is run, and results are already kept apart per machine.
    """

    model: str
    model_file: ModelFile
    runtime: Runtime
    thinking_mode: ThinkingMode
    sampling: SamplingProfile
    benchmark: str
    problems: Sequence[BenchmarkQuestion]
    reasoning_effort: str


@dataclass(frozen=True)
class RuntimeComparison:
    """One Benchmark with one Model file asked of every Runtime on one machine.

    It is one Run configuration per Runtime, identical except for the
    Runtime, and its ``run_id`` identifies it for resuming. Whatever is added
    here must also go into ``run_id``, or a run with a different setting
    would resume this one. The Context window is not a field: it is fixed in
    the Runtimes' model configs, not chosen per run.
    """

    model: str
    model_file: ModelFile
    runtimes: Sequence[Runtime]
    thinking_mode: ThinkingMode
    sampling: SamplingProfile
    benchmark: str
    problems: Sequence[BenchmarkQuestion]
    reasoning_effort: str
    """What the Runtimes are sent for the Thinking mode. Only a value other than the
    usual ``ThinkingMode.reasoning_effort`` goes into ``run_id``, so run ids from
    before it existed stay the same."""

    def configurations(self) -> list[RunConfiguration]:
        return [
            RunConfiguration(
                model=self.model,
                model_file=self.model_file,
                runtime=runtime,
                thinking_mode=self.thinking_mode,
                sampling=self.sampling,
                problems=self.problems,
                benchmark=self.benchmark,
                reasoning_effort=self.reasoning_effort,
            )
            for runtime in self.runtimes
        ]

    def run_id(self) -> str:
        configuration = {
            "benchmark": self.benchmark,
            "model": self.model,
            "model_file": [self.model_file.name, self.model_file.sha256],
            "runtimes": [r.name for r in self.runtimes],
            "thinking_mode": self.thinking_mode.value,
            "sampling": self.sampling.request_fields(),
            "max_tokens": MAX_TOKENS,
            "prompts": [(p.index, p.prompt()) for p in self.problems],
        }
        if self.reasoning_effort != self.thinking_mode.reasoning_effort:
            configuration["reasoning_effort"] = self.reasoning_effort
        digest = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()[:12]
        return f"{self.benchmark}-{self.model}-{digest}"


@dataclass(frozen=True)
class _Load:
    """How long one Runtime took to load the model."""

    runtime: str
    seconds: float

    def to_record(self) -> dict[str, Any]:
        return {"type": "load", "runtime": self.runtime, "seconds": self.seconds}


@dataclass(frozen=True)
class _Answered:
    runtime: str
    index: int
    extracted: str | None
    correct: bool
    """The extracted answer equals the reference; see ``counts_as_correct`` for scoring."""
    raw_response_sha256: str
    generation_seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    """"length": cut off at the token limit, e.g. Thinking mode used up MAX_TOKENS."""
    attempts: int
    reasoned: bool | None
    """Whether the response carried reasoning; None in journals from before it was recorded."""
    scoring_seconds: float | None = None
    """Time spent scoring the answer (HumanEval+: running its tests); None in journals from before it was recorded."""

    @property
    def work_seconds(self) -> float:
        """The Work item's own time: generating the answer, then scoring it."""
        return round(self.generation_seconds + (self.scoring_seconds or 0.0), 3)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    @property
    def counts_as_correct(self) -> bool:
        """A truncated answer is wrong even if it holds the right number: the user got no answer."""
        return self.correct and not self.truncated

    def to_record(self) -> dict[str, Any]:
        return {
            "type": "question",
            "runtime": self.runtime,
            "index": self.index,
            "status": "answered",
            "extracted": self.extracted,
            "correct": self.correct,
            "raw_response_sha256": self.raw_response_sha256,
            "generation_seconds": self.generation_seconds,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "finish_reason": self.finish_reason,
            "attempts": self.attempts,
            "reasoned": self.reasoned,
            "scoring_seconds": self.scoring_seconds,
        }


@dataclass(frozen=True)
class _Failed:
    """A question that kept failing although its Runtime was up."""

    runtime: str
    index: int
    error: str
    attempts: int

    def to_record(self) -> dict[str, Any]:
        return {
            "type": "question",
            "runtime": self.runtime,
            "index": self.index,
            "status": "failed",
            "error": self.error,
            "attempts": self.attempts,
        }


_Outcome = _Answered | _Failed
_Record = _Load | _Outcome


def _from_record(record: dict[str, Any]) -> _Record:
    """Read one journal line back; journals from before a field existed get its default."""
    if record["type"] == "load":
        return _Load(runtime=record["runtime"], seconds=record["seconds"])
    attempts = record.get("attempts", 1)
    if record["status"] == "failed":
        return _Failed(record["runtime"], record["index"], record["error"], attempts)
    return _Answered(
        runtime=record["runtime"],
        index=record["index"],
        extracted=record["extracted"],
        correct=record["correct"],
        raw_response_sha256=record["raw_response_sha256"],
        generation_seconds=record["generation_seconds"],
        prompt_tokens=record["prompt_tokens"],
        completion_tokens=record["completion_tokens"],
        finish_reason=record.get("finish_reason"),
        attempts=attempts,
        reasoned=record.get("reasoned"),
        scoring_seconds=record.get("scoring_seconds"),
    )


def run_benchmark(
    *,
    runtimes: Sequence[Runtime],
    model: str,
    model_file: ModelFile,
    thinking_mode: ThinkingMode,
    sampling: SamplingProfile,
    benchmark: str,
    problems: Sequence[BenchmarkQuestion],
    selection: str,
    reasoning_effort: str | None = None,
    machine: MachineDescription,
    results_dir: Path,
    raw_dir: Path,
    now: datetime,
    backoff_seconds: Sequence[float] = DEFAULT_BACKOFF_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[str], None] = lambda line: None,
    command: str | None = None,
    wall_clock: Callable[[], datetime] = utc_now,
    sample_machine: MachineSampler = no_machine_state,
    heartbeat_seconds: float = HEARTBEAT_SECONDS,
    request_timeout_seconds: float | None = None,
    item_estimate_seconds: float = DEFAULT_ITEM_ESTIMATE_SECONDS,
    hardware_profile: str = DEFAULT_HARDWARE_PROFILE,
    item_cost: ItemCost | None = None,
    extra_settings: Mapping[str, Any] | None = None,
    scoring_phase: str | None = None,
) -> Path:
    """Ask every Runtime every problem, resuming a previous attempt if there is one.

    ``benchmark`` names the Benchmark the problems come from (``gsm8k``,
    ``mmlu``); each problem knows its prompt and how to score an answer. The
    Runtime comparison is identified by its run id (Benchmark, model, Model file,
    Runtimes, Thinking mode, Sampling profile and the exact prompts), so rerunning the same
    command resumes it. Runtimes are queried one after the other and each
    unloads the model before the next starts. Returns the path of the result
    file. ``reasoning_effort`` overrides what the Thinking mode sends, for a
    Model that cannot switch reasoning off (``models.Model.reasoning_effort``).
    ``selection`` names which problems were picked (``full-split``,
    ``subset-500``, ``range-0-49``) for the result file.

    ``progress`` receives one human-readable line per question, retry and
    resumed Runtime, for a person watching a long run.

    With a ``command`` (the one that resumes the run) the run is a Measurement
    session the Run monitor can watch: it writes the Run plan, events and
    machine-state samples from ``sample_machine`` every ``heartbeat_seconds``
    under ``session/`` in the run's folder (``measurement_session``). The run id
    and the journal are the same with or without it. ``item_cost`` prices one
    answer from its prompt and completion tokens (Reference model runs), and
    each Work item then reports it as its ``cost_usd`` metric. ``extra_settings``
    are added to every Run configuration's settings in the Run plan.
    ``scoring_phase`` names scoring as a phase of each Work item when it takes
    time of its own (HumanEval+: ``test execution``); the item then reports the
    phases ``generation`` and ``scoring_phase`` to the Run monitor.
    """
    comparison = RuntimeComparison(
        model,
        model_file,
        runtimes,
        thinking_mode,
        sampling,
        benchmark,
        problems,
        reasoning_effort=reasoning_effort or thinking_mode.reasoning_effort,
    )
    run_dir = raw_dir / machine.machine_id / comparison.run_id()
    manifest = _Manifest.open(run_dir / "manifest.json", now)
    journal = _Journal(run_dir / "journal.jsonl")
    retrying = _Retrying(backoff_seconds, sleep, progress)
    session = (
        _start_session(
            comparison,
            run_dir,
            command,
            selection,
            machine,
            request_timeout_seconds,
            item_estimate_seconds,
            hardware_profile,
            wall_clock,
            progress,
            extra_settings or {},
        )
        if command is not None
        else None
    )
    report: _Report | None = None
    if session is not None:
        report = _reporter(session, item_cost)
        _report_journaled(report, session, comparison, journal)
        retrying.on_retry = _retry_reporter(session)

    with session.running(sample_machine, heartbeat_seconds, lost=(RunInterrupted,)) if session else _nothing():
        _ask_all(comparison, run_dir, manifest, journal, retrying, clock, progress, session, report, scoring_phase)

    result = _result(comparison, selection, manifest, journal, machine, run_dir)
    if session:
        result["machine_state"] = session.machine_state_summary()
    name = (
        f"{stamp(manifest.started_at)}-{comparison.benchmark}-{model}"
        f"-thinking-{thinking_mode}-{sampling.name}.json"
    )
    path = write_result(results_dir / machine.machine_id / name, result)
    if session:
        session.event("session_ended", reason=COMPLETED, result=path.name)
    return path


def _ask_all(
    comparison: RuntimeComparison,
    run_dir: Path,
    manifest: "_Manifest",
    journal: "_Journal",
    retrying: "_Retrying",
    clock: Callable[[], float],
    progress: Callable[[str], None],
    session: MeasurementSession | None,
    report: "_Report | None" = None,
    scoring_phase: str | None = None,
) -> None:
    """Ask every Runtime every question it has no answer to yet, one Runtime after the other."""
    problems, model = comparison.problems, comparison.model
    for configuration in comparison.configurations():
        runtime = configuration.runtime
        pending = [p for p in problems if not journal.is_answered(runtime.name, p.index)]
        done = len(problems) - len(pending)
        if done:
            progress(
                f"{runtime.name}: {done} of {len(problems)} already answered, "
                f"asking the remaining {len(pending)}"
            )
        if not pending:
            continue
        try:
            version = retrying(runtime.version, f"{runtime.name} version", runtime.name)
            manifest.record_version(runtime.name, version)
            if session:
                session.event("configuration_started", configuration=runtime.name, runtime_version=version)
            load_started = clock()
            retrying(lambda: runtime.load(model), f"{runtime.name} loading {model}", runtime.name)
            load = _Load(runtime.name, round(clock() - load_started, 3))
            journal.append(load)
            if session:
                session.event("model_loaded", configuration=runtime.name, model=model, seconds=load.seconds)
            for position, problem in enumerate(pending, start=done + 1):
                item = str(problem.index)
                phase: _Phase = _no_phase
                if session:
                    session.event("item_started", configuration=runtime.name, item=item)
                    if scoring_phase:
                        phase = _phase_reporter(session, runtime.name, item, scoring_phase)
                outcome = _ask(configuration, problem, run_dir, journal, retrying, clock, phase)
                if report:
                    report(outcome)
                progress(f"{runtime.name} {position}/{len(problems)} #{problem.index}: {_describe(outcome)}")
            retrying(lambda: runtime.unload(model), f"{runtime.name} unloading {model}", runtime.name)
            if session:
                session.event("model_unloaded", configuration=runtime.name, model=model)
        except RuntimeUnavailable as error:
            raise RunInterrupted(
                f"{error} The run stopped; its progress is kept in {run_dir}. "
                "Run the same command again to continue where it stopped."
            ) from error


@contextmanager
def _nothing() -> Iterator[None]:
    yield


_Phase = Callable[[bool], None]
"""Told when a Work item starts generating (False) and then scoring (True)."""


def _no_phase(scoring: bool) -> None:
    pass


def _phase_reporter(session: MeasurementSession, configuration: str, item: str, scoring_phase: str) -> _Phase:
    def phase(scoring: bool) -> None:
        name = scoring_phase if scoring else "generation"
        session.event("item_phase", configuration=configuration, item=item, phase=name)

    return phase


def _start_session(
    comparison: RuntimeComparison,
    run_dir: Path,
    command: str,
    selection: str,
    machine: MachineDescription,
    request_timeout_seconds: float | None,
    item_estimate_seconds: float,
    hardware_profile: str,
    wall_clock: Callable[[], datetime],
    progress: Callable[[str], None],
    extra_settings: Mapping[str, Any],
) -> MeasurementSession:
    items = [str(p.index) for p in comparison.problems]
    configurations = [
        PlannedConfiguration(
            id=runtime.name,
            settings={
                "kind": comparison.benchmark,
                "model": comparison.model,
                "model_file": comparison.model_file.name,
                "model_file_sha256": comparison.model_file.sha256,
                "quantization": comparison.model_file.quantization_label(),
                "runtime": runtime.name,
                "hardware_profile": hardware_profile,
                "thinking_mode": comparison.thinking_mode.value,
                "reasoning_effort": comparison.reasoning_effort,
                "sampling_profile": comparison.sampling.name,
                "sampling": comparison.sampling.request_fields(),
                "selection": selection,
                "max_tokens": MAX_TOKENS,
                "context_window": CONTEXT_WINDOW,
                "request_timeout_seconds": request_timeout_seconds,
                **extra_settings,
            },
            items=items,
            item_estimate_seconds=item_estimate_seconds,
            prior_key={
                "kind": comparison.benchmark,
                "model_file": comparison.model_file.name,
                "runtime": runtime.name,
                "thinking_mode": comparison.thinking_mode.value,
                "sampling_profile": comparison.sampling.name,
            },
        )
        for runtime in comparison.runtimes
    ]
    return MeasurementSession.start(
        run_dir / SESSION_DIR,
        session_id=run_dir.name,
        kind=comparison.benchmark,
        title=(
            f"{comparison.benchmark} {comparison.model}, Thinking mode {comparison.thinking_mode.value}, "
            f"{comparison.sampling.name}, {selection}"
        ),
        command=command,
        machine_id=machine.machine_id,
        configurations=configurations,
        wall_clock=wall_clock,
        warn=progress,
    )


ItemCost = Callable[[int, int], float]
"""What one answer cost in USD, from its prompt and completion tokens."""

_Report = Callable[..., None]


def _reporter(session: MeasurementSession, item_cost: ItemCost | None) -> _Report:
    def report(outcome: _Outcome, from_journal: bool = False) -> None:
        _report(session, outcome, item_cost, from_journal)

    return report


def _report_journaled(
    report: _Report, session: MeasurementSession, comparison: RuntimeComparison, journal: "_Journal"
) -> None:
    """Report outcomes journaled before the contract existed (or before the events were written)."""
    for runtime in comparison.runtimes:
        for index, outcome in sorted(journal.outcomes(runtime.name).items()):
            if not session.reported(runtime.name, str(index)):
                report(outcome, from_journal=True)


def _report(
    session: MeasurementSession, outcome: _Outcome, item_cost: ItemCost | None, from_journal: bool = False
) -> None:
    if isinstance(outcome, _Failed):
        extra = {"from_journal": True} if from_journal else {}
        session.event(
            "item_failed",
            configuration=outcome.runtime,
            item=str(outcome.index),
            error=outcome.error,
            attempts=outcome.attempts,
            **extra,
        )
        return
    metrics: dict[str, Any] = {
        "correct": outcome.counts_as_correct,
        "truncated": outcome.truncated,
        "reasoned": outcome.reasoned,
        "unparseable": outcome.extracted is None and not outcome.truncated,
        "prompt_tokens": outcome.prompt_tokens,
        "completion_tokens": outcome.completion_tokens,
        "attempts": outcome.attempts,
        # The item's seconds include scoring; tok/s is over generation time alone.
        "generation_seconds": outcome.generation_seconds,
    }
    if item_cost is not None and outcome.prompt_tokens is not None and outcome.completion_tokens is not None:
        metrics["cost_usd"] = item_cost(outcome.prompt_tokens, outcome.completion_tokens)
    session.item_finished(
        outcome.runtime,
        str(outcome.index),
        seconds=outcome.work_seconds,
        metrics=metrics,
        from_journal=from_journal,
    )


def _retry_reporter(session: MeasurementSession) -> "_RetryHook":
    def on_retry(runtime: str | None, item: str | None, error: Exception, wait: float, attempt: int) -> None:
        if isinstance(error, RuntimeUnavailable) and not isinstance(error, RuntimeTimeout):
            session.event("runtime_unreachable", runtime=runtime, error=str(error), wait_seconds=wait)
        if isinstance(error, RuntimeRequestFailed) and error.status_code == 429:
            session.event("rate_limited", configuration=runtime, seconds=wait)
        if runtime is not None and item is not None:
            session.event(
                "item_retried",
                configuration=runtime,
                item=item,
                attempt=attempt,
                reason=str(error),
                wait_seconds=wait,
            )

    return on_retry


def _ask(
    configuration: RunConfiguration,
    problem: BenchmarkQuestion,
    run_dir: Path,
    journal: "_Journal",
    retrying: "_Retrying",
    clock: Callable[[], float],
    phase: _Phase = _no_phase,
) -> _Outcome:
    """Ask one question and journal its outcome, which is also returned.

    Scoring may raise ``RuntimeUnavailable`` (HumanEval+'s sandbox lost): then
    nothing is journaled, and the question is asked again when the run resumes.
    """
    runtime, model = configuration.runtime, configuration.model
    prompt = problem.prompt()
    phase(False)

    def timed_chat() -> tuple[dict[str, Any], float]:
        # Timed per attempt, so failed attempts and backoff waits do not count as generation time.
        started = clock()
        response = runtime.chat(model, prompt, configuration.reasoning_effort, configuration.sampling)
        return response, clock() - started

    try:
        response, generation_seconds = retrying(
            timed_chat, f"{runtime.name} #{problem.index}", runtime.name, str(problem.index)
        )
    except (RuntimeTimeout, RuntimeRequestFailed) as error:
        # The Runtime is up, but this question keeps failing: record it and go on.
        failed = _Failed(runtime.name, problem.index, str(error), retrying.attempts)
        journal.append(failed)
        return failed

    phase(True)
    scoring_started = clock()
    scored = score_response(response, problem)
    scoring_seconds = clock() - scoring_started
    _write_atomically(run_dir / runtime.name / f"{problem.index}.json", scored.raw_bytes)
    usage = response.get("usage") or {}
    answered = _Answered(
        runtime=runtime.name,
        index=problem.index,
        extracted=scored.extracted,
        correct=scored.correct,
        raw_response_sha256=scored.sha256,
        generation_seconds=round(generation_seconds, 3),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        finish_reason=response["choices"][0].get("finish_reason"),
        attempts=retrying.attempts,
        reasoned=has_reasoning(response),
        scoring_seconds=round(scoring_seconds, 3),
    )
    journal.append(answered)
    return answered


def _describe(outcome: _Outcome) -> str:
    if isinstance(outcome, _Failed):
        return f"failed after {outcome.attempts} attempt(s): {outcome.error}"
    verdict = "correct" if outcome.counts_as_correct else "wrong"
    tokens = outcome.completion_tokens
    details = [f"{outcome.generation_seconds:.1f} s"] + ([f"{tokens} tokens"] if tokens else [])
    if outcome.truncated:
        details.append("truncated at the token limit")
    if outcome.attempts > 1:
        details.append(f"{outcome.attempts} attempts")
    return f"{verdict} ({', '.join(details)})"


_RetryHook = Callable[[str | None, str | None, Exception, float, int], None]
"""Told of every retry: Runtime, Work item (or None), the error, the wait and the attempt that failed."""


class _Retrying:
    """Calls a Runtime, retrying transient errors after each backoff wait."""

    def __init__(
        self,
        backoff_seconds: Sequence[float],
        sleep: Callable[[float], None],
        progress: Callable[[str], None],
    ) -> None:
        self._backoff = list(backoff_seconds)
        self._sleep = sleep
        self._progress = progress
        self.attempts = 0
        """How many attempts the latest call made, the failed ones included."""
        self.on_retry: _RetryHook | None = None

    def __call__(self, call: Callable[[], T], what: str, runtime: str | None = None, item: str | None = None) -> T:
        """Run ``call``; ``what`` names it in the progress lines about retries.

        ``runtime`` and ``item`` say whom the call is for, for ``on_retry``.
        """
        self.attempts = 0
        timeouts = 0
        for wait in [*self._backoff, None]:
            self.attempts += 1
            try:
                return call()
            except (RuntimeUnavailable, RuntimeRequestFailed) as error:
                timeouts += isinstance(error, RuntimeTimeout)
                if wait is None or not _is_transient(error) or timeouts >= MAX_TIMEOUTS_PER_CALL:
                    raise
                self._progress(f"{what}: {error} Retrying in {wait:g} s.")
                if self.on_retry:
                    self.on_retry(runtime, item, error, wait, self.attempts)
            self._sleep(wait)
        raise AssertionError("unreachable: the last attempt returns or raises")


def _is_transient(error: Exception) -> bool:
    if isinstance(error, RuntimeRequestFailed):
        return error.status_code in TRANSIENT_STATUS_CODES
    return isinstance(error, RuntimeUnavailable)


class _Journal:
    """Append-only record of a run's progress, one JSON object per line.

    Every line is flushed to disk before the next question starts. A line
    cut short by a kill is dropped when the journal is read back.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self.records: list[_Record] = []
        if path.exists():
            self._read()

    def _read(self) -> None:
        text = self._path.read_text(encoding="utf-8")
        lines = text.split("\n")
        complete = lines[:-1]  # the part after the last newline is empty or cut short
        self.records = [_from_record(json.loads(line)) for line in complete if line.strip()]
        if lines[-1]:
            _write_atomically(self._path, "".join(line + "\n" for line in complete).encode("utf-8"))

    def append(self, record: _Record) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(record.to_record(), ensure_ascii=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
        self.records.append(record)

    def outcomes(self, runtime: str) -> dict[int, _Outcome]:
        """The latest outcome of every question this Runtime was asked."""
        return {
            r.index: r
            for r in self.records
            if isinstance(r, (_Answered, _Failed)) and r.runtime == runtime
        }

    def is_answered(self, runtime: str, index: int) -> bool:
        return isinstance(self.outcomes(runtime).get(index), _Answered)

    def cold_load_seconds(self, runtime: str) -> float | None:
        """The first load of the run: a resumed run can find the model still in memory."""
        loads = [r.seconds for r in self.records if isinstance(r, _Load) and r.runtime == runtime]
        return loads[0] if loads else None


class _Manifest:
    """When the run first started, and the Runtime versions it saw."""

    def __init__(self, path: Path, data: dict[str, Any]) -> None:
        self._path = path
        self._data = data

    @classmethod
    def open(cls, path: Path, now: datetime) -> "_Manifest":
        if path.exists():
            return cls(path, json.loads(path.read_text(encoding="utf-8")))
        manifest = cls(path, {"started_at": now.isoformat(), "runtime_versions": {}})
        manifest._save()
        return manifest

    @property
    def started_at(self) -> datetime:
        return datetime.fromisoformat(self._data["started_at"])

    @property
    def runtime_versions(self) -> dict[str, str | None]:
        versions: dict[str, str | None] = self._data["runtime_versions"]
        return versions

    def record_version(self, runtime: str, version: str | None) -> None:
        self._data["runtime_versions"][runtime] = version
        self._save()

    def _save(self) -> None:
        _write_atomically(self._path, (json.dumps(self._data, indent=2) + "\n").encode("utf-8"))


def _write_atomically(path: Path, content: bytes) -> None:
    """Write ``path`` so that a kill or power loss leaves either the old or the new content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


def _result(
    comparison: RuntimeComparison,
    selection: str,
    manifest: _Manifest,
    journal: _Journal,
    machine: MachineDescription,
    run_dir: Path,
) -> dict[str, Any]:
    indices = [p.index for p in comparison.problems]
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "kind": "benchmark-run",
        "run_id": run_dir.name,
        "started_at": manifest.started_at.isoformat(),
        **model_fields(
            comparison.model,
            comparison.model_file,
            comparison.thinking_mode,
            comparison.sampling,
            comparison.reasoning_effort,
        ),
        "benchmark": {"name": comparison.benchmark, "questions": len(indices), "selection": selection},
        "machine": machine_field(machine, manifest.runtime_versions),
        "results": [_aggregate(journal, runtime.name, comparison.problems) for runtime in comparison.runtimes],
    }


def _aggregate(journal: _Journal, runtime: str, problems: Sequence[BenchmarkQuestion]) -> dict[str, Any]:
    all_outcomes = journal.outcomes(runtime)
    outcomes = [all_outcomes[p.index] for p in sorted(problems, key=lambda p: p.index)]
    answered = [o for o in outcomes if isinstance(o, _Answered)]
    failed = [o for o in outcomes if isinstance(o, _Failed)]
    correct = sum(1 for o in answered if o.counts_as_correct)
    checksum_lines = "".join(f"{o.index} {o.raw_response_sha256}\n" for o in answered)
    subjects = _by_subject(problems, all_outcomes)
    unparseable = [o.index for o in answered if o.extracted is None and not o.truncated]
    return {
        "runtime": runtime,
        "answered": len(answered),
        "correct": correct,
        "failed": len(failed),
        # Finished answers with no answer to extract, e.g. no option letter; they count as wrong.
        "unparseable": len(unparseable),
        "unparseable_indices": unparseable,
        # Attempts beyond the first; journals from before attempts were recorded count as none.
        "retries": sum(o.attempts - 1 for o in outcomes),
        "truncated": sum(1 for o in answered if o.truncated),
        # With Thinking mode off, anything above 0 means the Runtime did not switch it off.
        "reasoned": sum(1 for o in answered if o.reasoned),
        "accuracy": round(correct / len(outcomes), 4) if outcomes else None,
        "failures": [{"index": o.index, "error": o.error, "attempts": o.attempts} for o in failed],
        "raw_responses_sha256": hashlib.sha256(checksum_lines.encode("utf-8")).hexdigest(),
        "performance": _performance(answered, journal.cold_load_seconds(runtime)),
        **({"subjects": subjects} if subjects else {}),
    }


def _by_subject(
    problems: Sequence[BenchmarkQuestion], outcomes: dict[int, _Outcome]
) -> dict[str, dict[str, Any]]:
    """Accuracy per subject, as overall: failed questions count as asked and wrong."""
    asked: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    for problem in problems:
        if problem.subject is None:
            continue
        outcome = outcomes[problem.index]
        asked[problem.subject] += 1
        correct[problem.subject] += isinstance(outcome, _Answered) and outcome.counts_as_correct
    return {
        subject: {
            "questions": asked[subject],
            "correct": correct[subject],
            "accuracy": round(correct[subject] / asked[subject], 4),
        }
        for subject in sorted(asked)
    }


def _performance(answered: Sequence[_Answered], load_seconds: float | None) -> dict[str, Any]:
    """Totals over the answered questions; throughput is total completion tokens over total generation time."""
    generation_seconds = sum(o.generation_seconds for o in answered)
    scoring_seconds = sum(o.scoring_seconds or 0.0 for o in answered)
    counted = [o for o in answered if o.completion_tokens is not None]
    completion_tokens = sum(o.completion_tokens or 0 for o in counted) if counted else None
    counted_seconds = sum(o.generation_seconds for o in counted)
    return {
        "load_seconds": load_seconds,
        "generation_seconds": round(generation_seconds, 3),
        # Scoring time on top of generation, e.g. HumanEval+'s tests; the Run monitor counts both per item.
        "scoring_seconds": round(scoring_seconds, 3),
        "prompt_tokens": sum(o.prompt_tokens or 0 for o in answered) if counted else None,
        "completion_tokens": completion_tokens,
        "tokens_per_second": tokens_per_second(completion_tokens, counted_seconds),
    }
