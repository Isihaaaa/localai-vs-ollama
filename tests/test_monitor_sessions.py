"""The Run monitor reads Measurement sessions from their contract files only."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from harness.measurement_session import MeasurementSession, PlannedConfiguration
from harness.monitor.sessions import SessionStore

from test_benchmark_run import FakeRuntimes
from test_session_contract import contract_run

START = datetime(2026, 12, 12, 22, 0, tzinfo=UTC)
MACHINE_ID = "rtx-3080-test"


class Clock:
    """A wall clock the test moves by hand."""

    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def tick(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def agent_kind_session(tmp_path: Path, clock: Clock, *, items: int = 4) -> MeasurementSession:
    """A fake kind of work, unlike GSM8K: Agent-task-like items with phases and an API cost."""
    return MeasurementSession.start(
        tmp_path / "runs" / MACHINE_ID / "agent-pilot-1" / "session",
        session_id="agent-pilot-1",
        kind="agent-trial",
        title="Agent trial pilot, Reference model",
        command="uv run harness agent --task pilot",
        machine_id=MACHINE_ID,
        configurations=[
            PlannedConfiguration(
                id="sonnet",
                settings={"runtime": "reference", "model": "claude-sonnet-5-5", "request_timeout_seconds": 1800},
                items=[f"repeat-{i}" for i in range(items)],
                item_estimate_seconds=1800,
            )
        ],
        wall_clock=clock,
    )


def store(tmp_path: Path, clock: Clock) -> SessionStore:
    return SessionStore(tmp_path / "runs", tmp_path / "results", clock=clock)


def test_a_new_kind_of_work_shows_up_with_its_phases_and_its_cost(tmp_path: Path) -> None:
    clock = Clock(START)
    session = agent_kind_session(tmp_path, clock)
    session.sample(lambda: {"gpu_percent": 10.0})
    for i in range(2):
        session.event("item_started", configuration="sonnet", item=f"repeat-{i}")
        clock.tick(600)
        session.item_finished(
            "sonnet", f"repeat-{i}", seconds=600, metrics={"correct": i == 0, "tool_calls": 20, "cost_usd": 0.5}
        )
    session.event("rate_limited", configuration="sonnet", seconds=12.5)
    session.event("item_started", configuration="sonnet", item="repeat-2")
    clock.tick(30)
    session.event("item_phase", configuration="sonnet", item="repeat-2", phase="tool calls", done=7, total=50)
    session.sample(lambda: {"gpu_percent": 12.0})
    clock.tick(10)

    detail = store(tmp_path, clock).detail("agent-pilot-1")

    assert detail is not None
    assert detail["state"] == "running"
    assert detail["progress"]["done"] == 2 and detail["progress"]["total"] == 4
    running = detail["running"]
    assert running["item"] == "repeat-2"
    assert running["phase"] == {"t": running["phase"]["t"], "phase": "tool calls", "done": 7, "total": 50}
    assert running["elapsed_seconds"] == 40.0
    assert running["usual_seconds"] == 600.0
    assert running["timeout_seconds"] == 1800
    results = detail["configurations"][0]["results"]
    assert results["accuracy"] == 0.5
    assert results["sums"]["tool_calls"] == 40
    assert detail["cost"]["so_far_usd"] == 1.0
    assert detail["cost"]["expected_total_usd"] == {"low": pytest.approx(1.85), "high": pytest.approx(2.15)}
    assert detail["cost"]["rate_limit_wait_seconds"] == 12.5
    assert detail["machine"]["series"]["gpu_percent"] == [10.0, 12.0]
    # The phases are shown on the running item only: they are not steps of their own.
    assert detail["configurations"][0]["total"] == 4


def test_sessions_without_cost_metrics_have_no_cost_panel(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path)

    session_id = store(tmp_path, Clock(START)).summaries()[0]["id"]
    detail = store(tmp_path, Clock(START)).detail(session_id)

    assert detail is not None and detail["cost"] is None


def test_a_gsm8k_run_is_followed_end_to_end(tmp_path: Path) -> None:
    fake = FakeRuntimes()
    fake.wrong = {("ollama", 3)}
    fake.truncated = {("localai", 1)}
    contract_run(fake, tmp_path)

    summaries = store(tmp_path, Clock(START)).summaries()
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary["state"] == "completed"
    assert summary["kind"] == "gsm8k"
    assert summary["eta"] is None
    assert summary["progress"]["per_runtime"] == {
        "localai": {"done": 5, "total": 5},
        "ollama": {"done": 5, "total": 5},
    }
    detail = store(tmp_path, Clock(START)).detail(summary["id"])
    assert detail is not None
    localai, ollama = detail["configurations"]
    assert ollama["results"]["accuracy"] == 0.8
    assert localai["results"]["counts"]["truncated"] == 1
    assert localai["settings"]["runtime_version"] == "1.0"
    assert localai["settings"]["quantization"] == "Q4_K_M"
    assert detail["speed"]["per_configuration"]["localai"]["load_seconds"] == [9.0]
    assert detail["speed"]["per_configuration"]["localai"]["tokens_per_second"] == 100.0
    assert detail["machine"]["latest"]["temperature_c"] == 80.0


def test_a_session_without_a_heartbeat_for_30_s_is_interrupted_and_shows_how_to_resume(tmp_path: Path) -> None:
    clock = Clock(START)
    session = agent_kind_session(tmp_path, clock)
    session.sample(lambda: {})
    session.event("item_started", configuration="sonnet", item="repeat-0")

    clock.tick(25)
    assert store(tmp_path, clock).summaries()[0]["state"] == "running"

    clock.tick(10)
    summary = store(tmp_path, clock).summaries()[0]
    assert summary["state"] == "interrupted"
    assert summary["stop_reason"] is None
    assert summary["resume_command"] == "uv run harness agent --task pilot"


def test_an_ended_session_shows_its_stop_reason(tmp_path: Path) -> None:
    clock = Clock(START)
    session = agent_kind_session(tmp_path, clock)
    session.event("session_ended", reason="runtime_lost", detail="ollama is not reachable")

    summary = store(tmp_path, clock).summaries()[0]

    assert (summary["state"], summary["stop_reason"]) == ("interrupted", "runtime_lost")
    assert summary["stop_detail"] == "ollama is not reachable"
    assert summary["resume_command"]


def test_running_sessions_are_listed_first(tmp_path: Path) -> None:
    clock = Clock(START)
    old = agent_kind_session(tmp_path, clock)
    old.event("session_ended", reason="completed")
    clock.tick(3600)
    contract_run(FakeRuntimes(), tmp_path)  # completed, at the fake runner's own times
    fresh = MeasurementSession.start(
        tmp_path / "runs" / MACHINE_ID / "fresh" / "session",
        session_id="fresh",
        kind="speed",
        title="Speed",
        command="uv run harness speed",
        machine_id=MACHINE_ID,
        configurations=[],
        wall_clock=clock,
    )
    fresh.sample(lambda: {})

    states = [(s["id"], s["state"]) for s in store(tmp_path, clock).summaries()]

    assert states[0] == ("fresh", "running")


def test_sessions_from_before_the_contract_are_not_shown(tmp_path: Path) -> None:
    old_run = tmp_path / "runs" / MACHINE_ID / "gsm8k-qwen3.5-9b-0123456789ab"
    old_run.mkdir(parents=True)
    (old_run / "journal.jsonl").write_text('{"type": "load", "runtime": "localai", "seconds": 9}\n')

    assert store(tmp_path, Clock(START)).summaries() == []


def test_a_resumed_session_asks_its_failed_items_again(tmp_path: Path) -> None:
    clock = Clock(START)
    session = agent_kind_session(tmp_path, clock)
    session.event("item_failed", configuration="sonnet", item="repeat-0", error="boom", attempts=4)
    assert store(tmp_path, clock).summaries()[0]["progress"]["done"] == 1

    agent_kind_session(tmp_path, clock)  # started again: resume

    assert store(tmp_path, clock).summaries()[0]["progress"]["done"] == 0


def write_result(
    tmp_path: Path, runtime: str, answered: int, generation_seconds: float, scoring_seconds: float | None = None
) -> None:
    performance = {"generation_seconds": generation_seconds}
    if scoring_seconds is not None:
        performance["scoring_seconds"] = scoring_seconds
    result: dict[str, Any] = {
        "kind": "benchmark-run",
        "benchmark": {"name": "gsm8k"},
        "model_file": {"name": "Qwen3.5-9B-Q4_K_M.gguf"},
        "thinking_mode": "on",
        "sampling": {"profile": "vendor"},
        "results": [
            {"runtime": runtime, "answered": answered, "performance": performance}
        ],
    }
    folder = tmp_path / "results" / MACHINE_ID
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{runtime}-{answered}.json").write_text(json.dumps(result))


def gsm8k_session(tmp_path: Path, clock: Clock) -> MeasurementSession:
    key = {
        "kind": "gsm8k",
        "model_file": "Qwen3.5-9B-Q4_K_M.gguf",
        "thinking_mode": "on",
        "sampling_profile": "vendor",
    }
    return MeasurementSession.start(
        tmp_path / "runs" / MACHINE_ID / "gsm8k-x" / "session",
        session_id="gsm8k-x",
        kind="gsm8k",
        title="GSM8K",
        command="uv run harness gsm8k",
        machine_id=MACHINE_ID,
        configurations=[
            PlannedConfiguration(
                id=runtime,
                settings={"runtime": runtime},
                items=[str(i) for i in range(100)],
                item_estimate_seconds=60,
                prior_key={**key, "runtime": runtime},
            )
            for runtime in ("localai", "ollama")
        ],
        wall_clock=clock,
    )


def test_the_remaining_time_uses_this_machines_earlier_results_as_a_prior(tmp_path: Path) -> None:
    clock = Clock(START)
    write_result(tmp_path, "localai", answered=50, generation_seconds=5000)  # 100 s per item
    gsm8k_session(tmp_path, clock).sample(lambda: {})

    detail = store(tmp_path, clock).detail("gsm8k-x")

    assert detail is not None
    localai, ollama = detail["configurations"]
    assert localai["item_band"]["source"] == "prior"
    assert localai["item_band"]["low"] == 75.0
    assert ollama["item_band"]["source"] == "assumed"
    assert ollama["remaining"]["assumed"] is True
    assert detail["eta"]["assumed"] is True
    assert "assumed" in detail["eta"]["text"]
    assert detail["eta"]["low_seconds"] == round(100 * 75 + 100 * 30)


def test_the_prior_counts_scoring_time_too(tmp_path: Path) -> None:
    clock = Clock(START)
    write_result(tmp_path, "localai", answered=50, generation_seconds=4000, scoring_seconds=1000)
    gsm8k_session(tmp_path, clock).sample(lambda: {})

    detail = store(tmp_path, clock).detail("gsm8k-x")

    assert detail is not None
    assert detail["configurations"][0]["item_band"]["low"] == 75.0  # 100 s per item, as with no scoring


def test_tokens_per_second_counts_only_generation_time_when_an_item_also_runs_tests(tmp_path: Path) -> None:
    clock = Clock(START)
    session = gsm8k_session(tmp_path, clock)
    session.item_finished(
        "localai", "0", seconds=4.0, metrics={"completion_tokens": 100, "generation_seconds": 1.0}
    )
    session.item_finished("localai", "1", seconds=2.0, metrics={"completion_tokens": 100})
    session.sample(lambda: {})

    detail = store(tmp_path, clock).detail("gsm8k-x")

    assert detail is not None
    assert [i["tokens_per_second"] for i in detail["speed"]["items"]] == [100.0, 50.0]
    assert detail["speed"]["per_configuration"]["localai"]["tokens_per_second"] == round(200 / 3, 2)
    assert detail["speed"]["per_configuration"]["localai"]["median_item_seconds"] == 3.0


def test_measured_items_take_over_from_the_prior(tmp_path: Path) -> None:
    clock = Clock(START)
    write_result(tmp_path, "localai", answered=50, generation_seconds=5000)
    session = gsm8k_session(tmp_path, clock)
    for i in range(10):
        session.item_finished("localai", str(i), seconds=20.0, metrics={})
    session.sample(lambda: {})

    detail = store(tmp_path, clock).detail("gsm8k-x")

    assert detail is not None
    assert detail["configurations"][0]["item_band"] == {"low": 17.0, "high": 23.0, "source": "measured"}


def test_items_replayed_from_an_old_journal_count_as_done_but_not_as_measured(tmp_path: Path) -> None:
    clock = Clock(START)
    session = gsm8k_session(tmp_path, clock)
    session.item_finished("localai", "0", seconds=5.0, metrics={}, from_journal=True)

    detail = store(tmp_path, clock).detail("gsm8k-x")

    assert detail is not None
    assert detail["configurations"][0]["done"] == 1
    assert detail["configurations"][0]["item_band"]["source"] == "assumed"


def test_a_line_being_written_is_read_once_it_is_complete(tmp_path: Path) -> None:
    clock = Clock(START)
    session = agent_kind_session(tmp_path, clock)
    reader = store(tmp_path, clock)
    events = session.directory / "events.jsonl"
    reader.summaries()
    line = json.dumps({"t": clock().isoformat(), "type": "item_failed", "configuration": "sonnet", "item": "repeat-0", "error": "x", "attempts": 1})

    with events.open("a", encoding="utf-8") as file:
        file.write(line[:20])
    assert reader.summaries()[0]["progress"]["done"] == 0
    with events.open("a", encoding="utf-8") as file:
        file.write(line[20:] + "\n")
    assert reader.summaries()[0]["progress"]["done"] == 1


def test_the_running_item_lists_the_phases_it_has_gone_through(tmp_path: Path) -> None:
    clock = Clock(START)
    session = agent_kind_session(tmp_path, clock)
    session.event("item_started", configuration="sonnet", item="repeat-0")
    session.event("item_phase", configuration="sonnet", item="repeat-0", phase="generation")
    session.event("item_phase", configuration="sonnet", item="repeat-0", phase="test execution")
    session.event("item_phase", configuration="sonnet", item="repeat-0", phase="test execution", done=2, total=5)
    session.sample(lambda: {})

    detail = store(tmp_path, clock).detail("agent-pilot-1")

    assert detail is not None
    assert detail["running"]["phases"] == ["generation", "test execution"]
    assert detail["running"]["phase"]["done"] == 2


@pytest.mark.parametrize(
    ("event", "text", "warn"),
    [
        ({"type": "session_started"}, "Session started", False),
        ({"type": "configuration_started", "configuration": "localai", "runtime_version": "v4.1"},
         "Started localai (v4.1)", False),
        ({"type": "model_loaded", "configuration": "localai", "model": "m", "seconds": 9.5},
         "localai: loaded m in 9.5 s", False),
        ({"type": "item_finished", "configuration": "localai", "item": "7", "seconds": 61.2,
          "metrics": {"correct": False, "truncated": True}},
         "localai #7: 61.2 s, wrong, truncated", False),
        ({"type": "item_finished", "configuration": "localai", "item": "7", "seconds": 1.0, "metrics": {"correct": True}},
         "localai #7: 1.0 s, correct", False),
        ({"type": "item_retried", "configuration": "ollama", "item": "2", "attempt": 1, "reason": "HTTP 500",
          "wait_seconds": 10.0}, "ollama #2: attempt 1 failed (HTTP 500), retrying in 10 s", True),
        ({"type": "item_failed", "configuration": "ollama", "item": "2", "error": "HTTP 500", "attempts": 4},
         "ollama #2 failed after 4 attempts: HTTP 500", True),
        ({"type": "runtime_unreachable", "runtime": "ollama", "error": "refused", "wait_seconds": 30.0},
         "ollama unreachable (refused), retrying in 30 s", True),
        ({"type": "rate_limited", "configuration": "claude-api", "seconds": 12.0},
         "claude-api: rate limited, waiting 12 s", True),
        ({"type": "session_ended", "reason": "completed", "result": "r.json"}, "Session completed: r.json", False),
        ({"type": "session_ended", "reason": "interrupted"}, "Session stopped with Ctrl+C", True),
        ({"type": "session_ended", "reason": "runtime_lost", "detail": "gone"},
         "Session stopped after losing the Runtime: gone", True),
        ({"type": "something_new", "x": 1}, "something_new x=1", False),
    ],
)
def test_events_read_as_plain_lines(event: dict[str, Any], text: str, warn: bool) -> None:
    from harness.monitor.sessions import describe_event

    assert describe_event(event) == (text, warn)


def test_the_detail_carries_the_event_log_newest_first(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path)
    detail = SessionStore(tmp_path / "runs", tmp_path / "results").summaries()[0]
    full = SessionStore(tmp_path / "runs", tmp_path / "results").detail(detail["id"])

    assert full is not None
    assert full["log"][0]["text"].startswith("Session completed")
    assert full["log"][-1]["text"] == "Session started"
    assert {"t", "text", "warn"} <= set(full["log"][0])
    assert not any(e["text"].endswith(" started") and "#" in e["text"] for e in full["log"])


def test_work_that_is_not_resumed_says_its_command_starts_it_again(tmp_path: Path) -> None:
    clock = Clock(START)
    MeasurementSession.start(
        tmp_path / "runs" / MACHINE_ID / "speed-1" / "session",
        session_id="speed-1", kind="speed", title="speed", command="uv run harness speed",
        machine_id=MACHINE_ID, configurations=[], resumable=False, wall_clock=clock,
    )
    clock.tick(60)

    [summary] = store(tmp_path, clock).summaries()

    assert summary["state"] == "interrupted"
    assert summary["resumable"] is False
    assert summary["resume_command"] == "uv run harness speed"
