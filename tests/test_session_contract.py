"""The file contract a Measurement session writes for the Run monitor (ADR-0005, docs/run-monitor.md)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from harness.benchmark_run import RunInterrupted
from harness.measurement_session import read_jsonl

from fakes import MODEL_FILE
from test_benchmark_run import FIRST_START, RESTART, FakeRuntimes, run


def session_dir(tmp_path: Path) -> Path:
    return next((tmp_path / "runs").rglob("plan.json")).parent


def events(tmp_path: Path) -> list[dict[str, Any]]:
    return read_jsonl(session_dir(tmp_path) / "events.jsonl")


def of_type(tmp_path: Path, kind: str) -> list[dict[str, Any]]:
    return [e for e in events(tmp_path) if e["type"] == kind]


class FakeWallClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def contract_run(fake: FakeRuntimes, tmp_path: Path, **extra: Any) -> Path:
    extra.setdefault("command", "uv run harness gsm8k --start 0 --count 5")
    extra.setdefault("wall_clock", FakeWallClock(extra.get("now", FIRST_START)))
    extra.setdefault("sample_machine", lambda: {"gpu_percent": 97.0, "temperature_c": 80.0})
    return run(fake, tmp_path, **extra)


def test_the_run_plan_lists_every_run_configuration_with_its_settings_and_ordered_items(
    tmp_path: Path,
) -> None:
    contract_run(FakeRuntimes(), tmp_path, request_timeout_seconds=1800, item_estimate_seconds=60)

    plan = json.loads((session_dir(tmp_path) / "plan.json").read_text(encoding="utf-8"))

    assert plan["session_id"] == session_dir(tmp_path).parent.name
    assert plan["kind"] == "gsm8k"
    assert plan["command"] == "uv run harness gsm8k --start 0 --count 5"
    assert [c["id"] for c in plan["configurations"]] == ["localai", "ollama"]
    localai = plan["configurations"][0]
    assert localai["items"] == ["0", "1", "2", "3", "4"]
    assert localai["item_estimate_seconds"] == 60
    settings = localai["settings"]
    assert settings["model_file"] == MODEL_FILE.name
    assert settings["model_file_sha256"] == MODEL_FILE.sha256
    assert settings["quantization"] == "Q4_K_M"
    assert settings["runtime"] == "localai"
    assert settings["thinking_mode"] == "on"
    assert settings["sampling_profile"] == "vendor"
    assert settings["selection"] == "range-0-4"
    assert settings["max_tokens"] == 12_000
    assert settings["context_window"] == 16_384
    assert settings["request_timeout_seconds"] == 1800
    assert localai["prior_key"] == {
        "kind": "gsm8k",
        "model_file": MODEL_FILE.name,
        "runtime": "localai",
        "thinking_mode": "on",
        "sampling_profile": "vendor",
    }
    # The contract never changes the run id.
    run(FakeRuntimes(), tmp_path / "plain")
    assert session_dir(tmp_path).parent.name == next((tmp_path / "plain" / "runs").rglob("journal.jsonl")).parent.name


def test_events_follow_the_run_from_start_to_a_completed_end(tmp_path: Path) -> None:
    fake = FakeRuntimes()
    fake.wrong = {("ollama", 3)}
    contract_run(fake, tmp_path)

    kinds = [e["type"] for e in events(tmp_path)]
    assert kinds[0] == "session_started"
    assert kinds[-1] == "session_ended"
    assert of_type(tmp_path, "session_ended")[0]["reason"] == "completed"
    assert [e["configuration"] for e in of_type(tmp_path, "configuration_started")] == ["localai", "ollama"]
    assert of_type(tmp_path, "configuration_started")[0]["runtime_version"] == "1.0"
    assert [e["seconds"] for e in of_type(tmp_path, "model_loaded")] == [9.0, 9.0]
    assert len(of_type(tmp_path, "model_unloaded")) == 2
    assert len(of_type(tmp_path, "item_started")) == 10
    finished = of_type(tmp_path, "item_finished")
    assert [(e["configuration"], e["item"]) for e in finished][:2] == [("localai", "0"), ("localai", "1")]
    wrong = next(e for e in finished if (e["configuration"], e["item"]) == ("ollama", "3"))
    assert wrong["seconds"] == 1.0
    assert wrong["metrics"]["correct"] is False
    assert wrong["metrics"]["truncated"] is False
    assert wrong["metrics"]["completion_tokens"] == 100
    assert all(e["t"] for e in events(tmp_path))


def test_retries_and_failures_are_events(tmp_path: Path) -> None:
    from test_benchmark_run import unavailable

    fake = FakeRuntimes()
    fake.faults[("ollama", 2)] = [unavailable(500)] * 4
    contract_run(fake, tmp_path)

    retried = of_type(tmp_path, "item_retried")
    assert [(e["configuration"], e["item"], e["attempt"]) for e in retried] == [
        ("ollama", "2", 1),
        ("ollama", "2", 2),
        ("ollama", "2", 3),
    ]
    assert retried[0]["wait_seconds"] == 10.0
    failed = of_type(tmp_path, "item_failed")
    assert [(e["item"], e["attempts"]) for e in failed] == [("2", 4)]


def test_a_rate_limit_retry_is_a_rate_limited_wait(tmp_path: Path) -> None:
    from test_benchmark_run import unavailable

    fake = FakeRuntimes()
    fake.faults[("localai", 1)] = [unavailable(429)]
    contract_run(fake, tmp_path)

    assert [(e["configuration"], e["seconds"]) for e in of_type(tmp_path, "rate_limited")] == [("localai", 10.0)]


def test_items_report_their_cost_when_the_run_has_prices(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path, item_cost=lambda prompt, completion: (prompt + 2 * completion) / 1000)

    costs = [e["metrics"]["cost_usd"] for e in of_type(tmp_path, "item_finished")]
    # 50 prompt and 100 completion tokens per answer.
    assert costs == [0.25] * 10


def test_items_report_no_cost_without_prices(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path)

    assert all("cost_usd" not in e["metrics"] for e in of_type(tmp_path, "item_finished"))


def test_ctrl_c_ends_the_session_as_interrupted(tmp_path: Path) -> None:
    fake = FakeRuntimes()
    fake.kill_after = 3
    with pytest.raises(KeyboardInterrupt):
        contract_run(fake, tmp_path)

    assert of_type(tmp_path, "session_ended")[-1]["reason"] == "interrupted"


def test_losing_a_runtime_ends_the_session_with_that_reason(tmp_path: Path) -> None:
    fake = FakeRuntimes()
    fake.down.add("ollama")
    with pytest.raises(RunInterrupted):
        contract_run(fake, tmp_path)

    assert of_type(tmp_path, "runtime_unreachable")[0]["runtime"] == "ollama"
    ended = of_type(tmp_path, "session_ended")[-1]
    assert ended["reason"] == "runtime_lost"
    assert "ollama" in ended["detail"]


def test_a_resumed_session_keeps_its_plan_and_appends_to_its_events(tmp_path: Path) -> None:
    fake = FakeRuntimes()
    fake.kill_after = 3
    with pytest.raises(KeyboardInterrupt):
        contract_run(fake, tmp_path)
    plan_before = (session_dir(tmp_path) / "plan.json").read_text(encoding="utf-8")

    fake.kill_after = None
    contract_run(fake, tmp_path, now=RESTART)

    assert (session_dir(tmp_path) / "plan.json").read_text(encoding="utf-8") == plan_before
    assert [e["type"] for e in of_type(tmp_path, "session_started")] == ["session_started"] * 2
    finished = of_type(tmp_path, "item_finished")
    assert len(finished) == 10
    assert not any(e.get("from_journal") for e in finished)


def test_a_run_started_before_the_contract_resumes_and_reports_its_journaled_items(tmp_path: Path) -> None:
    fake = FakeRuntimes()
    fake.kill_after = 3
    with pytest.raises(KeyboardInterrupt):
        run(fake, tmp_path)  # the old code path: no contract
    journal = next((tmp_path / "runs").rglob("journal.jsonl"))
    journal_before = journal.read_text(encoding="utf-8")
    run_dir_before = journal.parent

    fake.kill_after = None
    contract_run(fake, tmp_path, now=RESTART)

    assert session_dir(tmp_path).parent == run_dir_before
    assert journal.read_text(encoding="utf-8").startswith(journal_before)
    replayed = [e for e in of_type(tmp_path, "item_finished") if e.get("from_journal")]
    assert [(e["configuration"], e["item"]) for e in replayed] == [("localai", "0"), ("localai", "1"), ("localai", "2")]
    assert replayed[0]["seconds"] == 1.0
    assert len(of_type(tmp_path, "item_finished")) == 10


def test_machine_state_samples_double_as_the_heartbeat_and_summarise_into_the_result(
    tmp_path: Path,
) -> None:
    path = contract_run(FakeRuntimes(), tmp_path)

    samples = read_jsonl(session_dir(tmp_path) / "machine.jsonl")
    assert samples, "at least one sample is written when the session starts"
    assert samples[0]["gpu_percent"] == 97.0
    assert samples[0]["t"]
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["machine_state"]["temperature_c"] == {"mean": 80.0, "max": 80.0}
    assert result["machine_state"]["thermal_throttling"] is None


def test_a_failing_sampler_never_stops_the_run(tmp_path: Path) -> None:
    def broken() -> dict[str, Any]:
        raise OSError("nvidia-smi vanished")

    path = contract_run(FakeRuntimes(), tmp_path, sample_machine=broken)

    assert path.exists()
    samples = read_jsonl(session_dir(tmp_path) / "machine.jsonl")
    assert samples and set(samples[0]) == {"t"}


def test_a_run_without_a_command_writes_no_contract(tmp_path: Path) -> None:
    run(FakeRuntimes(), tmp_path)

    assert not list((tmp_path / "runs").rglob("plan.json"))


def test_read_jsonl_drops_a_line_cut_short(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text('{"type": "a"}\n{"type": "b"}\n{"type": "c', encoding="utf-8")

    assert [e["type"] for e in read_jsonl(path)] == ["a", "b"]


def test_wall_clock_defaults_to_utc() -> None:
    from harness.measurement_session import utc_now

    assert utc_now().tzinfo == UTC



@pytest.mark.parametrize(
    ("error", "reason", "detail"),
    [
        (KeyboardInterrupt(), "interrupted", None),
        (ConnectionError("ollama is gone"), "runtime_lost", "ollama is gone"),
        (ValueError("bad"), "crashed", "ValueError: bad"),
    ],
)
def test_a_running_session_records_why_it_stopped(
    tmp_path: Path, error: BaseException, reason: str, detail: str | None
) -> None:
    from harness.measurement_session import MeasurementSession

    session = MeasurementSession.start(
        tmp_path, session_id="s", kind="fake", title="fake", command="uv run harness fake",
        machine_id="m", configurations=[],
    )
    with pytest.raises(type(error)):
        with session.running(lambda: {}, lost=(ConnectionError,)):
            raise error

    [ended] = [e for e in read_jsonl(tmp_path / "events.jsonl") if e["type"] == "session_ended"]
    assert ended["reason"] == reason
    assert ended.get("detail") == detail
    assert read_jsonl(tmp_path / "machine.jsonl"), "the heartbeat ran"
