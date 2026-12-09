import asyncio
from datetime import UTC, datetime
from pathlib import Path

from textual.widgets import DataTable, Static

from harness.monitor.sessions import SessionStore
from harness.monitor.tui import (
    MonitorApp,
    SessionDetail,
    bar,
    header_markup,
    phases_markup,
    plan_markup,
    running_line,
    settings_line,
)

from test_benchmark_run import FakeRuntimes
from test_session_contract import contract_run


def test_the_terminal_view_lists_sessions_and_opens_one(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path)
    store = SessionStore(tmp_path / "runs", tmp_path / "results", clock=lambda: datetime(2026, 12, 12, tzinfo=UTC))
    app = MonitorApp(store)

    async def drive() -> tuple[int, dict[str, str]]:
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.pause()
            rows = app.screen.query_one(DataTable).row_count
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, SessionDetail)
            panels = {name: str(app.screen.query_one(f"#{name}", Static).render()) for name in ("hdr", "plan", "now", "machine", "events")}
            return rows, panels

    rows, panels = asyncio.run(drive())

    assert rows == 1
    assert "Completed" in panels["hdr"]
    assert "✓ localai" in panels["plan"] and "✓ ollama" in panels["plan"]
    assert "accuracy 100.0 %" in panels["plan"]
    assert "ollama: 5 finished · accuracy 100.0 %" in panels["now"]
    assert "Qwen3.5-9B-Q4_K_M.gguf · Q4_K_M · ollama 1.0" in panels["now"]
    assert "GPU 80 °C" in panels["machine"]
    assert "Session completed" in panels["events"]


def test_the_running_item_shows_elapsed_usual_and_timeout() -> None:
    line = running_line(
        {
            "configuration": "localai",
            "item": "17",
            "position": 18,
            "total": 200,
            "elapsed_seconds": 400,
            "usual_seconds": 90,
            "expected_seconds": 95,
            "timeout_seconds": 1800,
            "phase": {"phase": "test execution", "done": None},
        }
    )

    assert line == "localai item 17 (18/200) · test execution · elapsed 7 min · usual 2 min · timeout 30 min"


def test_settings_fit_on_one_line() -> None:
    assert settings_line({"model_file": "a.gguf", "runtime": "localai", "thinking_mode": "on"}) == (
        "a.gguf · localai · thinking on"
    )


def test_an_interrupted_session_shows_how_to_resume_above_the_panels() -> None:
    header = header_markup(
        {
            "title": "gsm8k qwen3.5-9b",
            "state": "interrupted",
            "stop_reason": "interrupted",
            "stop_detail": None,
            "resume_command": "uv run harness gsm8k --subset 200",
            "configurations": [],
            "running": None,
        }
    )

    assert "resume: [b]uv run harness gsm8k --subset 200[/]" in header
    assert "Interrupted · stopped with Ctrl+C" in header


def test_a_configuration_not_started_shows_its_estimate_and_whether_it_is_assumed() -> None:
    configuration = {
        "id": "ollama", "status": "pending", "done": 0, "total": 200, "settings": {"runtime": "ollama"},
        "results": {"finished": 0, "failed": 0, "retries": 0, "counts": {}, "sums": {}},
        "remaining": {"low": 9000, "high": 36000, "assumed": True},
        "item_band": {"low": 45, "high": 180, "source": "assumed"},
    }
    plan = plan_markup({"progress": {"done": 0, "total": 200, "per_runtime": {"ollama": {}}}, "configurations": [configuration]})

    assert "≈ 2 h 30 min–10 h 0 min left[/] [yellow]assumed[/]" in plan


def test_the_running_items_phases_highlight_the_current_one() -> None:
    markup = phases_markup({"phases": ["generation", "test execution"], "phase": {"phase": "test execution", "done": 2, "total": 5}})

    assert markup == "[grey50]generation[/] › [reverse magenta] test execution 2/5 [/]"


def test_bars_fill_in_eighths() -> None:
    assert bar(0.5, 4, "cyan") == "[cyan]██[/][grey30]░░[/]"
    assert bar(1.0, 2) == "[magenta]██[/][grey30][/]"
    assert bar(0.3125, 2) == "[magenta]▋[/][grey30]░[/]"
