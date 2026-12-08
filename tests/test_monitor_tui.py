import asyncio
from datetime import UTC, datetime
from pathlib import Path

from textual.widgets import DataTable, Static

from harness.monitor.sessions import SessionStore
from harness.monitor.tui import MonitorApp, SessionDetail, running_line, settings_line

from test_benchmark_run import FakeRuntimes
from test_session_contract import contract_run


def test_the_terminal_view_lists_sessions_and_opens_one(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path)
    store = SessionStore(tmp_path / "runs", tmp_path / "results", clock=lambda: datetime(2026, 12, 12, tzinfo=UTC))
    app = MonitorApp(store)

    async def drive() -> tuple[int, str, str]:
        async with app.run_test() as pilot:
            await pilot.pause()
            rows = app.screen.query_one(DataTable).row_count
            await pilot.press("enter")
            await pilot.pause()
            assert isinstance(app.screen, SessionDetail)
            results = str(app.screen.query_one("#results", Static).render())
            settings = str(app.screen.query_one("#settings", Static).render())
            return rows, results, settings

    rows, results, settings = asyncio.run(drive())

    assert rows == 1
    assert "localai: 5 finished · accuracy 100.0 %" in results
    assert "Qwen3.5-9B-Q4_K_M.gguf · Q4_K_M · ollama 1.0" in settings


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
