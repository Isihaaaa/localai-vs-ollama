import json
import re
from datetime import UTC, datetime
from pathlib import Path

from starlette.testclient import TestClient

from harness.monitor.sessions import SessionStore
from harness.monitor.web import STATIC_DIR, create_app

from test_benchmark_run import FakeRuntimes
from test_session_contract import contract_run


def client(tmp_path: Path, key: str | None = None) -> TestClient:
    store = SessionStore(tmp_path / "runs", tmp_path / "results", clock=lambda: datetime(2026, 12, 12, tzinfo=UTC))
    return TestClient(create_app(store, access_key=key, poll_seconds=0.01))


def test_the_page_and_the_session_list_are_served(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path)
    web = client(tmp_path)

    assert "Run monitor" in web.get("/").text
    sessions = web.get("/api/sessions").json()
    assert [s["state"] for s in sessions] == ["completed"]
    detail = web.get(f"/api/sessions/{sessions[0]['id']}").json()
    assert detail["configurations"][0]["id"] == "localai"
    assert web.get("/api/sessions/nope").status_code == 404


def test_the_detail_view_streams_as_server_sent_events(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path)
    web = client(tmp_path)
    session_id = web.get("/api/sessions").json()[0]["id"]

    with web.stream("GET", f"/stream/sessions/{session_id}") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        first = next(response.iter_lines())

    assert first.startswith("data: ")
    assert json.loads(first.removeprefix("data: "))["id"] == session_id


def test_the_page_loads_nothing_from_the_internet(tmp_path: Path) -> None:
    web = client(tmp_path)
    page = web.get("/").text

    assert not re.search(r"""(src|href)=["']?(https?:)?//""", page)
    assert web.get("/static/vendor/uPlot.iife.min.js").status_code == 200
    assert web.get("/static/vendor/uPlot.min.css").status_code == 200
    assert (STATIC_DIR / "vendor" / "uPlot.LICENSE").exists()


def test_with_an_access_key_every_request_needs_it(tmp_path: Path) -> None:
    web = client(tmp_path, key="s3cret")

    assert web.get("/").status_code == 403
    assert web.get("/api/sessions").status_code == 403
    assert web.get("/static/vendor/uPlot.min.css").status_code == 403
    assert web.get("/api/sessions?key=wrong").status_code == 403
    assert web.get("/api/sessions?key=s3cret").status_code == 200


def test_the_page_hands_the_key_on_as_a_cookie_for_its_own_requests(tmp_path: Path) -> None:
    web = client(tmp_path, key="s3cret")

    assert web.get("/?key=s3cret").status_code == 200
    assert web.get("/api/sessions").status_code == 200  # the cookie set by the page
