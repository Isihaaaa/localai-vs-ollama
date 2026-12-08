"""Speed and resource measurements (#10): timing streamed requests, rounds and the result file."""

import itertools
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from harness.chart_data import load_results
from harness.results import write_result
from harness.runtimes import LocalAI, Ollama, Runtime, Vllm
from harness.speed import (
    Instruments,
    PeakWatcher,
    Round,
    RequestSample,
    level_entry,
    measure,
    parse_docker_mem,
    stream_one,
)

from fakes import LOCALAI_URL, MACHINE, MODEL, MODEL_FILE, OLLAMA_URL

NOW = datetime(2026, 12, 9, 10, 0, tzinfo=UTC)


def sse(*chunks: dict[str, Any]) -> bytes:
    return b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"


def delta(text: str, field: str = "content") -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {field: text}}]}


class FakeServer:
    """Streams three content chunks and a usage chunk for every chat request."""

    def __init__(self, usage: int | None = 120) -> None:
        self.usage = usage
        self.chats: list[dict[str, Any]] = []
        self.unloads = 0
        self.lock = threading.Lock()

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/version", "/api/version"):
            return httpx.Response(200, json={"version": "1.0"})
        if path in ("/backend/shutdown", "/api/generate"):
            with self.lock:
                self.unloads += 1
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        if not body.get("stream"):  # the one-token load request
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}}]})
        with self.lock:
            self.chats.append(body)
        chunks = [delta("A fridge "), delta("moves heat "), delta("outside.")]
        if self.usage is not None:
            chunks.append({"choices": [], "usage": {"completion_tokens": self.usage}})
        return httpx.Response(200, content=sse(*chunks), headers={"content-type": "text/event-stream"})


def client(server: FakeServer) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(server.handler))


def ticking() -> Any:
    """A clock that advances one second on every reading."""
    counter = itertools.count()
    lock = threading.Lock()

    def clock() -> float:
        with lock:
            return float(next(counter))

    return clock


def test_a_request_is_timed_from_sending_to_its_last_chunk() -> None:
    runtime = LocalAI(client(FakeServer()), LOCALAI_URL)
    sample = stream_one(runtime, MODEL, 512, ticking())
    # Readings: sent at 0, first content at 1, end of stream at 2.
    assert sample == RequestSample(ttft_seconds=1.0, completion_tokens=120, seconds=2.0)
    assert sample.tokens_per_second == 120.0


def test_without_a_usage_chunk_the_content_chunks_are_counted() -> None:
    runtime = LocalAI(client(FakeServer(usage=None)), LOCALAI_URL)
    assert stream_one(runtime, MODEL, 512, ticking()).completion_tokens == 3


def test_a_reasoning_delta_counts_as_the_first_token() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse(delta("hm", "reasoning_content"), delta("ok")))

    runtime = LocalAI(httpx.Client(transport=httpx.MockTransport(handler)), LOCALAI_URL)
    assert stream_one(runtime, MODEL, 512, ticking()).ttft_seconds == 1.0


def test_requests_are_streamed_with_thinking_off_greedy_and_the_token_limit() -> None:
    server = FakeServer()
    stream_one(LocalAI(client(server), LOCALAI_URL), MODEL, 256, ticking())
    [body] = server.chats
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert (body["reasoning_effort"], body["temperature"], body["max_tokens"]) == ("none", 0.0, 256)


def test_vllm_gets_its_own_thinking_switch_when_streaming() -> None:
    server = FakeServer()
    stream_one(Vllm(client(server), "http://vllm:8000"), MODEL, 256, ticking())
    assert server.chats[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_level_reports_the_median_round_and_its_spread() -> None:
    def round_(seconds: float) -> Round:
        return Round([RequestSample(0.5, 100, 2.5), RequestSample(0.7, 100, 3.0)], seconds)

    entry = level_entry("ollama", 4, [round_(2.0), round_(4.0), round_(5.0)], 9000, 2048)
    assert entry["tokens_per_second"] == 50.0  # 200 tokens in 4 s, the median round
    assert entry["tokens_per_second_spread"] == {"median": 50.0, "min": 40.0, "max": 100.0}
    assert entry["ttft_seconds"] == {"median": 0.6, "min": 0.5, "max": 0.7}
    assert (entry["vram_peak_mib"], entry["ram_mib"]) == (9000, 2048)


def test_the_peak_watcher_keeps_the_highest_reading() -> None:
    readings = [100, 300, 200, None]
    seen: list[int | None] = []
    done = threading.Event()

    def read() -> int | None:
        value = readings[min(len(seen), len(readings) - 1)]
        seen.append(value)
        if len(seen) >= len(readings):
            done.set()
        return value

    with PeakWatcher(read, interval=0.001) as watcher:
        assert done.wait(5)
    assert watcher.peak == 300


def test_docker_memory_usage_is_read_as_mib() -> None:
    assert parse_docker_mem("1.5GiB / 31.06GiB") == 1536
    assert parse_docker_mem("812.4MiB / 31.06GiB") == 812
    assert parse_docker_mem("--") is None


def measured(tmp_path: Path) -> tuple[dict[str, Any], FakeServer]:
    server = FakeServer()
    http = client(server)
    runtimes: list[Runtime] = [LocalAI(http, LOCALAI_URL), Ollama(http, OLLAMA_URL)]
    document = measure(
        runtimes,
        MODEL,
        MODEL_FILE,
        MACHINE,
        NOW,
        levels=[1, 4],
        samples=2,
        instruments=Instruments(clock=ticking(), vram_mib=lambda: 9000, container_mib=lambda name: 2048, vram_interval=0.001),
    )
    return document, server


def test_an_unload_of_a_model_that_is_not_loaded_is_not_an_error() -> None:
    server = FakeServer()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/backend/shutdown":
            return httpx.Response(404, json={"error": {"message": "Resource not found"}})
        return server.handler(request)

    runtime = LocalAI(httpx.Client(transport=httpx.MockTransport(handler)), LOCALAI_URL)
    document = measure(
        [runtime], MODEL, MODEL_FILE, MACHINE, NOW, levels=[1], samples=1,
        instruments=Instruments(clock=ticking(), vram_mib=lambda: None, container_mib=lambda name: None),
    )
    assert document["results"][0]["rounds"] == 1


def test_every_runtime_and_level_is_measured_with_a_warm_up_and_load_samples(tmp_path: Path) -> None:
    document, server = measured(tmp_path)
    assert [(e["runtime"], e["concurrency"], e["rounds"]) for e in document["results"]] == [
        ("localai", 1, 2), ("localai", 4, 2), ("ollama", 1, 2), ("ollama", 4, 2)
    ]
    # Per Runtime: 1 warm-up + 2 rounds x 1 + 2 rounds x 4 streamed requests.
    assert len(server.chats) == 2 * (1 + 2 + 8)
    assert len(document["load_seconds"]["localai"]["samples"]) == 3
    assert document["machine"]["runtime_versions"] == {"localai": "1.0", "ollama": "1.0"}


def test_the_charts_read_the_speed_result(tmp_path: Path) -> None:
    document, _ = measured(tmp_path)
    write_result(tmp_path / "results" / MACHINE.machine_id / "speed.json", document)
    speed = load_results(tmp_path / "results").speed
    assert sorted((s.runtime, s.concurrency) for s in speed) == [
        ("localai", 1), ("localai", 4), ("ollama", 1), ("ollama", 4)
    ]
    assert all(s.tokens_per_second > 0 for s in speed)


def test_a_watched_speed_run_reports_load_samples_warm_up_and_rounds_as_work_items(tmp_path: Path) -> None:
    from harness.measurement_session import MeasurementSession, read_jsonl
    from harness.speed import plan

    server = FakeServer()
    http = client(server)
    runtimes: list[Runtime] = [LocalAI(http, LOCALAI_URL), Ollama(http, OLLAMA_URL)]
    configurations = plan(runtimes, MODEL, MODEL_FILE, levels=[1, 4], samples=2, max_tokens=512)
    session = MeasurementSession.start(
        tmp_path / "session",
        session_id="speed",
        kind="speed",
        title="speed",
        command="uv run harness speed",
        machine_id=MACHINE.machine_id,
        configurations=configurations,
    )
    measure(
        runtimes, MODEL, MODEL_FILE, MACHINE, NOW, levels=[1, 4], samples=2,
        instruments=Instruments(clock=ticking(), vram_mib=lambda: None, container_mib=lambda name: None),
        session=session,
    )

    items = ["load-1", "load-2", "load-3", "warm-up", "x1-1", "x1-2", "x4-1", "x4-2"]
    assert [(c.id, list(c.items)) for c in configurations] == [("localai", items), ("ollama", items)]
    settings = configurations[0].settings
    assert (settings["kind"], settings["runtime"], settings["thinking_mode"], settings["max_tokens"]) == (
        "speed", "localai", "off", 512
    )
    events = read_jsonl(tmp_path / "session" / "events.jsonl")
    finished = [(e["configuration"], e["item"]) for e in events if e["type"] == "item_finished"]
    assert finished == [("localai", i) for i in items] + [("ollama", i) for i in items]
    started = [(e["configuration"], e["item"]) for e in events if e["type"] == "item_started"]
    assert started == finished
    loads = [e for e in events if e["type"] == "model_loaded"]
    assert len(loads) == 6 and all(e["seconds"] > 0 for e in loads)
    assert [e["runtime_version"] for e in events if e["type"] == "configuration_started"] == ["1.0", "1.0"]
    x4 = next(e for e in events if e["type"] == "item_finished" and e["item"] == "x4-1")
    assert x4["metrics"]["requests"] == 4
    assert x4["metrics"]["completion_tokens"] > 0
    assert x4["seconds"] > 0
