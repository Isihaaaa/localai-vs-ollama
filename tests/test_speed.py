"""Speed measurements (#10): tokens/s, time to first token, load time, memory, concurrency 1 / 4 / 8."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from harness.chart_data import load_results
from harness.runtimes import LocalAI, Ollama, RuntimeRequestFailed, ThinkingMode, Vllm
from harness.sampling import VENDOR
from harness.speed import HostMemory, run_speed, summarize

from fakes import LOCALAI_URL, MACHINE, MODEL, MODEL_FILE, OLLAMA_URL, FakeHost


def sse(*chunks: dict[str, Any]) -> bytes:
    """A streamed chat completion: one ``data:`` line per chunk, then ``[DONE]``."""
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


def delta(content: str | None = None, reasoning: str | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        d["content"] = content
    if reasoning is not None:
        d["reasoning_content"] = reasoning
    return {"choices": [{"index": 0, "delta": d}]}


def usage_chunk(completion_tokens: int) -> dict[str, Any]:
    return {"choices": [], "usage": {"prompt_tokens": 40, "completion_tokens": completion_tokens}}


def ticking_clock(*readings: float) -> Callable[[], float]:
    values: Iterator[float] = iter(readings)
    return lambda: next(values)


def streamed(body: bytes, clock: Callable[[], float], runtime: type[LocalAI] | type[Vllm] = LocalAI) -> tuple[Any, dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        timing = runtime(http, LOCALAI_URL).stream_chat(
            MODEL, "Write.", ThinkingMode.OFF.reasoning_effort, VENDOR, max_tokens=256, clock=clock
        )
    [request] = sent
    return timing, request


def test_a_streamed_request_records_time_to_first_token_and_tokens_from_usage() -> None:
    body = sse(delta(""), delta("Once"), delta(" upon"), delta(" a time"), usage_chunk(4))
    # start, first token, end
    timing, request = streamed(body, ticking_clock(10.0, 10.5, 12.5))

    assert timing.time_to_first_token == 0.5
    assert timing.seconds == 2.5
    assert timing.completion_tokens == 4
    assert timing.tokens_counted_from == "usage"
    assert request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}
    assert request["max_tokens"] == 256
    assert request["reasoning_effort"] == "none"
    assert request["temperature"] == VENDOR.temperature


def test_reasoning_counts_as_the_first_token() -> None:
    body = sse(delta(reasoning="Hmm"), delta("Hi"), usage_chunk(2))
    timing, _ = streamed(body, ticking_clock(0.0, 0.2, 1.0))
    assert timing.time_to_first_token == 0.2


def test_without_usage_the_streamed_chunks_are_counted() -> None:
    body = sse(delta(""), delta("a"), delta("b"), delta("c"))
    timing, _ = streamed(body, ticking_clock(0.0, 0.1, 1.0))
    assert timing.completion_tokens == 3
    assert timing.tokens_counted_from == "chunks"


def test_decode_rate_excludes_the_time_to_first_token() -> None:
    body = sse(delta("a"), usage_chunk(101))
    timing, _ = streamed(body, ticking_clock(0.0, 1.0, 3.0))
    # 100 tokens after the first one, in the 2 s after it arrived.
    assert timing.decode_tokens_per_second == 50.0


def test_vllm_streams_with_its_own_thinking_switch() -> None:
    body = sse(delta("a"), usage_chunk(1))
    _, request = streamed(body, ticking_clock(0.0, 0.1, 0.2), runtime=Vllm)
    assert request["chat_template_kwargs"] == {"enable_thinking": False}
    assert request["stream"] is True


def test_a_failed_stream_raises_with_the_runtime_name() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "out of memory"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http, pytest.raises(
        RuntimeRequestFailed, match="localai.*500.*out of memory"
    ):
        LocalAI(http, LOCALAI_URL).stream_chat(MODEL, "x", "none", VENDOR, max_tokens=8)


# --- The speed run: every Runtime in turn, load samples, warm-up, concurrency levels ---

NOW = datetime(2026, 12, 9, 10, 0, tzinfo=UTC)


class FakeSpeedRuntimes:
    """Plays LocalAI and Ollama, streaming a fixed answer, and records every request in order."""

    def __init__(self, tokens: int = 64, barrier: threading.Barrier | None = None) -> None:
        self.tokens = tokens
        self.barrier = barrier
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        self._lock = threading.Lock()

    def handler(self, request: httpx.Request) -> httpx.Response:
        runtime = request.url.host
        body = json.loads(request.content) if request.content else {}
        with self._lock:
            self.requests.append((runtime, request.url.path, body))
        if request.url.path in ("/version", "/api/version"):
            return httpx.Response(200, json={"version": f"{runtime}-1"})
        if request.url.path in ("/backend/shutdown", "/api/generate"):
            return httpx.Response(200, json={})
        if not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "Hi"}}]})
        if self.barrier is not None and not self.is_warm_up(body):
            self.barrier.wait(timeout=5)
        return httpx.Response(200, content=sse(delta("a"), usage_chunk(self.tokens)))

    def is_warm_up(self, body: dict[str, Any]) -> bool:
        return str(body["messages"][0]["content"]).startswith("Warm-up")

    def streamed(self, runtime: str) -> list[dict[str, Any]]:
        return [body for host, _, body in self.requests if host == runtime and body.get("stream")]


class FakeMemory:
    def __init__(self) -> None:
        self.vram = iter([1000, 7000, 7500, 7600, 7700] * 4)

    def vram_used_mb(self) -> int | None:
        return next(self.vram)

    def runtime_ram_mb(self, runtime: str) -> int | None:
        return {"localai": 900, "ollama": 600}.get(runtime)


def stepping_clock(step: float = 0.25) -> Callable[[], float]:
    """A thread-safe clock that moves ``step`` seconds on every reading."""
    lock = threading.Lock()
    now = [0.0]

    def read() -> float:
        with lock:
            now[0] += step
            return now[0]

    return read


def speed_run(
    fake: FakeSpeedRuntimes,
    tmp_path: Path,
    *,
    levels: tuple[int, ...] = (1, 4, 8),
    rounds: int = 2,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[Path, dict[str, Any]]:
    http = httpx.Client(transport=httpx.MockTransport(fake.handler))
    path = run_speed(
        runtimes=[LocalAI(http, LOCALAI_URL), Ollama(http, OLLAMA_URL)],
        model=MODEL,
        model_file=MODEL_FILE,
        reasoning_effort="none",
        sampling=VENDOR,
        machine=MACHINE,
        results_dir=tmp_path / "results",
        now=NOW,
        memory=FakeMemory(),
        levels=levels,
        rounds=rounds,
        loads=3,
        prompt="Write about rivers. " * 3,
        clock=clock,
    )
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_every_level_is_measured_per_runtime_in_the_shape_the_charts_read(tmp_path: Path) -> None:
    path, result = speed_run(FakeSpeedRuntimes(), tmp_path)

    assert path == tmp_path / "results" / "rtx-3080-test" / "20261209T100000Z-speed-qwen3.5-9b.json"
    assert result["kind"] == "speed-run"
    assert [(e["runtime"], e["concurrency"]) for e in result["results"]] == [
        ("localai", 1), ("localai", 4), ("localai", 8), ("ollama", 1), ("ollama", 4), ("ollama", 8),
    ]
    charted = load_results(tmp_path / "results").speed
    assert {(s.runtime, s.concurrency) for s in charted} == {
        (r, c) for r in ("localai", "ollama") for c in (1, 4, 8)
    }
    assert all(s.tokens_per_second > 0 for s in charted)


def test_the_run_configuration_is_recorded(tmp_path: Path) -> None:
    _, result = speed_run(FakeSpeedRuntimes(), tmp_path)

    assert result["model"] == MODEL
    assert result["model_file"] == MODEL_FILE.to_dict()
    assert result["thinking_mode"] == "off"
    assert result["reasoning_effort"] == "none"
    assert result["sampling"]["profile"] == "vendor"
    assert result["hardware_profile"] == "vram"
    assert result["context_window"] == 16_384
    assert result["machine"]["runtime_versions"] == {"localai": "localai-1", "ollama": "ollama-1"}
    assert result["rounds"] == 2


def test_each_round_sends_as_many_requests_as_the_level_after_one_warm_up(tmp_path: Path) -> None:
    fake = FakeSpeedRuntimes()
    _, result = speed_run(fake, tmp_path, rounds=3)

    for runtime in ("localai", "ollama"):
        streamed = fake.streamed(runtime)
        assert fake.is_warm_up(streamed[0])
        assert not any(fake.is_warm_up(b) for b in streamed[1:])
        assert len(streamed) == 1 + 3 * (1 + 4 + 8)
    entry = next(e for e in result["results"] if (e["runtime"], e["concurrency"]) == ("ollama", 8))
    assert len(entry["rounds"]) == 3
    assert all(len(r["requests"]) == 8 for r in entry["rounds"])


def test_the_requests_of_a_level_run_at_the_same_time(tmp_path: Path) -> None:
    # Every measured request waits until 4 are in flight; sent one by one, they would time out.
    fake = FakeSpeedRuntimes(barrier=threading.Barrier(4))
    _, result = speed_run(fake, tmp_path, levels=(4,), rounds=2)
    assert [e["concurrency"] for e in result["results"]] == [4, 4]


def test_throughput_is_all_tokens_of_a_round_over_its_wall_time(tmp_path: Path) -> None:
    _, result = speed_run(FakeSpeedRuntimes(tokens=64), tmp_path, clock=stepping_clock())

    for entry in result["results"]:
        rates = [r["completion_tokens"] / r["seconds"] for r in entry["rounds"]]
        assert all(r["completion_tokens"] == 64 * entry["concurrency"] for r in entry["rounds"])
        assert entry["aggregate_tokens_per_second"]["n"] == 2
        assert entry["tokens_per_second"] == pytest.approx(sum(rates) / len(rates), rel=1e-2)
        for key in ("time_to_first_token_seconds", "decode_tokens_per_second"):
            assert entry[key]["n"] == 2 * entry["concurrency"]
        assert entry["tokens_counted_from"] == "usage"


def test_load_time_is_sampled_from_an_unloaded_model_and_runtimes_take_turns(tmp_path: Path) -> None:
    fake = FakeSpeedRuntimes()
    _, result = speed_run(fake, tmp_path, levels=(1,), rounds=1)

    calls = [
        (host, "stream" if body.get("stream") else "load" if path == "/v1/chat/completions" else "unload")
        for host, path, body in fake.requests
        if "version" not in path
    ]
    per_runtime = ["unload", "load", "unload", "load", "unload", "load", "stream", "stream", "unload"]
    assert calls == [("localai", c) for c in per_runtime] + [("ollama", c) for c in per_runtime]
    loads = {r["runtime"]: r["load_seconds"] for r in result["runtimes"]}
    assert loads["localai"]["n"] == loads["ollama"]["n"] == 3


def test_memory_is_recorded_before_and_after_loading(tmp_path: Path) -> None:
    _, result = speed_run(FakeSpeedRuntimes(), tmp_path)

    localai = next(r for r in result["runtimes"] if r["runtime"] == "localai")
    assert localai["memory"] == {
        "vram_used_mb_before_load": 1000,
        "vram_used_mb_loaded": 7000,
        "vram_used_mb_peak": 7700,
        "vram_model_mb": 6000,
        "ram_mb_loaded": 900,
    }


def test_vllm_keeps_its_model_loaded_so_it_has_no_load_time(tmp_path: Path) -> None:
    fake = FakeSpeedRuntimes()
    http = httpx.Client(transport=httpx.MockTransport(fake.handler))
    path = run_speed(
        runtimes=[Vllm(http, "http://vllm:8000")],
        model=MODEL, model_file=MODEL_FILE, reasoning_effort="none", sampling=VENDOR, machine=MACHINE,
        results_dir=tmp_path, now=NOW, memory=FakeMemory(), levels=(1,), rounds=1, loads=3,
    )
    [runtime] = json.loads(path.read_text())["runtimes"]
    assert runtime["load_seconds"] is None


def test_summary_reports_the_spread() -> None:
    assert summarize([2.0, 4.0, 6.0]) == {
        "n": 3, "mean": 4.0, "median": 4.0, "stdev": 2.0, "min": 2.0, "max": 6.0,
    }
    single = summarize([5.0])
    assert single is not None and single["stdev"] is None
    assert summarize([]) is None


def test_host_memory_reads_vram_from_nvidia_smi_and_ram_from_docker() -> None:
    host = FakeHost()
    host.outputs["nvidia-smi --query-gpu=memory.used"] = "7123\n"
    host.outputs["docker compose"] = "abc123\n"
    host.outputs["docker stats"] = "1.5GiB / 31.2GiB\n"
    memory = HostMemory(host)

    assert memory.vram_used_mb() == 7123
    assert memory.runtime_ram_mb("ollama") == 1536
    compose = next(c for c in host.commands if c[:2] == ["docker", "compose"])
    assert compose[-1] == "ollama"


def test_host_memory_is_unknown_without_nvidia_smi_or_docker() -> None:
    memory = HostMemory(FakeHost(outputs={}))
    assert memory.vram_used_mb() is None
    assert memory.runtime_ram_mb("localai") is None


def test_unloading_a_model_localai_has_not_loaded_is_not_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"code": 404, "message": "Resource not found"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        LocalAI(http, LOCALAI_URL).unload(MODEL)


def test_other_unload_errors_from_localai_still_raise() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http, pytest.raises(RuntimeRequestFailed):
        LocalAI(http, LOCALAI_URL).unload(MODEL)


def test_every_request_has_its_own_prompt_so_no_prefix_cache_is_reused(tmp_path: Path) -> None:
    fake = FakeSpeedRuntimes()
    speed_run(fake, tmp_path, levels=(1, 4), rounds=2)

    for runtime in ("localai", "ollama"):
        prompts = [b["messages"][0]["content"] for b in fake.streamed(runtime)]
        assert len(set(prompts)) == len(prompts)
        assert all("Write about rivers." in p for p in prompts)
