"""Runtime speed and resource measurements (#10): ``uv run harness speed``.

For one Model file on each Runtime, one after the other:

- **Load time:** the model is unloaded, then a one-token request is timed; several samples.
- **Warm-up:** one full request, not counted.
- **Concurrency 1 / 4 / 8:** per level, several rounds of that many simultaneous streamed
  requests, all with the same long-answer prompt, Thinking mode off and greedy decoding, so
  every request generates about the same number of tokens.

Per request: time to first token (the first content or reasoning delta), completion tokens
(from the usage chunk, else the number of content chunks) and its own tokens per second
after the first token. Per round: aggregate throughput, all completion tokens over the
round's wall time. A level reports the median round with its spread.

During each level the GPU's used memory is polled (``nvidia-smi``), and the Runtime
container's memory is read once at its end (``docker stats``). Both are whole-machine or
whole-container figures: the peak includes the desktop's own VRAM use.

The result file has ``kind: speed-run``; ``chart_data`` reads ``runtime``, ``concurrency``
and ``tokens_per_second`` from each entry of ``results``.
"""

import re
import statistics
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from harness.machine import MachineDescription
from harness.measurement_session import MeasurementSession, PlannedConfiguration, quantization
from harness.model_file import ModelFile
from harness.results import machine_field, stamp
from harness.runtimes import CONTEXT_WINDOW, Runtime, RuntimeRequestFailed, ThinkingMode
from harness.sampling import GREEDY, SamplingProfile

LEVELS = (1, 4, 8)
SAMPLES = 3
LOAD_SAMPLES = 3
MAX_TOKENS = 512
PROMPT = (
    "Explain in plain prose, in about 400 words, how a household refrigerator keeps food cold: "
    "the refrigerant cycle, the compressor, the condenser and evaporator coils, and the thermostat."
)
SAMPLING: SamplingProfile = GREEDY
"""Greedy, so every request generates about the same tokens and rounds are comparable."""
VRAM_POLL_SECONDS = 0.5
ITEM_ESTIMATE_SECONDS = 20.0
"""A rough duration of one load sample, warm-up or round, for the Run monitor before anything is measured."""

Clock = Callable[[], float]


@dataclass(frozen=True)
class RequestSample:
    ttft_seconds: float | None
    """None if no token arrived."""
    completion_tokens: int
    seconds: float
    """From sending the request to the end of the stream."""

    @property
    def tokens_per_second(self) -> float | None:
        """Generation speed after the first token, the way a reader sees text appear."""
        if self.ttft_seconds is None:
            return None
        generating = self.seconds - self.ttft_seconds
        return self.completion_tokens / generating if generating > 0 else None


@dataclass(frozen=True)
class Round:
    requests: list[RequestSample]
    seconds: float

    @property
    def tokens_per_second(self) -> float:
        """Aggregate throughput: every request's tokens over the round's wall time."""
        total = sum(r.completion_tokens for r in self.requests)
        return total / self.seconds if self.seconds > 0 else 0.0


def stream_one(runtime: Runtime, model: str, max_tokens: int, clock: Clock) -> RequestSample:
    """One streamed request, timed from sending it to its last chunk."""
    started = clock()
    first: float | None = None
    usage_tokens: int | None = None
    chunks = 0
    for chunk in runtime.stream_chat(model, PROMPT, ThinkingMode.OFF.reasoning_effort, SAMPLING, max_tokens):
        usage = chunk.get("usage")
        if usage and usage.get("completion_tokens") is not None:
            usage_tokens = int(usage["completion_tokens"])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                if first is None:
                    first = clock()
                chunks += 1
    ended = clock()
    return RequestSample(
        ttft_seconds=None if first is None else first - started,
        completion_tokens=usage_tokens if usage_tokens is not None else chunks,
        seconds=ended - started,
    )


def run_round(runtime: Runtime, model: str, concurrency: int, max_tokens: int, clock: Clock) -> Round:
    """``concurrency`` requests sent at once; the round ends when the last one does."""
    started = clock()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(stream_one, runtime, model, max_tokens, clock) for _ in range(concurrency)]
        requests = [f.result() for f in futures]
    return Round(requests=requests, seconds=clock() - started)


class PeakWatcher:
    """Polls a reading in a background thread and keeps its peak."""

    def __init__(self, read: Callable[[], int | None], interval: float = VRAM_POLL_SECONDS) -> None:
        self._read = read
        self._interval = interval
        self._peak: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while True:
            self._sample()
            if self._stop.wait(self._interval):
                return

    def _sample(self) -> None:
        value = self._read()
        if value is not None and (self._peak is None or value > self._peak):
            self._peak = value

    def __enter__(self) -> "PeakWatcher":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()

    @property
    def peak(self) -> int | None:
        return self._peak


def nvidia_smi_used_mib() -> int | None:
    """Used memory of the first GPU, in MiB; None where nvidia-smi is missing."""
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        return int(output.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


_SIZE = re.compile(r"([\d.]+)\s*([KMG]i?B|B)")
_MIB = {"B": 1 / 2**20, "KiB": 1 / 1024, "KB": 1 / 1024, "MiB": 1, "MB": 1, "GiB": 1024, "GB": 1024}


def parse_docker_mem(usage: str) -> int | None:
    """``1.234GiB / 31.06GiB`` (``docker stats`` MemUsage) as MiB used."""
    match = _SIZE.search(usage.split("/")[0])
    return round(float(match.group(1)) * _MIB[match.group(2)]) if match else None


def docker_container_mib(runtime: str) -> int | None:
    """Memory of the Runtime's compose container; None if it is not running in Docker."""
    try:
        output = subprocess.run(
            ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", f"localai-vs-ollama-{runtime}-1"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_docker_mem(output)


def _spread(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def level_entry(
    runtime: str, concurrency: int, rounds: Sequence[Round], vram_peak_mib: int | None, ram_mib: int | None
) -> dict[str, Any]:
    throughputs = [r.tokens_per_second for r in rounds]
    requests = [q for r in rounds for q in r.requests]
    per_request = [s for q in requests if (s := q.tokens_per_second) is not None]
    ttfts = [q.ttft_seconds for q in requests if q.ttft_seconds is not None]
    return {
        "runtime": runtime,
        "concurrency": concurrency,
        "tokens_per_second": round(statistics.median(throughputs), 2) if throughputs else None,
        "tokens_per_second_spread": _spread(throughputs),
        "tokens_per_second_samples": [round(t, 2) for t in throughputs],
        "per_request_tokens_per_second": _spread(per_request),
        "ttft_seconds": _spread(ttfts),
        "completion_tokens_per_request": _spread([q.completion_tokens for q in requests]),
        "rounds": len(rounds),
        "vram_peak_mib": vram_peak_mib,
        "ram_mib": ram_mib,
    }


@dataclass
class Instruments:
    """What the measurement reads besides the Runtimes; replaced in tests."""

    clock: Clock = time.perf_counter
    vram_mib: Callable[[], int | None] = nvidia_smi_used_mib
    container_mib: Callable[[str], int | None] = docker_container_mib
    vram_interval: float = VRAM_POLL_SECONDS


def plan(
    runtimes: Sequence[Runtime],
    model: str,
    model_file: ModelFile,
    levels: Sequence[int] = LEVELS,
    samples: int = SAMPLES,
    max_tokens: int = MAX_TOKENS,
) -> list[PlannedConfiguration]:
    """The Run plan for the Run monitor: per Runtime, the load samples, the warm-up and every round."""
    items = [f"load-{n}" for n in range(1, LOAD_SAMPLES + 1)] + ["warm-up"]
    items += [f"x{c}-{n}" for c in levels for n in range(1, samples + 1)]
    return [
        PlannedConfiguration(
            id=runtime.name,
            settings={
                "kind": "speed",
                "model": model,
                "model_file": model_file.name,
                "model_file_sha256": model_file.sha256,
                "quantization": quantization(model_file.name),
                "runtime": runtime.name,
                "thinking_mode": ThinkingMode.OFF.value,
                "sampling_profile": SAMPLING.name,
                "sampling": SAMPLING.request_fields(),
                "selection": f"concurrency {'/'.join(map(str, levels))}, {samples} rounds each",
                "max_tokens": max_tokens,
                "context_window": CONTEXT_WINDOW,
            },
            items=items,
            item_estimate_seconds=ITEM_ESTIMATE_SECONDS,
        )
        for runtime in runtimes
    ]


class _Items:
    """Reports the Work items of one Runtime's measurement to the session, if there is one."""

    def __init__(self, session: MeasurementSession | None, runtime: str, clock: Clock) -> None:
        self._session = session
        self._runtime = runtime
        self._clock = clock
        self._started = 0.0

    def start(self, item: str) -> None:
        self._started = self._clock()
        if self._session:
            self._session.event("item_started", configuration=self._runtime, item=item)

    def finish(self, item: str, **metrics: Any) -> float:
        seconds = round(self._clock() - self._started, 3)
        if self._session:
            self._session.item_finished(self._runtime, item, seconds=seconds, metrics=metrics)
        return seconds

    def event(self, kind: str, **fields: Any) -> None:
        if self._session:
            self._session.event(kind, configuration=self._runtime, **fields)


def measure_runtime(
    runtime: Runtime,
    model: str,
    levels: Sequence[int],
    samples: int,
    max_tokens: int,
    instruments: Instruments,
    progress: Callable[[str], None],
    session: MeasurementSession | None = None,
) -> tuple[list[float], list[dict[str, Any]]]:
    """Load-time samples and one result entry per concurrency level."""
    clock = instruments.clock
    items = _Items(session, runtime.name, clock)
    load_seconds = []
    for number in range(1, LOAD_SAMPLES + 1):
        _unload(runtime, model)
        items.start(f"load-{number}")
        runtime.load(model)
        seconds = items.finish(f"load-{number}")
        load_seconds.append(seconds)
        items.event("model_loaded", model=model, seconds=seconds)
    progress(f"{runtime.name} load: {', '.join(f'{s:.1f} s' for s in load_seconds)}")
    items.start("warm-up")
    warm_up = stream_one(runtime, model, max_tokens, clock)  # not counted
    items.finish("warm-up", requests=1, completion_tokens=warm_up.completion_tokens)

    entries = []
    for concurrency in levels:
        with PeakWatcher(instruments.vram_mib, instruments.vram_interval) as vram:
            rounds = []
            for number in range(1, samples + 1):
                items.start(f"x{concurrency}-{number}")
                round_ = run_round(runtime, model, concurrency, max_tokens, clock)
                items.finish(
                    f"x{concurrency}-{number}",
                    requests=concurrency,
                    completion_tokens=sum(r.completion_tokens for r in round_.requests),
                )
                rounds.append(round_)
                progress(
                    f"{runtime.name} x{concurrency} round {number}/{samples}: "
                    f"{round_.tokens_per_second:.1f} tok/s in {round_.seconds:.1f} s"
                )
        entries.append(level_entry(runtime.name, concurrency, rounds, vram.peak, instruments.container_mib(runtime.name)))
    _unload(runtime, model)
    items.event("model_unloaded", model=model)
    return load_seconds, entries


def _unload(runtime: Runtime, model: str) -> None:
    """Unload, where LocalAI answers 404 for a model that is not loaded: already the goal."""
    try:
        runtime.unload(model)
    except RuntimeRequestFailed as error:
        if error.status_code != 404:
            raise


def measure(
    runtimes: Sequence[Runtime],
    model: str,
    model_file: ModelFile,
    machine: MachineDescription,
    now: datetime,
    levels: Sequence[int] = LEVELS,
    samples: int = SAMPLES,
    max_tokens: int = MAX_TOKENS,
    instruments: Instruments | None = None,
    progress: Callable[[str], None] = lambda line: None,
    session: MeasurementSession | None = None,
) -> dict[str, Any]:
    """Measure every Runtime in turn and return the ``speed-run`` result document.

    With a ``session``, every load sample, the warm-up and every round is a Work item of the
    Run monitor's contract (``plan`` gives the matching Run plan).
    """
    instruments = instruments or Instruments()
    versions: dict[str, str | None] = {}
    load: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    for runtime in runtimes:
        versions[runtime.name] = runtime.version()
        if session:
            session.event("configuration_started", configuration=runtime.name, runtime_version=versions[runtime.name])
        load_seconds, entries = measure_runtime(
            runtime, model, levels, samples, max_tokens, instruments, progress, session
        )
        load[runtime.name] = {**(_spread(load_seconds) or {}), "samples": load_seconds}
        results.extend(entries)
    return {
        "schema_version": 1,
        "kind": "speed-run",
        "started_at": now.isoformat(),
        "model": model,
        "model_file": model_file.to_dict(),
        "thinking_mode": ThinkingMode.OFF.value,
        "sampling": {"profile": SAMPLING.name, **SAMPLING.request_fields()},
        "context_window": CONTEXT_WINDOW,
        "max_tokens": max_tokens,
        "prompt": PROMPT,
        "samples_per_level": samples,
        "machine": machine_field(machine, versions),
        "load_seconds": load,
        "results": results,
    }


def result_name(now: datetime, model: str) -> str:
    return f"{stamp(now)}-speed-run-{model}.json"
