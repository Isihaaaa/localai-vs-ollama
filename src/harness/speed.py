"""Speed measurements (#10): one Model file on every Runtime, in the fully-in-VRAM Hardware profile.

Per Runtime, strictly one after the other:

1. Model load time, timed several times, each time from an unloaded model.
2. VRAM in use before and after loading, and the Runtime container's RAM.
3. One warm-up request, not measured.
4. For each concurrency level (1, 4, 8): several rounds, each sending that many streamed
   requests at once. Each request opens with its own number, so no request reuses another's
   cached prompt prefix and time to first token includes processing the prompt. Per request: time to first token and decode tokens/s. Per round:
   throughput, all completion tokens over the round's wall time.
5. Unload, so the next Runtime has the VRAM to itself.

Every metric is stored with its spread over the repetitions (n, mean, median, stdev, min, max). Thinking mode
is off, so each request generates text of comparable length up to ``MAX_TOKENS``.

The VRAM + RAM offload Hardware profile (Qwen3.6-35B-A3B) is deferred until after the
2026-12-10 presentation.
"""

import itertools
import re
import statistics
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from harness.machine import REPO_ROOT, Host, MachineDescription
from harness.model_file import ModelFile
from harness.results import machine_field, model_fields, stamp, write_result
from harness.runtimes import Runtime, StreamTiming, ThinkingMode
from harness.sampling import SamplingProfile

RESULT_SCHEMA_VERSION = 1
THINKING_MODE = ThinkingMode.OFF
HARDWARE_PROFILE = "vram"
CONCURRENCY_LEVELS = (1, 4, 8)
ROUNDS = 3
LOADS = 3
MAX_TOKENS = 512
PROMPT = (
    "Write a detailed, well-structured technical article of about 600 words on how a "
    "city's public transport network is planned: demand forecasting, route design, "
    "timetabling, fleet sizing and accessibility. Use plain prose, no lists."
)


class MemoryProbe(Protocol):
    """Where memory readings come from. ``HostMemory`` asks the real machine."""

    def vram_used_mb(self) -> int | None:
        """VRAM in use on all GPUs, by every process; None where it cannot be read."""
        ...

    def runtime_ram_mb(self, runtime: str) -> int | None:
        """RAM used by the Runtime's container; None where it cannot be read."""
        ...


def run_speed(
    *,
    runtimes: Sequence[Runtime],
    model: str,
    model_file: ModelFile,
    reasoning_effort: str,
    sampling: SamplingProfile,
    machine: MachineDescription,
    results_dir: Path,
    now: datetime,
    memory: MemoryProbe,
    levels: Sequence[int] = CONCURRENCY_LEVELS,
    rounds: int = ROUNDS,
    loads: int = LOADS,
    max_tokens: int = MAX_TOKENS,
    prompt: str = PROMPT,
    clock: Callable[[], float] = time.perf_counter,
    progress: Callable[[str], None] = lambda line: None,
) -> Path:
    """Measure every Runtime in turn and write one ``kind: speed-run`` result file.

    Nothing is written unless every Runtime finished. ``reasoning_effort`` is
    Thinking mode off for this Model (``models.Model.reasoning_effort``).
    """
    versions: dict[str, str | None] = {}
    per_runtime: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []

    numbers = itertools.count(1)

    def stream(runtime: Runtime, label: str) -> StreamTiming:
        text = f"{label} {next(numbers)}. {prompt}"
        return runtime.stream_chat(model, text, reasoning_effort, sampling, max_tokens=max_tokens, clock=clock)

    for runtime in runtimes:
        versions[runtime.name] = runtime.version()
        unloads = not runtime.keeps_model_loaded
        if unloads:
            runtime.unload(model)
        vram_before = memory.vram_used_mb()
        load_seconds: list[float] = []
        if unloads:
            for load in range(loads):
                if load > 0:
                    runtime.unload(model)
                started = clock()
                runtime.load(model)
                load_seconds.append(clock() - started)
                progress(f"{runtime.name}: load {load + 1}/{loads} {load_seconds[-1]:.1f} s")
        else:
            runtime.load(model)  # only makes sure it answers; its load time is not measured
        vram_loaded = memory.vram_used_mb()
        ram_loaded = memory.runtime_ram_mb(runtime.name)
        stream(runtime, "Warm-up request")

        vram_readings = [v for v in (vram_loaded,) if v is not None]
        for level in levels:
            measured: list[tuple[list[StreamTiming], float]] = []
            for round_number in range(rounds):
                with ThreadPoolExecutor(max_workers=level) as pool:
                    started = clock()
                    timings = list(pool.map(lambda _: stream(runtime, "Request"), range(level)))
                    seconds = clock() - started
                measured.append((timings, seconds))
                progress(
                    f"{runtime.name}: {level} concurrent, round {round_number + 1}/{rounds}: "
                    f"{_round_entry(timings, seconds)['tokens_per_second']} tok/s"
                )
            vram = memory.vram_used_mb()
            if vram is not None:
                vram_readings.append(vram)
            entries.append(_level_entry(runtime.name, level, measured))
        if unloads:
            runtime.unload(model)

        per_runtime.append(
            {
                "runtime": runtime.name,
                # vLLM loads its one Model at container start and never unloads it.
                "load_seconds": summarize(load_seconds) if unloads else None,
                "memory": {
                    "vram_used_mb_before_load": vram_before,
                    "vram_used_mb_loaded": vram_loaded,
                    "vram_used_mb_peak": max(vram_readings) if vram_readings else None,
                    "vram_model_mb": (
                        vram_loaded - vram_before
                        if unloads and vram_loaded is not None and vram_before is not None
                        else None
                    ),
                    "ram_mb_loaded": ram_loaded,
                },
            }
        )

    started_at = stamp(now)
    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "kind": "speed-run",
        "started_at": now.isoformat(),
        **model_fields(model, model_file, THINKING_MODE, sampling, reasoning_effort),
        "hardware_profile": HARDWARE_PROFILE,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "warm_up_requests": 1,
        "rounds": rounds,
        "machine": machine_field(machine, versions),
        "runtimes": per_runtime,
        "results": entries,
    }
    return write_result(results_dir / machine.machine_id / f"{started_at}-speed-{model}.json", result)


def _round_entry(timings: Sequence[StreamTiming], seconds: float) -> dict[str, Any]:
    tokens = sum(t.completion_tokens for t in timings)
    return {
        "seconds": round(seconds, 3),
        "completion_tokens": tokens,
        "tokens_per_second": round(tokens / seconds, 2) if seconds > 0 else None,
        "requests": [
            {
                "seconds": round(t.seconds, 3),
                "time_to_first_token": None if t.time_to_first_token is None else round(t.time_to_first_token, 3),
                "completion_tokens": t.completion_tokens,
                "tokens_counted_from": t.tokens_counted_from,
            }
            for t in timings
        ],
    }


def _level_entry(runtime: str, level: int, measured: list[tuple[list[StreamTiming], float]]) -> dict[str, Any]:
    rounds = [_round_entry(round_timings, seconds) for round_timings, seconds in measured]
    timings = [t for round_timings, _ in measured for t in round_timings]
    throughput = summarize([r["tokens_per_second"] for r in rounds if r["tokens_per_second"] is not None])
    counted_from = sorted({t.tokens_counted_from for t in timings})
    return {
        "runtime": runtime,
        "concurrency": level,
        # What the speed chart plots (chart_data.SpeedMeasurement): mean throughput of the rounds.
        "tokens_per_second": throughput["mean"] if throughput else None,
        "aggregate_tokens_per_second": throughput,
        "decode_tokens_per_second": summarize(
            [rate for t in timings if (rate := t.decode_tokens_per_second) is not None]
        ),
        "time_to_first_token_seconds": summarize(
            [t.time_to_first_token for t in timings if t.time_to_first_token is not None]
        ),
        "completion_tokens": summarize([float(t.completion_tokens) for t in timings]),
        "tokens_counted_from": counted_from[0] if len(counted_from) == 1 else "mixed",
        "rounds": rounds,
    }


def summarize(values: Sequence[float]) -> dict[str, Any] | None:
    """The spread of repeated measurements; ``stdev`` needs at least two."""
    if not values:
        return None
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 3),
        "median": round(statistics.median(values), 3),
        "stdev": round(statistics.stdev(values), 3) if len(values) > 1 else None,
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


_UNITS_MB = {"B": 1 / 1024**2, "KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0, "TiB": 1024.0**2,
             "kB": 1e3 / 1024**2, "MB": 1e6 / 1024**2, "GB": 1e9 / 1024**2}


class HostMemory:
    """Memory readings on the machine: ``nvidia-smi`` for VRAM, ``docker stats`` for container RAM.

    Both are None on a machine without them (macOS, where the Runtimes run natively).
    """

    def __init__(self, host: Host) -> None:
        self._host = host

    def vram_used_mb(self) -> int | None:
        output = self._host.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        values = [line.strip() for line in (output or "").splitlines() if line.strip()]
        if not values or not all(v.isdigit() for v in values):
            return None
        return sum(int(v) for v in values)

    def runtime_ram_mb(self, runtime: str) -> int | None:
        compose = str(REPO_ROOT / "docker-compose.yml")
        container = (self._host.run(["docker", "compose", "-f", compose, "ps", "-q", runtime]) or "").strip()
        if not container:
            return None
        usage = self._host.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container])
        match = re.match(r"\s*([\d.]+)\s*([A-Za-z]+)", usage or "")
        if not match or match.group(2) not in _UNITS_MB:
            return None
        return round(float(match.group(1)) * _UNITS_MB[match.group(2)])
