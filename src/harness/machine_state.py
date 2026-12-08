"""Machine-state samples for the Run monitor: GPU load, VRAM, temperature, power draw and RAM.

The harness samples them itself (ADR-0005), so an overnight run's full curve exists even
when nobody watched, and tok/s can be read against thermal throttling. On Windows + NVIDIA
the GPU values come from ``nvidia-smi``; elsewhere (macOS) only RAM is reported, and a value
that cannot be read is left out or empty, never an error.
"""

from collections.abc import Callable
from typing import Any

import psutil

from harness.machine import Host
from harness.measurement_session import MachineSampler

_GPU_QUERY = (
    "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,"
    "clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.sw_thermal_slowdown"
)
_GPU_FIELDS = ("gpu_percent", "vram_used_mb", "vram_total_mb", "temperature_c", "power_w")
_MB = 1024**2

RamReader = Callable[[], tuple[int, int]]
"""Used and total RAM in bytes."""


def system_ram() -> tuple[int, int]:
    memory = psutil.virtual_memory()
    return int(memory.total - memory.available), int(memory.total)


def sample_machine_state(host: Host, ram: RamReader = system_ram, *, gpu: bool = True) -> dict[str, Any]:
    state: dict[str, Any] = _gpu_state(host) if gpu else {}
    used, total = ram()
    state["ram_used_mb"] = round(used / _MB, 1)
    state["ram_total_mb"] = round(total / _MB, 1)
    return state


def machine_sampler(host: Host, ram: RamReader = system_ram) -> MachineSampler:
    """A sampler for the heartbeat that stops calling ``nvidia-smi`` once it has failed to answer."""
    has_gpu = True

    def sample() -> dict[str, Any]:
        nonlocal has_gpu
        state = sample_machine_state(host, ram, gpu=has_gpu)
        has_gpu = has_gpu and "gpu_percent" in state
        return state

    return sample


def _gpu_state(host: Host) -> dict[str, Any]:
    output = host.run(["nvidia-smi", f"--query-gpu={_GPU_QUERY}", "--format=csv,noheader,nounits"])
    lines = (output or "").strip().splitlines()
    parts = [p.strip() for p in lines[0].split(",")] if lines else []
    if len(parts) != len(_GPU_FIELDS) + 2:
        return {}
    state: dict[str, Any] = {name: _number(value) for name, value in zip(_GPU_FIELDS, parts)}
    reasons = [p for p in parts[len(_GPU_FIELDS) :] if p in ("Active", "Not Active")]
    state["thermal_throttling"] = "Active" in reasons if reasons else None
    return state


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None
