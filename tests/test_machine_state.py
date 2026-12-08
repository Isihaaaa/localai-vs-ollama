from fakes import FakeHost, apple_silicon_mac

from harness.machine_state import machine_sampler, sample_machine_state

RAM = (20 * 1024**2 * 1024, 64 * 1024**2 * 1024)  # 20 GiB used of 64


def test_a_windows_nvidia_machine_reports_gpu_vram_temperature_power_and_ram() -> None:
    host = FakeHost(outputs={"nvidia-smi": "97, 9123, 16384, 83, 141.52, Not Active, Active\n"})

    state = sample_machine_state(host, ram=lambda: RAM)

    assert state == {
        "gpu_percent": 97.0,
        "vram_used_mb": 9123.0,
        "vram_total_mb": 16384.0,
        "temperature_c": 83.0,
        "power_w": 141.52,
        "thermal_throttling": True,
        "ram_used_mb": 20480.0,
        "ram_total_mb": 65536.0,
    }


def test_fields_nvidia_smi_cannot_read_are_left_empty() -> None:
    host = FakeHost(outputs={"nvidia-smi": "[N/A], 9123, 16384, 83, [N/A], [N/A], [N/A]\n"})

    state = sample_machine_state(host, ram=lambda: RAM)

    assert state["gpu_percent"] is None
    assert state["power_w"] is None
    assert state["thermal_throttling"] is None
    assert state["vram_used_mb"] == 9123.0


def test_a_mac_without_nvidia_smi_reports_ram_only_without_crashing() -> None:
    state = sample_machine_state(apple_silicon_mac(), ram=lambda: RAM)

    assert state == {"ram_used_mb": 20480.0, "ram_total_mb": 65536.0}


def test_garbage_from_nvidia_smi_is_ignored() -> None:
    state = sample_machine_state(FakeHost(outputs={"nvidia-smi": "No devices were found\n"}), ram=lambda: RAM)

    assert set(state) == {"ram_used_mb", "ram_total_mb"}


def test_the_sampler_stops_asking_nvidia_smi_once_it_is_missing() -> None:
    host = apple_silicon_mac()
    sampler = machine_sampler(host, ram=lambda: RAM)

    sampler()
    sampler()

    assert len([c for c in host.commands if c[0] == "nvidia-smi"]) == 1
