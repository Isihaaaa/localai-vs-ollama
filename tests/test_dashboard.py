import json
import re
from pathlib import Path
from typing import Any

from harness.chart_data import load_results
from harness.dashboard import build_dashboard, dashboard_data

from test_charts import MACHINE_ID, _benchmark_run, _write


def _speed_run(started_at: str, tokens_per_second: float, machine_id: str = MACHINE_ID) -> dict[str, Any]:
    return {
        "kind": "speed-run",
        "started_at": started_at,
        "model": "qwen3.5-9b",
        "machine": {"machine_id": machine_id},
        "results": [{"runtime": "ollama", "concurrency": 4, "tokens_per_second": tokens_per_second}],
    }


def _embedded_data(html: str) -> dict[str, Any]:
    match = re.search(r'<script id="dashboard-data" type="application/json">(.*?)</script>', html, re.S)
    assert match, "the page embeds its data"
    data: dict[str, Any] = json.loads(match.group(1))
    return data


def test_every_configuration_is_a_row_with_its_machine_and_reference_flag(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "on", _benchmark_run(runtimes={"localai": 0.9, "ollama": 0.91}))
    _write(tmp_path, "other-machine", "on", _benchmark_run(runtimes={"ollama": 0.8}, machine_id="other-machine"))
    _write(tmp_path, "reference", "sonnet", _benchmark_run(model="claude-sonnet-5-5", runtimes={"claude-api": 0.97}, machine_id=None))

    rows = dashboard_data(load_results(tmp_path), "hu")["rows"]

    assert sorted((r["runtime"] or "", r["machine"] or "", r["reference"]) for r in rows) == [
        ("", "", True),
        ("localai", MACHINE_ID, False),
        ("ollama", MACHINE_ID, False),
        ("ollama", "other-machine", False),
    ]
    sonnet = next(r for r in rows if r["reference"])
    assert sonnet["model_label"] == "Claude Sonnet 5.5"
    assert sonnet["accuracy"] == 0.97
    assert sonnet["selection"] == "subset-200"
    assert sonnet["date"] == "2026-12-07"


def test_rows_carry_what_the_filters_and_tooltips_show(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "off", _benchmark_run(thinking="off", benchmark="mmlu", questions=500, selection="subset-500"))

    (row,) = dashboard_data(load_results(tmp_path), "en")["rows"]

    assert row == {
        "benchmark": "mmlu",
        "model": "qwen3.5-9b",
        "model_label": "qwen3.5-9b",
        "runtime": "localai",
        "reference": False,
        "thinking": "off",
        "machine": MACHINE_ID,
        "selection": "subset-500",
        "questions": 500,
        "correct": 450,
        "accuracy": 0.9,
        "truncated": 2,
        "seconds_per_question": 10.0,
        "run_seconds": 5000.0,
        "date": "2026-12-07",
    }


def test_speed_keeps_the_newest_measurement_per_runtime_model_level_and_machine(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "old", _speed_run("2026-12-08T10:00:00+00:00", 50.0))
    _write(tmp_path, MACHINE_ID, "new", _speed_run("2026-12-09T10:00:00+00:00", 60.0))

    (speed,) = dashboard_data(load_results(tmp_path), "hu")["speed"]

    assert speed == {
        "runtime": "ollama",
        "model": "qwen3.5-9b",
        "concurrency": 4,
        "tokens_per_second": 60.0,
        "machine": MACHINE_ID,
        "date": "2026-12-09",
    }


def test_machines_are_described_from_their_newest_result_file(tmp_path: Path) -> None:
    old = _benchmark_run(started_at="2026-12-01T00:00:00+00:00")
    new = _benchmark_run(started_at="2026-12-07T00:00:00+00:00")
    old["machine"] |= {"cpu": "Old CPU", "memory_gb": 32, "os": "Windows 11", "gpus": []}
    new["machine"] |= {
        "cpu": "AMD Ryzen 9 5900HX",
        "memory_gb": 64,
        "os": "Windows 11",
        "hardware_tier": "M",
        "gpus": [{"name": "NVIDIA GeForce RTX 3080 Laptop GPU", "vram_mb": 16384}],
    }
    _write(tmp_path, MACHINE_ID, "old", old)
    _write(tmp_path, MACHINE_ID, "new", new)
    _write(tmp_path, "reference", "sonnet", _benchmark_run(model="claude-sonnet-5-5", machine_id=None))

    machines = dashboard_data(load_results(tmp_path), "hu")["machines"]

    assert machines == [
        {
            "id": MACHINE_ID,
            "cpu": "AMD Ryzen 9 5900HX",
            "gpu": "NVIDIA GeForce RTX 3080 Laptop GPU (16 GB)",
            "memory_gb": 64,
            "os": "Windows 11",
            "tier": "M",
        }
    ]


def test_the_page_speaks_the_chosen_language(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "on", _benchmark_run())

    hu = dashboard_data(load_results(tmp_path), "hu")
    en = dashboard_data(load_results(tmp_path), "en")

    assert hu["lang"] == "hu" and en["lang"] == "en"
    assert hu["labels"]["decimal"] == "," and en["labels"]["decimal"] == "."
    assert hu["labels"]["thinking"]["on"] == "gondolkodás be"
    assert en["names"]["benchmarks"]["humaneval-python"] == "HumanEval+ (Python)"


def test_the_dashboard_is_one_offline_page_under_a_stable_name(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write(results, MACHINE_ID, "on", _benchmark_run())
    out = tmp_path / "dashboard"

    path = build_dashboard(load_results(results), out, "hu")

    assert path == out / "index.html"
    html = path.read_text(encoding="utf-8")
    assert '<html lang="hu">' in html
    assert _embedded_data(html)["rows"][0]["accuracy"] == 0.9
    # Nothing is fetched: no script, style sheet or font from another site.
    assert not re.search(r'(src|href)="(https?:)?//', html)


def test_data_cannot_close_the_script_that_holds_it(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write(results, MACHINE_ID, "on", _benchmark_run(model="</script><b>x"))

    html = build_dashboard(load_results(results), tmp_path / "dashboard", "en").read_text(encoding="utf-8")

    assert _embedded_data(html)["rows"][0]["model"] == "</script><b>x"


def test_no_results_still_builds_a_page(tmp_path: Path) -> None:
    path = build_dashboard(load_results(tmp_path), tmp_path / "dashboard", "hu")

    data = _embedded_data(path.read_text(encoding="utf-8"))
    assert data["rows"] == [] and data["speed"] == [] and data["machines"] == []


def test_the_newest_machine_description_is_found_across_time_zones(tmp_path: Path) -> None:
    # 23:00 at UTC+02:00 is 21:00 UTC, earlier than 22:00 UTC, though its text sorts later.
    early = _benchmark_run(started_at="2026-12-07T23:00:00+02:00")
    late = _benchmark_run(started_at="2026-12-07T22:00:00+00:00")
    early["machine"] |= {"cpu": "early", "gpus": [{"name": "GPU", "vram_mb": "16 GB"}]}
    late["machine"] |= {"cpu": "late"}
    _write(tmp_path, MACHINE_ID, "early", early)
    _write(tmp_path, MACHINE_ID, "late", late)

    (machine,) = dashboard_data(load_results(tmp_path), "en")["machines"]

    assert machine["cpu"] == "late"
