import json
from pathlib import Path
from typing import Any

from harness.chart_data import load_results
from harness.charts import CHART_NAMES, EN, HU, build_charts, footnote, percent

MACHINE_ID = "laptop-1"


def _benchmark_run(
    *,
    benchmark: str = "gsm8k",
    selection: str = "subset-200",
    questions: int = 200,
    thinking: str = "on",
    sampling: str = "vendor",
    started_at: str = "2026-12-07T23:00:00+00:00",
    model: str = "qwen3.5-9b",
    runtimes: dict[str, float] | None = None,
    machine_id: str | None = MACHINE_ID,
) -> dict[str, Any]:
    entries = [
        {
            "runtime": runtime,
            "answered": questions,
            "correct": round(accuracy * questions),
            "truncated": 2,
            "accuracy": accuracy,
            "performance": {"generation_seconds": 10.0 * questions},
        }
        for runtime, accuracy in (runtimes or {"localai": 0.9}).items()
    ]
    document: dict[str, Any] = {
        "kind": "benchmark-run",
        "started_at": started_at,
        "model": model,
        "thinking_mode": thinking,
        "sampling": {"profile": sampling},
        "benchmark": {"name": benchmark, "questions": questions, "selection": selection},
        "results": entries,
    }
    if machine_id:
        document["machine"] = {"machine_id": machine_id}
    return document


def _write(results: Path, folder: str, name: str, document: dict[str, Any]) -> None:
    path = results / folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def test_a_configuration_is_shown_from_its_largest_selection(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "a", _benchmark_run(selection="full-split", questions=1319, started_at="2026-12-03T00:00:00+00:00"))
    _write(tmp_path, MACHINE_ID, "b", _benchmark_run(selection="subset-200", questions=200))

    (measurement,) = load_results(tmp_path).measurements

    assert measurement.selection == "full-split"


def test_the_newest_run_wins_between_equal_selections(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "a", _benchmark_run(runtimes={"localai": 0.8}, started_at="2026-12-01T00:00:00+00:00"))
    _write(tmp_path, MACHINE_ID, "b", _benchmark_run(runtimes={"localai": 0.9}, started_at="2026-12-07T00:00:00+00:00"))

    (measurement,) = load_results(tmp_path).measurements

    assert measurement.accuracy == 0.9


def test_ranges_other_sampling_profiles_and_other_kinds_are_left_out(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "range", _benchmark_run(selection="range-0-19", questions=20))
    _write(tmp_path, MACHINE_ID, "greedy", _benchmark_run(sampling="greedy"))
    _write(tmp_path, MACHINE_ID, "skeleton", {"kind": "walking-skeleton", "started_at": "2026-11-18T00:00:00+00:00"})

    assert load_results(tmp_path).measurements == []


def test_each_runtime_and_thinking_mode_is_its_own_configuration(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "on", _benchmark_run(thinking="on", runtimes={"localai": 0.9, "ollama": 0.91}))
    _write(tmp_path, MACHINE_ID, "off", _benchmark_run(thinking="off", runtimes={"localai": 0.95}))

    measurements = load_results(tmp_path).measurements

    assert [(m.configuration.runtime, m.configuration.thinking_mode) for m in measurements] == [
        ("localai", "on"),
        ("localai", "off"),
        ("ollama", "on"),
    ]
    assert measurements[0].seconds_per_question == 10.0


def test_reference_results_are_read_from_the_reference_folder(tmp_path: Path) -> None:
    _write(tmp_path, "reference", "sonnet", _benchmark_run(model="claude-sonnet-5-5", runtimes={"anthropic": 0.97}, machine_id=None))

    (measurement,) = load_results(tmp_path).measurements

    assert measurement.configuration.is_reference
    assert measurement.configuration.model == "claude-sonnet-5-5"


def test_a_machine_filter_keeps_reference_results(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "mine", _benchmark_run())
    _write(tmp_path, "other", "theirs", _benchmark_run(machine_id="other"))
    _write(tmp_path, "reference", "sonnet", _benchmark_run(model="claude-sonnet-5-5", machine_id=None))

    measurements = load_results(tmp_path, machine_id=MACHINE_ID).measurements

    assert sorted(m.configuration.machine_id or "reference" for m in measurements) == [MACHINE_ID, "reference"]


def test_labels_use_the_language_s_decimal_separator() -> None:
    assert percent(0.955, HU) == "95,5%"
    assert percent(0.955, EN) == "95.5%"


def test_the_footnote_names_the_selections_and_the_dates(tmp_path: Path) -> None:
    _write(tmp_path, MACHINE_ID, "a", _benchmark_run(selection="full-split", questions=1319, thinking="off", started_at="2026-12-03T10:00:00+00:00"))
    _write(tmp_path, MACHINE_ID, "b", _benchmark_run(started_at="2026-12-07T23:00:00+00:00"))

    text = footnote(load_results(tmp_path).measurements, HU)

    assert text == "Kiválasztás: full-split, subset-200 · Adat: 2026-12-03 – 2026-12-07"


def test_every_chart_with_data_is_written_under_a_stable_name(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write(results, MACHINE_ID, "on", _benchmark_run(runtimes={"localai": 0.9, "ollama": 0.91}))
    _write(results, MACHINE_ID, "off", _benchmark_run(thinking="off", benchmark="mmlu", questions=500, selection="subset-500"))
    _write(results, "reference", "sonnet", _benchmark_run(model="claude-sonnet-5-5", runtimes={"anthropic": 0.97}, machine_id=None))
    _write(
        results,
        MACHINE_ID,
        "speed",
        {
            "kind": "speed-run",
            "started_at": "2026-12-09T10:00:00+00:00",
            "model": "qwen3.5-9b",
            "machine": {"machine_id": MACHINE_ID},
            "results": [
                {"runtime": runtime, "concurrency": level, "tokens_per_second": 40.0 * level}
                for runtime in ("localai", "ollama", "vllm")
                for level in (1, 4, 8)
            ],
        },
    )
    out = tmp_path / "charts"

    written = build_charts(load_results(results), out, HU)

    assert written == {name: out / f"{name}.png" for name in CHART_NAMES}
    assert all((out / f"{name}.png").stat().st_size > 0 for name in CHART_NAMES)


def test_a_chart_without_data_is_skipped_and_its_old_image_removed(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write(results, MACHINE_ID, "on", _benchmark_run())
    out = tmp_path / "charts"
    out.mkdir()
    (out / "speed.png").write_bytes(b"stale")

    written = build_charts(load_results(results), out, EN)

    assert written["speed"] is None
    assert not (out / "speed.png").exists()
    assert written["accuracy"] == out / "accuracy.png"


def test_reference_times_are_drawn_on_the_thinking_chart(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write(results, "reference", "sonnet", _benchmark_run(model="claude-sonnet-5-5", runtimes={"claude-api": 0.97}, machine_id=None))

    written = build_charts(load_results(results), tmp_path / "charts", HU)

    assert written["thinking"] == tmp_path / "charts" / "thinking.png"


def test_no_results_at_all_builds_nothing_without_errors(tmp_path: Path) -> None:
    written = build_charts(load_results(tmp_path), tmp_path / "charts", HU)

    assert all(path is None for path in written.values())


def test_run_time_adds_loading_generation_and_scoring(tmp_path: Path) -> None:
    document = _benchmark_run(questions=50, selection="subset-50")
    document["results"][0]["performance"] = {"load_seconds": 8.5, "generation_seconds": 300.0, "scoring_seconds": 75.0}
    _write(tmp_path, MACHINE_ID, "run", document)

    (measurement,) = load_results(tmp_path).measurements

    assert measurement.run_seconds == 383.5
