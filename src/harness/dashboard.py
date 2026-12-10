"""The interactive dashboard, built from ``results/`` only (``uv run harness dashboard``).

One self-contained HTML page: the data, the script and the styles are all inside it, so it opens
from disk with no server and no internet, and can be sent around as one file. It shows the same
Measurements as the static charts (``harness charts``: one per configuration, from its largest
problem selection), every machine and every Reference model, and lets the reader filter them by
Benchmark, Model, Runtime, Thinking mode and machine.

The page's script (``dashboard_page.html``) knows no language: every word it shows comes with the
data, so the Hungarian and the English page differ only in what this module puts in.
"""

import json
from pathlib import Path
from typing import Any

from harness.chart_data import Machine, Measurement, Results, SpeedMeasurement, newest_speed
from harness.charts import (
    BENCHMARK_NAMES,
    EN,
    HU,
    OTHER_COLOR,
    REFERENCE_COLOR,
    REFERENCE_NAMES,
    RUNTIME_COLORS,
    RUNTIME_NAMES,
)

PAGE = Path(__file__).parent / "dashboard_page.html"
DATA_PLACEHOLDER = "/*DASHBOARD_DATA*/"

_CHART_LABELS = {"hu": HU, "en": EN}

_PAGE_LABELS: dict[str, dict[str, str]] = {
    "hu": {
        "title": "LocalAI és Ollama: eredmények",
        "subtitle": "Minden gép és a referenciamodellek eredményei a results/ mappából",
        "benchmark": "Benchmark",
        "model": "Modell",
        "runtime": "Futtatókörnyezet",
        "thinking_mode": "Gondolkodási mód",
        "machine": "Gép",
        "metric": "Mutató",
        "accuracy": "Pontosság",
        "truncated": "Levágott válaszok",
        "seconds": "Idő kérdésenként",
        "seconds_unit": "s",
        "run_time": "Futás ideje",
        "duration_units": {"h": "ó", "m": "p", "s": "mp"},
        "tokens_unit": "token/s",
        "all": "mind",
        "none": "egyik sem",
        "by_benchmark": "Benchmarkonként",
        "matrix": "Összevetés",
        "matrix_note": "Mérési konfigurációnként minden benchmark pontossága; a legjobb kiemelve az azonos "
        "kérdéseken (azonos kiválasztáson) mért eredmények közül.",
        "configuration": "Mérési konfiguráció",
        "speed": "Sebesség párhuzamos kérésekkel",
        "concurrency": "párhuzamos kérés",
        "tokens_per_second": "token/s (összesen)",
        "machines": "Gépek",
        "cpu": "CPU",
        "gpu": "GPU",
        "memory": "Memória",
        "os": "Operációs rendszer",
        "tier": "Hardverszint",
        "reference": "Referenciamodell (Claude API)",
        "questions": "kérdés",
        "correct": "helyes",
        "selection": "Kiválasztás",
        "data": "Adat",
        "no_data": "Nincs adat a kiválasztott szűrőkkel.",
        "no_results": "Még nincs eredmény a results/ mappában.",
        "rule": "Minden konfiguráció egyszer szerepel, a legnagyobb kiválasztásából (a teljes split megelőzi a "
        "részhalmazt), egyenlőségnél a legújabb futásból. A tartományok és a greedy mintavételezési profil "
        "kimaradnak; adat nélküli konfiguráció nem nullaként, hanem sehogy sem jelenik meg.",
        "generated": "Előállítva: uv run harness dashboard",
    },
    "en": {
        "title": "LocalAI vs Ollama: results",
        "subtitle": "Results of every machine and the Reference models, from results/",
        "benchmark": "Benchmark",
        "model": "Model",
        "runtime": "Runtime",
        "thinking_mode": "Thinking mode",
        "machine": "Machine",
        "metric": "Metric",
        "accuracy": "Accuracy",
        "truncated": "Truncated answers",
        "seconds": "Time per question",
        "seconds_unit": "s",
        "run_time": "Run time",
        "duration_units": {"h": "h", "m": "min", "s": "s"},
        "tokens_unit": "tok/s",
        "all": "all",
        "none": "none",
        "by_benchmark": "By Benchmark",
        "matrix": "Side by side",
        "matrix_note": "Every Benchmark's accuracy per Run configuration; the best is highlighted among results "
        "asked the same problems (the same selection).",
        "configuration": "Run configuration",
        "speed": "Speed under concurrent requests",
        "concurrency": "concurrent requests",
        "tokens_per_second": "tokens/s (total)",
        "machines": "Machines",
        "cpu": "CPU",
        "gpu": "GPU",
        "memory": "Memory",
        "os": "Operating system",
        "tier": "Hardware tier",
        "reference": "Reference model (Claude API)",
        "questions": "questions",
        "correct": "correct",
        "selection": "Selection",
        "data": "Data",
        "no_data": "No data with the chosen filters.",
        "no_results": "No results under results/ yet.",
        "rule": "Each configuration is shown once, from its largest problem selection (the full split beats a "
        "Subset), the newest run on a tie. Ranges and the greedy Sampling profile are left out; a "
        "configuration with no data is not shown, never drawn as zero.",
        "generated": "Built by: uv run harness dashboard",
    },
}


def build_dashboard(results: Results, out_dir: Path, lang: str) -> Path:
    """Write the dashboard to ``out_dir/index.html`` and return its path; the name never changes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "index.html"
    page = PAGE.read_text(encoding="utf-8")
    html = page.replace("<html>", f'<html lang="{lang}">', 1).replace(
        DATA_PLACEHOLDER, _script_safe(json.dumps(dashboard_data(results, lang), ensure_ascii=False)), 1
    )
    path.write_text(html, encoding="utf-8", newline="\n")
    return path


def dashboard_data(results: Results, lang: str) -> dict[str, Any]:
    """Everything the page shows, as JSON: the rows, the speed points, the machines and the words."""
    chart_labels = _CHART_LABELS[lang]
    return {
        "lang": lang,
        "labels": {
            **_PAGE_LABELS[lang],
            "decimal": chart_labels.decimal,
            "thinking": chart_labels.thinking,
            "vllm_caveat": chart_labels.vllm_caveat,
            "reference_time_caveat": chart_labels.reference_time_caveat,
        },
        "names": {
            "benchmarks": BENCHMARK_NAMES,
            "runtimes": RUNTIME_NAMES,
            "references": REFERENCE_NAMES,
        },
        "colors": {"runtimes": RUNTIME_COLORS, "reference": REFERENCE_COLOR, "other": OTHER_COLOR},
        "rows": [_row(m) for m in results.measurements],
        "speed": [_speed(s) for s in newest_speed(results.speed)],
        "machines": [_machine(m) for m in results.machines],
    }


def _row(m: Measurement) -> dict[str, Any]:
    c = m.configuration
    return {
        "benchmark": c.benchmark,
        "model": c.model,
        "model_label": REFERENCE_NAMES.get(c.model, c.model) if c.is_reference else c.model,
        "runtime": c.runtime,
        "reference": c.is_reference,
        "thinking": c.thinking_mode,
        "machine": c.machine_id,
        "selection": m.selection,
        "questions": m.questions,
        "correct": m.correct,
        "accuracy": m.accuracy,
        "truncated": m.truncated,
        "seconds_per_question": m.seconds_per_question,
        "run_seconds": m.run_seconds,
        "date": m.day.isoformat(),
    }


def _speed(s: SpeedMeasurement) -> dict[str, Any]:
    return {
        "runtime": s.runtime,
        "model": s.model,
        "concurrency": s.concurrency,
        "tokens_per_second": s.tokens_per_second,
        "machine": s.machine_id,
        "date": s.started_at.date().isoformat(),
    }


def _machine(m: Machine) -> dict[str, Any]:
    return {
        "id": m.machine_id,
        "cpu": m.cpu,
        "gpu": ", ".join(f"{name} ({round(vram / 1024)} GB)" if vram else name for name, vram in m.gpus) or None,
        "memory_gb": m.memory_gb,
        "os": m.os,
        "tier": m.hardware_tier,
    }


def _script_safe(text: str) -> str:
    """JSON that cannot end the ``<script>`` element it sits in, nor open a comment there."""
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
