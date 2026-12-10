"""Static chart images for the deck, built from ``results/`` only (``uv run harness charts``).

File names are fixed, so a deck that links the images picks up new numbers when the command is
re-run. A chart with no data is skipped (its old image, if any, is removed so it cannot go stale),
and a configuration with no data is left out, never drawn as zero. Every chart names the problem
selection and the date of its data.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from harness.chart_data import Configuration, Measurement, Results, SpeedMeasurement  # noqa: E402

# Categorical slots in fixed order (identity follows the entity, never its rank).
RUNTIME_COLORS = {"localai": "#257de0", "ollama": "#f47230", "vllm": "#00b894"}
REFERENCE_COLOR = "#6a4ce2"
OTHER_COLOR = "#8a8a8a"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"

RUNTIME_NAMES = {"localai": "LocalAI", "ollama": "Ollama", "vllm": "vLLM"}
BENCHMARK_NAMES = {
    "gsm8k": "GSM8K",
    "mmlu": "MMLU",
    "humaneval-python": "HumanEval+ (Python)",
    "humaneval-kotlin": "HumanEval (Kotlin)",
    "humaneval-csharp": "HumanEval (C#)",
    "humaneval-typescript": "HumanEval (TypeScript)",
}
REFERENCE_NAMES = {
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "claude-opus-5-5": "Claude Opus 5.5",
}

CHART_NAMES = ("accuracy", "thinking", "truncated", "speed", "summary")


@dataclass(frozen=True)
class Labels:
    """Every word a chart shows, in one language."""

    decimal: str
    thinking: dict[str, str]
    accuracy_title: str
    accuracy_axis: str
    thinking_title: str
    seconds_axis: str
    truncated_title: str
    truncated_axis: str
    speed_title: str
    speed_axis: str
    concurrency_axis: str
    summary_title: str
    summary_columns: tuple[str, str, str]
    best_local: str
    selection: str
    data: str
    questions: str
    vllm_caveat: str
    reference_time_caveat: str


HU = Labels(
    decimal=",",
    thinking={"on": "gondolkodás be", "off": "gondolkodás ki"},
    accuracy_title="Pontosság",
    accuracy_axis="helyes válaszok aránya",
    thinking_title="Gondolkodási mód: pontosság és idő",
    seconds_axis="idő kérdésenként (s)",
    truncated_title="Levágott válaszok",
    truncated_axis="levágott válaszok aránya",
    speed_title="Sebesség párhuzamos kérésekkel",
    speed_axis="token/s (összesen)",
    concurrency_axis="párhuzamos kérések",
    summary_title="Legjobb lokális eredmény és Claude",
    summary_columns=("Benchmark", "Legjobb lokális", "Pontosság"),
    best_local="legjobb lokális",
    selection="Kiválasztás",
    data="Adat",
    questions="kérdés",
    vllm_caveat="A vLLM más modellfájlt és kvantálást használ (W4A16, nem GGUF Q4_K_M): a sebessége összevethető, "
    "a pontossága csak tájékoztató.",
    reference_time_caveat="A Claude ideje felhőben, az Anthropic API-n át mért, hálózattal együtt: más hardver, "
    "nem a lokális gép.",
)

EN = Labels(
    decimal=".",
    thinking={"on": "thinking on", "off": "thinking off"},
    accuracy_title="Accuracy",
    accuracy_axis="share of correct answers",
    thinking_title="Thinking mode: accuracy vs time",
    seconds_axis="time per question (s)",
    truncated_title="Truncated answers",
    truncated_axis="share of truncated answers",
    speed_title="Speed under concurrent requests",
    speed_axis="tokens/s (total)",
    concurrency_axis="concurrent requests",
    summary_title="Best local result vs Claude",
    summary_columns=("Benchmark", "Best local", "Accuracy"),
    best_local="best local",
    selection="Selection",
    data="Data",
    questions="questions",
    vllm_caveat="vLLM uses a different Model file and Quantization (W4A16, not GGUF Q4_K_M): its speed is "
    "comparable, its accuracy indicative only.",
    reference_time_caveat="Claude's time is measured in the cloud over the Anthropic API, network included: "
    "different hardware, not the local machine.",
)

LANGUAGES = {"hu": HU, "en": EN}


def build_charts(results: Results, out_dir: Path, labels: Labels) -> dict[str, Path | None]:
    """Write every chart that has data to ``out_dir``; the value is None for a skipped chart."""
    out_dir.mkdir(parents=True, exist_ok=True)
    builders: dict[str, Callable[[], Figure | None]] = {
        "accuracy": lambda: _accuracy(results.measurements, labels),
        "thinking": lambda: _thinking(results.measurements, labels),
        "truncated": lambda: _truncated(results.measurements, labels),
        "speed": lambda: _speed(results.speed, labels),
        "summary": lambda: _summary(results.measurements, labels),
    }
    written: dict[str, Path | None] = {}
    for name in CHART_NAMES:
        path = out_dir / f"{name}.png"
        figure = builders[name]()
        if figure is None:
            path.unlink(missing_ok=True)
            written[name] = None
            continue
        figure.savefig(path, dpi=200, facecolor="white", metadata={"Software": None})
        plt.close(figure)
        written[name] = path
    return written


# --- labels -----------------------------------------------------------------------------------


def configuration_label(c: Configuration, labels: Labels, with_machine: bool = False) -> str:
    if c.runtime is None:
        return f"{REFERENCE_NAMES.get(c.model, c.model)} · {labels.thinking.get(c.thinking_mode, c.thinking_mode)}"
    parts = [c.model, RUNTIME_NAMES.get(c.runtime, c.runtime), labels.thinking.get(c.thinking_mode, c.thinking_mode)]
    if with_machine and c.machine_id:
        parts.append(c.machine_id)
    return " · ".join(parts)


def percent(value: float, labels: Labels) -> str:
    return f"{value * 100:.1f}".replace(".", labels.decimal) + "%"


def footnote(measurements: Sequence[Measurement], labels: Labels) -> str:
    """The problem selections and the date range of the data behind a chart."""
    selections = sorted({m.selection for m in measurements}, key=_selection_order)
    days = sorted({m.day for m in measurements})
    return f"{labels.selection}: {', '.join(selections)} · {labels.data}: {_day_range(days)}"


def _selection_order(selection: str) -> tuple[int, str]:
    return (0 if selection == "full-split" else 1, selection)


def _day_range(days: Sequence[date]) -> str:
    if not days:
        return "-"
    first, last = days[0].isoformat(), days[-1].isoformat()
    return first if first == last else f"{first} – {last}"


def _color(c: Configuration) -> str:
    return REFERENCE_COLOR if c.runtime is None else RUNTIME_COLORS.get(c.runtime, OTHER_COLOR)


def _several_machines(measurements: Sequence[Measurement]) -> bool:
    return len({m.configuration.machine_id for m in measurements if m.configuration.machine_id}) > 1


def _has_vllm(measurements: Sequence[Measurement]) -> bool:
    return any(m.configuration.runtime == "vllm" for m in measurements)


def _benchmarks(measurements: Sequence[Measurement]) -> list[str]:
    """The Benchmarks measured, in ``BENCHMARK_NAMES`` order (HumanEval's languages together), others after them."""
    known = list(BENCHMARK_NAMES)
    measured = dict.fromkeys(m.configuration.benchmark for m in measurements)
    return sorted(measured, key=lambda b: known.index(b) if b in known else len(known))


# --- figures ----------------------------------------------------------------------------------


def _figure(rows: int, cols: int, height: float, width: float = 11.0) -> tuple[Figure, list[Axes]]:
    figure, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    return figure, [ax for row in axes for ax in row]


def _style(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.set_axisbelow(True)


def _finish(figure: Figure, title: str, note: str) -> Figure:
    figure.suptitle(title, x=0.01, ha="left", fontsize=15, fontweight="bold", color=TEXT)
    figure.text(0.01, 0.01, note, ha="left", va="bottom", fontsize=8.5, color=TEXT_SECONDARY, wrap=True)
    figure.tight_layout(rect=(0, 0.06, 1, 0.95))
    return figure


@dataclass(frozen=True)
class _Metric:
    """One column of bars: what a bar's length is, what is written beside it, and its axis."""

    axis: str
    value: Callable[[Measurement], float]
    annotate: Callable[[Measurement], str]
    limit: Callable[[float], float]
    ticks: Callable[[float], str]
    max_tick: float | None = None


def _bar_panels(
    measurements: Sequence[Measurement],
    labels: Labels,
    title: str,
    metrics: Sequence[_Metric],
    notes: Sequence[str] = (),
) -> Figure | None:
    """Horizontal bars, one row per configuration, one panel per Benchmark and metric."""
    if not measurements:
        return None
    benchmarks = _benchmarks(measurements)
    machines = _several_machines(measurements)
    groups = [[m for m in measurements if m.configuration.benchmark == b] for b in benchmarks]
    height = 1.3 + sum(0.42 * len(g) + 0.85 for g in groups)
    width = 11.0 if len(metrics) == 1 else 13.5
    figure, axes = plt.subplots(
        len(groups),
        len(metrics),
        figsize=(width, height),
        squeeze=False,
        height_ratios=[len(g) + 1 for g in groups],
    )
    for column, metric in enumerate(metrics):
        peak = max(metric.value(m) for m in measurements)
        top = metric.limit(peak)
        for row, (benchmark, group) in enumerate(zip(benchmarks, groups)):
            ax = axes[row][column]
            _style(ax)
            ys = list(range(len(group)))[::-1]
            values = [metric.value(m) for m in group]
            ax.barh(ys, values, height=0.62, color=[_color(m.configuration) for m in group])
            if column == 0:
                names = [configuration_label(m.configuration, labels, machines) for m in group]
                ax.set_yticks(ys, names, fontsize=10)
            else:
                ax.set_yticks(ys, [""] * len(ys))
            ax.tick_params(axis="y", length=0, labelcolor=TEXT)
            ax.set_xlim(0, top)
            ticks = [t for t in ax.get_xticks() if 0 <= t <= (metric.max_tick if metric.max_tick is not None else top)]
            ax.set_xticks(ticks, [metric.ticks(t) for t in ticks])
            ax.xaxis.grid(True, color=GRID, linewidth=0.8)
            for y, m, v in zip(ys, group, values):
                ax.text(v, y, f"  {metric.annotate(m)}", va="center", fontsize=9.5, color=TEXT)
            if column == 0:
                ax.set_title(BENCHMARK_NAMES.get(benchmark, benchmark), loc="left", fontsize=12, color=TEXT)
        axes[-1][column].set_xlabel(metric.axis, color=TEXT_SECONDARY, fontsize=9.5)
    note = footnote(measurements, labels)
    if _has_vllm(measurements):
        note += "\n" + labels.vllm_caveat
    for extra in notes:
        note += "\n" + extra
    return _finish(figure, title, note)


def _whole_percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def _accuracy_metric(labels: Labels, detail: bool) -> _Metric:
    def annotate(m: Measurement) -> str:
        text = percent(m.accuracy, labels)
        return f"{text}   ({m.questions} {labels.questions}, {m.selection})" if detail else text

    return _Metric(
        axis=labels.accuracy_axis,
        value=lambda m: m.accuracy,
        annotate=annotate,
        limit=lambda _: 1.42 if detail else 1.2,
        ticks=_whole_percent,
        max_tick=1.0,
    )


def _accuracy(measurements: Sequence[Measurement], labels: Labels) -> Figure | None:
    return _bar_panels(measurements, labels, labels.accuracy_title, [_accuracy_metric(labels, detail=True)])


def _truncated(measurements: Sequence[Measurement], labels: Labels) -> Figure | None:
    metric = _Metric(
        axis=labels.truncated_axis,
        value=lambda m: m.truncated / m.questions,
        annotate=lambda m: f"{m.truncated} / {m.questions}",
        limit=lambda peak: max(peak * 1.35, 0.05),
        ticks=lambda v: percent(v, labels),
    )
    return _bar_panels(measurements, labels, labels.truncated_title, [metric])


def _thinking(measurements: Sequence[Measurement], labels: Labels) -> Figure | None:
    timed = [m for m in measurements if m.seconds_per_question]
    seconds = _Metric(
        axis=labels.seconds_axis,
        value=lambda m: m.seconds_per_question or 0.0,
        annotate=lambda m: f"{m.seconds_per_question or 0.0:.1f} s".replace(".", labels.decimal),
        limit=lambda peak: peak * 1.25,
        ticks=lambda v: f"{v:.0f}",
    )
    notes = [labels.reference_time_caveat] if any(m.configuration.is_reference for m in timed) else []
    return _bar_panels(timed, labels, labels.thinking_title, [_accuracy_metric(labels, detail=False), seconds], notes)


def _speed(speed: Sequence[SpeedMeasurement], labels: Labels) -> Figure | None:
    newest: dict[tuple[str, str, int, str | None], SpeedMeasurement] = {}
    for s in speed:
        key = (s.runtime, s.model, s.concurrency, s.machine_id)
        if key not in newest or s.started_at > newest[key].started_at:
            newest[key] = s
    if not newest:
        return None
    series: dict[tuple[str, str], list[SpeedMeasurement]] = {}
    for s in newest.values():
        series.setdefault((s.runtime, s.model), []).append(s)
    figure, (ax,) = _figure(1, 1, height=5.2, width=9.5)
    _style(ax)
    levels = sorted({s.concurrency for s in newest.values()})
    for (runtime, model), points in sorted(series.items()):
        points.sort(key=lambda s: s.concurrency)
        xs = [s.concurrency for s in points]
        ys = [s.tokens_per_second for s in points]
        color = RUNTIME_COLORS.get(runtime, OTHER_COLOR)
        name = f"{RUNTIME_NAMES.get(runtime, runtime)} · {model}"
        ax.plot(xs, ys, color=color, linewidth=2, label=name)
        ax.scatter(xs, ys, s=60, color=color, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xticks(levels)
    ax.set_xlim(min(levels) - 0.5, max(levels) * 1.45)
    ax.set_ylim(bottom=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_xlabel(labels.concurrency_axis, color=TEXT_SECONDARY, fontsize=9.5)
    ax.set_ylabel(labels.speed_axis, color=TEXT_SECONDARY, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    days = sorted({s.started_at.date() for s in newest.values()})
    note = f"{labels.data}: {_day_range(days)}"
    if any(s.runtime == "vllm" for s in newest.values()):
        note += "\n" + labels.vllm_caveat
    return _finish(figure, labels.speed_title, note)


def _summary(measurements: Sequence[Measurement], labels: Labels) -> Figure | None:
    if not measurements:
        return None
    machines = _several_machines(measurements)
    references = list(
        dict.fromkeys(
            REFERENCE_NAMES.get(m.configuration.model, m.configuration.model)
            for m in measurements
            if m.configuration.is_reference
        )
    )
    header = [*labels.summary_columns, *references]
    rows: list[list[str]] = []
    used: list[Measurement] = []
    for benchmark in _benchmarks(measurements):
        group = [m for m in measurements if m.configuration.benchmark == benchmark]
        local = [m for m in group if not m.configuration.is_reference]
        row = [BENCHMARK_NAMES.get(benchmark, benchmark)]
        if local:
            best = max(local, key=lambda m: (m.accuracy, m.questions))
            used.append(best)
            row += [
                configuration_label(best.configuration, labels, machines),
                f"{percent(best.accuracy, labels)} ({best.selection})",
            ]
        else:
            row += ["–", "–"]
        for reference in references:
            matches = [
                m
                for m in group
                if m.configuration.is_reference
                and REFERENCE_NAMES.get(m.configuration.model, m.configuration.model) == reference
            ]
            best_reference = max(matches, key=lambda m: m.accuracy) if matches else None
            if best_reference:
                used.append(best_reference)
            row.append(
                f"{percent(best_reference.accuracy, labels)} ({best_reference.selection})" if best_reference else "–"
            )
        rows.append(row)
    width = 3.2 + 2.6 * (len(header) - 1)
    figure, (ax,) = _figure(1, 1, height=1.25 + 0.5 * len(rows), width=width)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=header, loc="center", cellLoc="left", colLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.0)
    for (table_row, _col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.8)
        if table_row == 0:
            cell.set_text_props(fontweight="bold", color=TEXT)
            cell.set_facecolor("#f5f5f5")
        else:
            cell.set_text_props(color=TEXT)
    table.auto_set_column_width(list(range(len(header))))
    return _finish(figure, labels.summary_title, footnote(used, labels))
