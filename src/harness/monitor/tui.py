"""``harness watch --tui``: the Run monitor's compact terminal view.

The same snapshots as the web view (``SessionStore``), shown compactly: progress bars with the
remaining-time band, the running item and its elapsed time, the key settings on one line, live
results as numbers, machine state as numbers with sparklines, and the last few events. Full charts
and the complete settings list are in the web view only.
"""

from typing import Any, ClassVar

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, ProgressBar, Sparkline, Static

from harness.monitor.eta import format_duration
from harness.monitor.sessions import SessionStore

REFRESH_SECONDS = 1.0
EVENTS_SHOWN = 8
STATE_STYLES = {"running": "bold cyan", "completed": "bold green", "interrupted": "bold yellow"}
STOP_REASONS = {
    "interrupted": "stopped with Ctrl+C",
    "runtime_lost": "stopped after losing the Runtime",
    "crashed": "stopped by an error",
}
SPARKLINES = (
    ("gpu_percent", "GPU", "{:.0f} %"),
    ("vram_used_mb", "VRAM", "{:.0f} MB"),
    ("temperature_c", "Temp", "{:.0f} °C"),
    ("power_w", "Power", "{:.0f} W"),
    ("ram_used_mb", "RAM", "{:.0f} MB"),
)


def state_text(state: str) -> Text:
    return Text(state, style=STATE_STYLES.get(state, ""))


def stop_line(summary: dict[str, Any]) -> str:
    if summary["state"] != "interrupted":
        return ""
    reason = STOP_REASONS.get(summary.get("stop_reason") or "", "no heartbeat: the harness process is gone")
    detail = f": {summary['stop_detail']}" if summary.get("stop_detail") and summary.get("stop_reason") else ""
    return f"{reason}{detail}\nResume with: {summary.get('resume_command')}"


def settings_line(settings: dict[str, Any]) -> str:
    parts = [
        settings.get("model_file"),
        settings.get("quantization"),
        f"{settings.get('runtime')} {settings.get('runtime_version') or ''}".strip(),
        f"thinking {settings['thinking_mode']}" if settings.get("thinking_mode") else None,
        settings.get("sampling_profile"),
        settings.get("selection"),
        f"max_tokens {settings['max_tokens']}" if settings.get("max_tokens") else None,
        f"ctx {settings['context_window']}" if settings.get("context_window") else None,
        settings.get("hardware_profile"),
    ]
    return " · ".join(str(p) for p in parts if p)


def results_line(configuration: dict[str, Any]) -> str:
    results = configuration["results"]
    parts = [f"{configuration['id']}: {results['finished']} finished"]
    if results.get("accuracy") is not None:
        parts.append(f"accuracy {100 * results['accuracy']:.1f} %")
    parts += [f"{name} {count}" for name, count in results["counts"].items() if name != "correct"]
    parts += [f"failed {results['failed']}", f"retries {results['retries']}"]
    if "cost_usd" in results["sums"]:
        parts.append(f"cost ${results['sums']['cost_usd']:.2f}")
    return " · ".join(parts)


def running_line(running: dict[str, Any] | None) -> str:
    if running is None:
        return "Nothing is running right now."
    usual = running.get("usual_seconds") or running.get("expected_seconds")
    phase = running.get("phase")
    phase_text = ""
    if phase:
        progress = f" {phase['done']}/{phase.get('total', '?')}" if phase.get("done") is not None else ""
        phase_text = f" · {phase['phase']}{progress}"
    timeout = running.get("timeout_seconds")
    return (
        f"{running['configuration']} item {running['item']} ({running['position']}/{running['total']}){phase_text}"
        f" · elapsed {format_duration(running['elapsed_seconds'])}"
        f" · usual {format_duration(usual) if usual else '–'}"
        f" · timeout {format_duration(timeout) if timeout else '–'}"
    )


def event_line(event: dict[str, Any]) -> str:
    rest = " ".join(f"{k}={v}" for k, v in event.items() if k not in ("t", "type", "metrics"))
    return f"{event['t'][11:19]} {event['type']} {rest}"


class SessionList(Screen[None]):
    BINDINGS: ClassVar[list[BindingType]] = [Binding("q", "app.quit", "Quit")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("Measurement sessions on this machine. Enter opens one.", id="hint")
        yield DataTable(id="sessions", cursor_type="row")
        yield Static("", id="resume")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one(DataTable)
        table.add_columns("State", "Session", "Progress", "Remaining")
        self.refresh_sessions()
        self.set_interval(REFRESH_SECONDS, self.refresh_sessions)

    def refresh_sessions(self) -> None:
        store: SessionStore = self.app.store  # type: ignore[attr-defined]
        summaries = store.summaries()
        table = self.query_one(DataTable)
        cursor = table.cursor_row
        table.clear()
        for s in summaries:
            progress = s["progress"]
            table.add_row(
                state_text(s["state"]),
                s["title"],
                f"{progress['done']}/{progress['total']}",
                s["eta"]["text"] if s["eta"] else "done",
                key=s["id"],
            )
        if summaries:
            table.move_cursor(row=min(cursor, len(summaries) - 1))
        self._summaries = summaries
        self.show_resume()

    def show_resume(self) -> None:
        table = self.query_one(DataTable)
        summaries = getattr(self, "_summaries", [])
        line = stop_line(summaries[table.cursor_row]) if summaries and table.cursor_row < len(summaries) else ""
        self.query_one("#resume", Static).update(line)

    def on_data_table_row_highlighted(self, message: DataTable.RowHighlighted) -> None:
        self.show_resume()

    def on_data_table_row_selected(self, message: DataTable.RowSelected) -> None:
        if message.row_key.value is not None:
            self.app.push_screen(SessionDetail(message.row_key.value))


class SessionDetail(Screen[None]):
    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape,backspace", "app.pop_screen", "Back"), Binding("q", "app.quit", "Quit")]

    def __init__(self, session_id: str) -> None:
        super().__init__()
        self.session_id = session_id

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Static("", id="title")
            yield Static("", id="eta")
            yield Vertical(id="bars")
            yield Static("", id="running")
            yield Static("", id="settings")
            yield Static("", id="results")
            yield Vertical(
                *[
                    Horizontal(Static("", id=f"label-{key}", classes="spark-label"), Sparkline([], id=f"spark-{key}"), classes="spark-row")
                    for key, _, _ in SPARKLINES
                ],
                id="machine",
            )
            yield Static("", id="events")
        yield Footer()

    DEFAULT_CSS = """
    #bars { height: auto; }
    .bar-row { height: 1; }
    .bar-label { width: 22; }
    .spark-row { height: 1; }
    .spark-label { width: 22; }
    Sparkline { width: 1fr; height: 1; }
    #machine { height: auto; margin: 1 0; }
    #eta { text-style: bold; }
    """

    def on_mount(self) -> None:
        self._bars: dict[str, ProgressBar] = {}
        self.refresh_detail()
        self.set_interval(REFRESH_SECONDS, self.refresh_detail)

    def _bar(self, key: str, label: str, done: int, total: int) -> None:
        if key not in self._bars:
            bar = ProgressBar(total=max(total, 1), show_eta=False)
            self._bars[key] = bar
            self.query_one("#bars", Vertical).mount(
                Horizontal(Static(label, classes="bar-label"), bar, classes="bar-row")
            )
        self._bars[key].update(total=max(total, 1), progress=done)

    def refresh_detail(self) -> None:
        store: SessionStore = self.app.store  # type: ignore[attr-defined]
        d = store.detail(self.session_id)
        if d is None:
            self.query_one("#title", Static).update("No such session.")
            return
        title = Text.assemble(state_text(d["state"]), "  ", (d["title"], "bold"))
        stop = stop_line(d)
        self.query_one("#title", Static).update(Text.assemble(title, f"\n{stop}" if stop else ""))
        eta = d["eta"]
        self.query_one("#eta", Static).update(f"Remaining: {eta['text']}" if eta else "Done.")
        self._bar("overall", "Overall", d["progress"]["done"], d["progress"]["total"])
        for c in d["configurations"]:
            self._bar(f"c-{c['id']}", f"  {c['id']}", c["done"], c["total"])
        if len(d["progress"]["per_runtime"]) != len(d["configurations"]):
            for name, p in d["progress"]["per_runtime"].items():
                self._bar(f"r-{name}", f"  Runtime {name}", p["done"], p["total"])
        self.query_one("#running", Static).update(running_line(d["running"]))
        current = next((c for c in d["configurations"] if c["status"] == "running"), None) or next(
            (c for c in d["configurations"] if c["status"] != "done"), d["configurations"][-1] if d["configurations"] else None
        )
        self.query_one("#settings", Static).update(settings_line(current["settings"]) if current else "")
        speed = d["speed"]["per_configuration"]
        lines = [results_line(c) for c in d["configurations"]]
        lines += [
            f"{name}: {v['tokens_per_second'] or '–'} tok/s · load {', '.join(f'{s:.1f} s' for s in v['load_seconds']) or '–'}"
            for name, v in speed.items()
        ]
        if d["cost"]:
            cost = d["cost"]
            lines.append(
                f"API cost ${cost['so_far_usd']:.2f}, expected ${cost['expected_total_usd']['low']:.2f}"
                f"–{cost['expected_total_usd']['high']:.2f} · rate-limit waits {format_duration(cost['rate_limit_wait_seconds'])}"
            )
        self.query_one("#results", Static).update("\n".join(lines))
        series = d["machine"]["series"]
        latest = d["machine"]["latest"] or {}
        for key, label, number in SPARKLINES:
            values = [v for v in series.get(key, []) if v is not None]
            now = latest.get(key)
            self.query_one(f"#label-{key}", Static).update(f"{label} {number.format(now) if now is not None else '–'}")
            self.query_one(f"#spark-{key}", Sparkline).data = values[-120:]
        self.query_one("#events", Static).update("\n".join(event_line(e) for e in d["events"][-EVENTS_SHOWN:]))


class MonitorApp(App[None]):
    TITLE = "Run monitor"

    def __init__(self, store: SessionStore) -> None:
        super().__init__()
        self.store = store

    def on_mount(self) -> None:
        self.push_screen(SessionList())
