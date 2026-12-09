"""``harness watch --tui``: the Run monitor's compact terminal view.

The same snapshots as the web view (``SessionStore``), laid out as panels (layout B of the #27
prototype): a header with the session, the running item and its state, then the Run plan, the
running item and the machine side by side, and the event log below. Progress bars carry the
remaining-time band, the key settings fit on one line, live results and machine state are numbers
with sparklines. Full charts and the complete settings list are in the web view only.
"""

from datetime import datetime
from typing import Any, ClassVar

from rich.markup import escape
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Grid
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Static

from harness.monitor.eta import format_duration
from harness.monitor.sessions import STOP_REASONS, SessionStore

REFRESH_SECONDS = 1.0
EVENTS_SHOWN = 6
SPARK_WIDTH = 26
STATE_STYLES = {"running": "bold cyan", "completed": "bold grey62", "interrupted": "bold yellow"}
STATE_LABELS = {"running": "Running", "completed": "Completed", "interrupted": "Interrupted"}
_SPARKS = "▁▂▃▄▅▆▇█"
_PARTS = " ▏▎▍▌▋▊▉"


def state_text(state: str) -> Text:
    return Text(STATE_LABELS.get(state, state), style=STATE_STYLES.get(state, ""))


def stop_reason(summary: dict[str, Any]) -> str:
    reason = summary.get("stop_reason")
    if not reason:
        return "no heartbeat: the harness process is gone"
    detail = f": {summary['stop_detail']}" if summary.get("stop_detail") else ""
    return f"{STOP_REASONS.get(reason, reason)}{detail}"


def stop_line(summary: dict[str, Any]) -> str:
    if summary["state"] != "interrupted":
        return ""
    verb = "Resume with" if summary.get("resumable", True) else "Start again with"
    return f"{stop_reason(summary)}\n{verb}: {summary.get('resume_command')}"


def bar(fraction: float, width: int, colour: str = "magenta") -> str:
    """A progress bar of block characters, in eighths."""
    fraction = min(1.0, max(0.0, fraction))
    full = fraction * width
    whole = int(full)
    part = _PARTS[int((full - whole) * 8)].strip() if whole < width else ""
    rest = width - whole - (1 if part else 0)
    return f"[{colour}]{'█' * whole}{part}[/][grey30]{'░' * rest}[/]"


def spark(values: list[Any], width: int = SPARK_WIDTH) -> str:
    shown = [v for v in values if v is not None][-width:]
    if not shown:
        return ""
    low, high = min(shown), max(shown)
    span = (high - low) or 1
    return "".join(_SPARKS[int((v - low) / span * 7)] for v in shown)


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


def focus_configuration(d: dict[str, Any]) -> dict[str, Any] | None:
    """The Run configuration the views centre on: the running one, else the next or the last."""
    configurations = d["configurations"]
    running = d.get("running") or {}
    return (
        next((c for c in configurations if c["id"] == running.get("configuration")), None)
        or next((c for c in configurations if c["status"] in ("running", "started")), None)
        or next((c for c in configurations if c["status"] != "done"), None)
        or (configurations[-1] if configurations else None)
    )


def _clock(epoch: float, now: datetime) -> str:
    moment = datetime.fromtimestamp(epoch, now.tzinfo)
    days = (moment.date() - now.date()).days
    return ("tomorrow " if days == 1 else moment.strftime("%a ") if days > 1 else "") + moment.strftime("%H:%M")


def eta_lines(d: dict[str, Any], now: datetime) -> list[str]:
    eta = d.get("eta")
    if not eta:
        return ["[b]Done[/]" if d["state"] == "completed" else "Remaining: –"]
    middle = (eta["low_seconds"] + eta["high_seconds"]) / 2
    assumed = " [yellow](partly assumed)[/]" if eta["assumed"] else ""
    return [
        f"remaining ≈ [b]{format_duration(middle)}[/]",
        f"done {_clock(eta['finish_low'], now)} – {_clock(eta['finish_high'], now)}{assumed}",
    ]


def header_markup(d: dict[str, Any]) -> str:
    focus = focus_configuration(d)
    running = d.get("running")
    item = (
        f" › [b]{escape(focus['id'])}[/] › item {escape(str(running['item']))} ({running['position']}/{running['total']})"
        if focus and running
        else ""
    )
    style = STATE_STYLES.get(d["state"], "")
    state = STATE_LABELS.get(d["state"], d["state"])
    if d["state"] == "interrupted":
        state += f" · {stop_reason(d)}"
    line = f"[grey62]session[/] [b]{escape(d['title'])}[/]{item}   [{style}]● {escape(state)}[/]"
    if d["state"] == "interrupted":
        line = (
            f"[black on yellow] Interrupted [/]  {'resume' if d.get('resumable', True) else 'start again'}: "
            f"[b]{escape(str(d.get('resume_command')))}[/]"
            + ("  [grey62](the run id stays the same)[/]" if d.get("resumable", True) else "")
            + "\n"
            + line
        )
    return line


def plan_markup(d: dict[str, Any]) -> str:
    total = d["progress"]["total"] or 1
    lines = [f"[b]Overall[/] {bar(d['progress']['done'] / total, 12, 'cyan')} {d['progress']['done']}/{d['progress']['total']}"]
    for c in d["configurations"]:
        status = c["status"]
        mark = {"running": "[magenta]▶[/]", "done": "[cyan]✓[/]"}.get(status, "[grey50]·[/]")
        colour = "magenta" if status == "running" else "cyan"
        runtime = f"{c['settings'].get('runtime') or ''} {c['settings'].get('runtime_version') or ''}".strip()
        lines.append(f"{mark} {escape(c['id'])}")
        lines.append(f"  [grey62]{escape(runtime)}[/] {bar(c['done'] / (c['total'] or 1), 8, colour)} {c['done']}/{c['total']}")
        if status == "done":
            results = c["results"]
            if results.get("accuracy") is not None:
                lines.append(f"  [grey62]accuracy {100 * results['accuracy']:.1f} %[/]")
        elif c["done"] < c["total"]:
            remaining = c["remaining"]
            tag = " [yellow]assumed[/]" if remaining["assumed"] else f" [grey50]({c['item_band']['source']})[/]"
            lines.append(
                f"  [grey62]≈ {format_duration(remaining['low'])}–{format_duration(remaining['high'])} left[/]{tag}"
            )
    runtimes = d["progress"]["per_runtime"]
    if len(runtimes) != len(d["configurations"]):
        lines.append("")
        lines += [
            f"[b]{escape(name)}[/] {bar(p['done'] / (p['total'] or 1), 8, 'cyan')} {p['done']}/{p['total']}"
            for name, p in runtimes.items()
        ]
    return "\n".join(lines)


def phases_markup(running: dict[str, Any]) -> str:
    names = running.get("phases") or []
    if not names:
        return ""
    phase = running.get("phase") or {}
    progress = f" {phase['done']}/{phase.get('total', '?')}" if phase.get("done") is not None else ""
    shown = [f"[grey50]{escape(n)}[/]" for n in names[:-1]] + [f"[reverse magenta] {escape(names[-1])}{progress} [/]"]
    return " › ".join(shown)


def now_markup(d: dict[str, Any], now: datetime) -> str:
    focus = focus_configuration(d)
    if focus is None:
        return "Nothing planned."
    running = d.get("running")
    lines = [f"[b]{escape(focus['id'])}[/]"]
    if running:
        usual = running.get("usual_seconds") or running.get("expected_seconds")
        lines.append(
            f"item {escape(str(running['item']))} ({running['position']}/{running['total']}) · "
            f"elapsed {format_duration(running['elapsed_seconds'])}"
        )
        timeout = running.get("timeout_seconds")
        over = usual and running["elapsed_seconds"] > 3 * usual
        lines.append(
            f"[grey62]usual {format_duration(usual) if usual else '–'} ({running['usual_source']})"
            f" · timeout {format_duration(timeout) if timeout else '–'}[/]"
            + ("  [yellow]over 3× usual[/]" if over else "")
        )
        if phases := phases_markup(running):
            lines.append(phases)
    else:
        lines.append("[grey62]nothing running right now[/]")
    fraction = focus["done"] / (focus["total"] or 1)
    lines += ["", f"{bar(fraction, 22)} {100 * fraction:.1f} %", ""]
    lines.append(escape(results_line(focus)))
    speed = d["speed"]["per_configuration"].get(focus["id"], {})
    loads = ", ".join(f"{s:.1f} s" for s in speed.get("load_seconds", [])) or "–"
    lines.append(f"{speed.get('tokens_per_second') or '–'} tok/s · load {loads}")
    if d.get("cost"):
        cost = d["cost"]
        lines.append(
            f"API cost ${cost['so_far_usd']:.2f}, expected ${cost['expected_total_usd']['low']:.2f}"
            f"–{cost['expected_total_usd']['high']:.2f} · rate-limit waits {format_duration(cost['rate_limit_wait_seconds'])}"
        )
    lines += ["", *eta_lines(d, now), "", f"[grey62]{escape(settings_line(focus['settings']))}[/]"]
    return "\n".join(lines)


def machine_markup(d: dict[str, Any]) -> str:
    machine = d["machine"]
    latest = machine.get("latest") or {}
    series = machine["series"]
    throttling = latest.get("thermal_throttling") is True
    lines: list[str] = []
    if latest.get("temperature_c") is not None:
        colour = "yellow" if throttling else "magenta"
        lines += [
            f"GPU {latest['temperature_c']:.0f} °C" + (" [yellow]throttling[/]" if throttling else ""),
            f"[{colour}]{spark(series.get('temperature_c', []))}[/]",
        ]
    tokens = [i["tokens_per_second"] for i in d["speed"]["items"] if i.get("tokens_per_second") is not None]
    if tokens:
        lines += [f"tok/s {tokens[-1]:.1f}", f"[cyan]{spark(tokens)}[/]"]
    lines.append("")
    if latest.get("gpu_percent") is not None:
        lines.append(f"GPU load {latest['gpu_percent']:.0f} %")
    if latest.get("vram_used_mb") is not None:
        lines.append(f"VRAM {latest['vram_used_mb'] / 1024:.1f}/{(latest.get('vram_total_mb') or 0) / 1024:.1f} GB")
    if latest.get("ram_used_mb") is not None:
        lines.append(f"RAM {latest['ram_used_mb'] / 1024:.1f}/{(latest.get('ram_total_mb') or 0) / 1024:.1f} GB")
    if latest.get("power_w") is not None:
        lines.append(f"{latest['power_w']:.0f} W")
    seen = machine.get("thermal_throttling_seen")
    lines.append(f"throttling {'unknown' if seen is None else 'seen' if seen else 'none'}")
    if not latest:
        lines = ["No machine-state samples yet."]
    return "\n".join(lines).strip()


def events_markup(d: dict[str, Any], count: int = EVENTS_SHOWN) -> str:
    lines = []
    for entry in d["log"][:count]:
        text = escape(entry["text"])
        moment = f"{datetime.fromisoformat(entry['t']).astimezone():%H:%M:%S}" if entry.get("t") else ""
        lines.append(f"[grey50]{moment}[/] " + (f"[yellow]{text}[/]" if entry["warn"] else text))
    return "\n".join(lines)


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
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape,backspace", "app.pop_screen", "Sessions"),
        Binding("q", "app.quit", "Quit"),
    ]

    DEFAULT_CSS = """
    #hdr { padding: 0 1; height: auto; margin-bottom: 1; }
    #panels { grid-size: 3 2; grid-columns: 1fr 1.3fr 1fr; grid-rows: 1fr auto; padding: 0 1; }
    #panels Static { border: round $primary-darken-2; padding: 0 1; height: 100%; }
    #events { column-span: 3; height: auto; max-height: 10; }
    """

    def __init__(self, session_id: str) -> None:
        super().__init__()
        self.session_id = session_id

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="hdr")
        with Grid(id="panels"):
            yield Static("", id="plan")
            yield Static("", id="now")
            yield Static("", id="machine")
            yield Static("", id="events")
        yield Footer()

    def on_mount(self) -> None:
        for name, title in (("plan", "Run plan"), ("now", "Now running"), ("machine", "Machine · 5 s"), ("events", "Events")):
            self.query_one(f"#{name}", Static).border_title = title
        self.refresh_detail()
        self.set_interval(REFRESH_SECONDS, self.refresh_detail)

    def refresh_detail(self) -> None:
        store: SessionStore = self.app.store  # type: ignore[attr-defined]
        d = store.detail(self.session_id)
        if d is None:
            self.query_one("#hdr", Static).update("No such session.")
            return
        now = datetime.now().astimezone()
        self.query_one("#hdr", Static).update(header_markup(d))
        self.query_one("#plan", Static).update(plan_markup(d))
        self.query_one("#now", Static).update(now_markup(d, now))
        self.query_one("#now", Static).border_title = "Now running" if d.get("running") else "Run configuration"
        self.query_one("#machine", Static).update(machine_markup(d))
        self.query_one("#events", Static).update(events_markup(d))


class MonitorApp(App[None]):
    TITLE = "Run monitor"

    def __init__(self, store: SessionStore) -> None:
        super().__init__()
        self.store = store

    def on_mount(self) -> None:
        self.push_screen(SessionList())
