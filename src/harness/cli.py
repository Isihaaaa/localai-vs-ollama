"""Command line entry point: ``uv run harness doctor`` / ``skeleton`` / ``gsm8k`` / ``mmlu`` / ``charts`` / ``watch``."""

import argparse
import shlex
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from harness import gsm8k, mmlu
from harness.benchmark import BenchmarkQuestion
from harness.benchmark_run import RunInterrupted, run_benchmark
from harness.doctor import format_checklist, run_checks
from harness.machine import REPO_ROOT, LocalHost, MachineDescription, describe_machine
from harness.machine_state import machine_sampler
from harness.model_file import ModelFile
from harness.runtimes import (
    LocalAI,
    Ollama,
    Runtime,
    RuntimeRequestFailed,
    RuntimeUnavailable,
    ThinkingMode,
)
from harness.models import CORE_MODEL, MODELS, Model
from harness.sampling import VENDOR
from harness.selection import select_problems
from harness.skeleton import run_skeleton

# Generous: a 9B model with Thinking mode on a laptop GPU, or CPU-only, can take minutes.
REQUEST_TIMEOUT_S = 1800
# The doctor only asks for versions and model lists.
DOCTOR_TIMEOUT_S = 10


@dataclass(frozen=True)
class _Benchmark:
    """A Benchmark the harness can run: where its split comes from and how it is read."""

    name: str
    title: str
    ensure_split: Callable[[Path], Path]
    count: Callable[[Path], int]
    load: Callable[[Path, list[int]], Sequence[BenchmarkQuestion]]
    item_estimate_seconds: dict[ThinkingMode, float]
    """Rough seconds per question for the Run monitor until this machine has measured some."""

    def test_split(self) -> Path:
        return self.ensure_split(REPO_ROOT / "data" / self.name / "test.jsonl")


BENCHMARKS = {
    b.name: b
    for b in [
        # From the Core model on the RTX 3080 laptop: GSM8K ~50-130 s per problem with Thinking mode on.
        _Benchmark(
            "gsm8k",
            "GSM8K",
            gsm8k.ensure_test_split,
            gsm8k.count_problems,
            gsm8k.load_problems,
            {ThinkingMode.ON: 90.0, ThinkingMode.OFF: 15.0},
        ),
        _Benchmark(
            "mmlu",
            "MMLU",
            mmlu.ensure_test_split,
            mmlu.count_questions,
            mmlu.load_questions,
            {ThinkingMode.ON: 90.0, ThinkingMode.OFF: 20.0},
        ),
    ]
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Check the prerequisites of a run")
    _add_runtime_urls(doctor)
    skeleton = commands.add_parser("skeleton", help="One GSM8K problem through both Runtimes")
    skeleton.add_argument("--index", type=int, default=0, help="GSM8K test problem index")
    _add_run_arguments(skeleton)
    for benchmark in BENCHMARKS.values():
        _add_benchmark_command(commands, benchmark)
    charts = commands.add_parser("charts", help="Chart images for the deck from results/ only")
    charts.add_argument("--lang", choices=["hu", "en"], default="hu", help="Label language (default: hu)")
    charts.add_argument(
        "--out", type=Path, help="Output folder (default: docs/charts, or docs/charts/en with --lang en)"
    )
    charts.add_argument("--machine-id", help="Chart only this machine's local runs (default: every machine)")
    watch = commands.add_parser(
        "watch", help="Run monitor: a read-only live view of this machine's Measurement sessions"
    )
    watch.add_argument("--tui", action="store_true", help="Compact terminal view instead of the web page")
    watch.add_argument(
        "--lan",
        action="store_true",
        help="Open the web page to the local network, behind a one-time access key (default: this machine only)",
    )
    watch.add_argument("--port", type=int, default=8765, help="Web page port (default: 8765)")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _doctor(args)
    if args.command == "charts":
        return _charts(args)
    if args.command == "watch":
        return _watch(args)
    if args.command in BENCHMARKS:
        return _run(BENCHMARKS[args.command], args, argv)
    return _skeleton(args)


def _add_benchmark_command(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]", benchmark: _Benchmark
) -> None:
    command = commands.add_parser(
        benchmark.name,
        help=f"{benchmark.title} through both Runtimes; rerun the same command to resume an interrupted run",
    )
    command.add_argument(
        "--model",
        choices=list(MODELS),
        default=CORE_MODEL.name,
        help=f"The Model to ask (default: {CORE_MODEL.name}, the Core model)",
    )
    command.add_argument(
        "--thinking",
        choices=[mode.value for mode in ThinkingMode],
        default=ThinkingMode.ON.value,
        help="Thinking mode: let the model reason before answering, or not (default: on). "
        + "".join(
            f"{m.name} cannot switch reasoning off: off is its effort '{m.reasoning_effort(ThinkingMode.OFF)}'. "
            for m in MODELS.values()
            if m.reasoning_effort(ThinkingMode.OFF) != ThinkingMode.OFF.reasoning_effort
        ),
    )
    command.add_argument(
        "--sampling",
        choices=list(CORE_MODEL.profiles),
        default=VENDOR.name,
        help=(
            "Sampling profile, pinned identically on every Runtime "
            "(default: vendor, the model vendor's recommendation for the chosen Model)"
        ),
    )
    command.add_argument(
        "--subset", type=int, help="A fixed, reproducible subset of this many questions (default: full split)"
    )
    command.add_argument("--start", type=int, help=f"First {benchmark.title} test question index of a range")
    command.add_argument(
        "--count", type=int, help="Number of questions in the range (default: all from --start)"
    )
    command.add_argument(
        "--runtime",
        action="append",
        choices=[LocalAI.name, Ollama.name],
        help="Ask only this Runtime; repeat for several (default: all)",
    )
    _add_run_arguments(command)


def _add_runtime_urls(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--localai-url", default="http://localhost:8080")
    parser.add_argument("--ollama-url", default="http://localhost:11434")


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """The options of every command that sends questions to the Runtimes."""
    _add_runtime_urls(parser)
    parser.add_argument("--machine-id", help="Override the derived machine id")
    parser.add_argument(
        "--wait", type=int, default=600, help="Seconds to wait for the Runtimes to list the model"
    )


def _runtimes(http: httpx.Client, args: argparse.Namespace) -> list[Runtime]:
    return [LocalAI(http, args.localai_url), Ollama(http, args.ollama_url)]


def _model_file(model: Model) -> ModelFile:
    return ModelFile(name=model.model_file, sha256=_recorded_sha256(model.model_file))


def _machine(args: argparse.Namespace) -> MachineDescription:
    return describe_machine(LocalHost(), machine_id=args.machine_id)


def _doctor(args: argparse.Namespace) -> int:
    host = LocalHost()
    with httpx.Client(timeout=DOCTOR_TIMEOUT_S) as http:
        checks = run_checks(
            host,
            describe_machine(host),
            _runtimes(http, args),
            CORE_MODEL.name,
            disk_path=str(REPO_ROOT),
        )
    print(format_checklist(checks))
    if all(check.passed for check in checks):
        print("Ready to run.")
        return 0
    print("Some prerequisites are missing; fix the failed checks above.", file=sys.stderr)
    return 1


def _charts(args: argparse.Namespace) -> int:
    from harness.chart_data import load_results
    from harness.charts import LANGUAGES, build_charts

    out_dir = args.out or (REPO_ROOT / "docs" / "charts" / ("" if args.lang == "hu" else args.lang))
    results = load_results(REPO_ROOT / "results", machine_id=args.machine_id)
    written = build_charts(results, out_dir, LANGUAGES[args.lang])
    for name, path in written.items():
        print(f"{name}: {_shown(path) if path else 'skipped, no data yet'}")
    return 0


def _watch(args: argparse.Namespace) -> int:
    from harness.monitor.sessions import SessionStore

    store = SessionStore(REPO_ROOT / "runs", REPO_ROOT / "results")
    if args.tui:
        if args.lan:
            print("error: --lan is for the web page; the terminal view is local only", file=sys.stderr)
            return 2
        from harness.monitor.tui import MonitorApp

        MonitorApp(store).run()
        return 0
    from harness.monitor.web import serve

    try:
        serve(store, port=args.port, lan=args.lan)
    except KeyboardInterrupt:
        pass
    return 0


def _shown(path: Path) -> Path:
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def _skeleton(args: argparse.Namespace) -> int:
    with httpx.Client(timeout=REQUEST_TIMEOUT_S) as http:
        runtimes = _runtimes(http, args)
        try:
            _wait_until_ready(runtimes, CORE_MODEL, args.wait)
            problem = gsm8k.load_problem(BENCHMARKS["gsm8k"].test_split(), args.index)
            path = run_skeleton(
                runtimes=runtimes,
                model=CORE_MODEL.name,
                model_file=_model_file(CORE_MODEL),
                problem=problem,
                machine=_machine(args),
                results_dir=REPO_ROOT / "results",
                raw_dir=REPO_ROOT / "runs",
                now=datetime.now(UTC),
            )
        except (RuntimeUnavailable, RuntimeRequestFailed) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1

    print(f"Result written to {path.relative_to(REPO_ROOT)}")
    print(path.read_text(encoding="utf-8"))
    return 0


def _resume_command(argv: Sequence[str]) -> str:
    """The exact command that resumes this run, shown by the Run monitor for an interrupted session."""
    return shlex.join(["uv", "run", "harness", *argv])


def _run(benchmark: _Benchmark, args: argparse.Namespace, argv: Sequence[str]) -> int:
    split = benchmark.test_split()
    try:
        indices, selection = select_problems(
            benchmark.count(split), subset=args.subset, start=args.start, count=args.count
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    problems = benchmark.load(split, indices)
    model = MODELS[args.model]
    thinking_mode = ThinkingMode(args.thinking)
    with httpx.Client(timeout=REQUEST_TIMEOUT_S) as http:
        runtimes = [r for r in _runtimes(http, args) if not args.runtime or r.name in args.runtime]
        try:
            _wait_until_ready(runtimes, model, args.wait)
            path = run_benchmark(
                runtimes=runtimes,
                model=model.name,
                model_file=_model_file(model),
                thinking_mode=thinking_mode,
                reasoning_effort=model.reasoning_effort(thinking_mode),
                sampling=model.profiles[args.sampling],
                benchmark=benchmark.name,
                problems=problems,
                selection=selection,
                machine=_machine(args),
                results_dir=REPO_ROOT / "results",
                raw_dir=REPO_ROOT / "runs",
                now=datetime.now(UTC),
                progress=_print_progress,
                command=_resume_command(argv),
                sample_machine=machine_sampler(LocalHost()),
                request_timeout_seconds=REQUEST_TIMEOUT_S,
                item_estimate_seconds=benchmark.item_estimate_seconds[thinking_mode],
            )
        except (RuntimeUnavailable, RuntimeRequestFailed, RunInterrupted) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("Interrupted. Run the same command again to continue where it stopped.", file=sys.stderr)
            return 130

    print(f"Result written to {path.relative_to(REPO_ROOT)}")
    return 0


def _print_progress(line: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {line}", file=sys.stderr, flush=True)


def _wait_until_ready(runtimes: list[Runtime], model: Model, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    for runtime in runtimes:
        while True:
            try:
                if runtime.has_model(model.name):
                    break
            except RuntimeUnavailable:
                if time.monotonic() > deadline:
                    raise
            if time.monotonic() > deadline:
                raise RuntimeUnavailable(
                    f"{runtime.name} is up but does not list the model '{model.name}'. "
                    + _model_setup_hint(model)
                )
            print(f"Waiting for {runtime.name} to list '{model.name}'...", file=sys.stderr)
            time.sleep(5)
    if _recorded_sha256(model.model_file) is None and model is not CORE_MODEL:
        # LocalAI lists a Model from its config even before its Model file is downloaded.
        raise RuntimeUnavailable(f"{model.model_file} has not been downloaded yet. " + _model_setup_hint(model))


def _model_setup_hint(model: Model) -> str:
    if model is CORE_MODEL:
        return "Check `docker compose logs model-fetch ollama-model localai`."
    return (
        f"Run `docker compose --profile {model.name} up -d` to download and register it, then check "
        f"`docker compose logs model-fetch-{model.name} ollama-model-{model.name}`."
    )


def _recorded_sha256(model_file: str) -> str | None:
    """The checksum `model-fetch` recorded when it downloaded the Model file."""
    path = REPO_ROOT / ".state" / f"{model_file}.sha256"
    return path.read_text(encoding="utf-8").strip() if path.exists() else None


if __name__ == "__main__":
    sys.exit(main())
