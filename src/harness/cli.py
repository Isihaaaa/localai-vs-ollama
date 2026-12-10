"""Command line entry point: ``uv run harness doctor`` / ``skeleton`` / ``gsm8k`` / ``mmlu`` / ``humaneval-python`` / ``humaneval-kotlin`` / ``humaneval-csharp`` / ``humaneval-typescript`` / ``reference`` / ``features`` / ``speed`` / ``charts`` / ``dashboard`` / ``offline-check`` / ``watch``."""

import argparse
import json
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from harness import gsm8k, humaneval, mmlu
from harness.benchmark import BenchmarkQuestion
from harness.benchmark_run import RunInterrupted, run_benchmark
from harness.doctor import format_checklist, run_checks
from harness.machine import REPO_ROOT, LocalHost, MachineDescription, describe_machine
from harness.machine_state import machine_sampler
from harness.measurement_session import COMPLETED, SESSION_DIR, MeasurementSession, PlannedConfiguration
from harness.model_file import ModelFile
from harness.runtimes import (
    LocalAI,
    Ollama,
    Runtime,
    RuntimeRequestFailed,
    RuntimeUnavailable,
    ThinkingMode,
    Vllm,
)
from harness.models import CORE_MODEL, MODELS, Model
from harness.results import stamp
from harness.sampling import VENDOR
from harness.selection import select_problems
from harness.skeleton import run_skeleton

# Generous: a 9B model with Thinking mode on a laptop GPU, or with RAM offload, can take minutes.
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
    metric: str = "accuracy"
    """What a Runtime's ``accuracy`` in the result file means for this Benchmark."""
    prepare: Callable[[], None] = lambda: None
    """Readies what scoring needs before the run starts, e.g. the code sandbox's image."""
    scoring_phase: str | None = None
    """Scoring as a phase of each Work item, when it takes time of its own."""
    settings: Mapping[str, Any] = field(default_factory=dict)
    """Added to every Run configuration's settings in the Run plan."""

    def test_split(self) -> Path:
        return self.ensure_split(REPO_ROOT / "data" / self.name / "test.jsonl")

    def plan_settings(self) -> dict[str, Any]:
        """What every Run configuration's settings in the Run plan get: the metric and ``settings``."""
        return {"metric": self.metric, **self.settings}


def _humaneval(language: humaneval.Language, item_estimate_seconds: dict[ThinkingMode, float]) -> _Benchmark:
    """HumanEval in one language: one fresh container of the language's sandbox per solution (#6, #7)."""
    sandbox = language.sandbox()

    def load(path: Path, indices: list[int]) -> Sequence[BenchmarkQuestion]:
        return humaneval.load_problems(path, indices, sandbox, language)

    return _Benchmark(
        language.benchmark,
        language.title,
        language.ensure_split,
        humaneval.count_problems,
        load,
        item_estimate_seconds,
        metric="pass@1",
        prepare=lambda: sandbox.ensure_image(REPO_ROOT / "docker" / language.docker_dir),
        scoring_phase="test execution",
        settings={"sandbox": sandbox.describe()},
    )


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
        # A guess until measured: a function's worth of code, plus a few seconds of tests;
        # Kotlin adds about 8 s of compiling.
        _humaneval(humaneval.PYTHON, {ThinkingMode.ON: 120.0, ThinkingMode.OFF: 25.0}),
        _humaneval(humaneval.KOTLIN, {ThinkingMode.ON: 130.0, ThinkingMode.OFF: 35.0}),
        _humaneval(humaneval.CSHARP, {ThinkingMode.ON: 120.0, ThinkingMode.OFF: 25.0}),
        _humaneval(humaneval.TYPESCRIPT, {ThinkingMode.ON: 120.0, ThinkingMode.OFF: 25.0}),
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
    _add_reference_command(commands)
    features = commands.add_parser(
        "features", help="Probe each Runtime's features and regenerate docs/feature-matrix.md"
    )
    features.add_argument(
        "--runtime",
        action="append",
        choices=[LocalAI.name, Ollama.name, Vllm.name],
        help=f"Probe only this Runtime; repeat for several (default: {LocalAI.name} and {Ollama.name})",
    )
    _add_run_arguments(features)
    speed = commands.add_parser(
        "speed", help="Speed and resource measurements: load time, TTFT, tok/s at 1 / 4 / 8 concurrent requests"
    )
    speed.add_argument(
        "--runtime",
        action="append",
        choices=[LocalAI.name, Ollama.name, Vllm.name],
        help=f"Measure only this Runtime; repeat for several (default: {LocalAI.name} and {Ollama.name}). "
        f"{Vllm.name} runs alone, with the other Runtimes stopped",
    )
    speed.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8], help="Concurrency levels (default: 1 4 8)")
    speed.add_argument("--samples", type=int, default=3, help="Rounds per concurrency level (default: 3)")
    speed.add_argument("--max-tokens", type=int, default=512, help="Completion tokens per request (default: 512)")
    _add_run_arguments(speed)
    charts = commands.add_parser("charts", help="Chart images for the deck from results/ only")
    charts.add_argument("--lang", choices=["hu", "en"], default="hu", help="Label language (default: hu)")
    charts.add_argument(
        "--out", type=Path, help="Output folder (default: docs/charts, or docs/charts/en with --lang en)"
    )
    charts.add_argument("--machine-id", help="Chart only this machine's local runs (default: every machine)")
    dashboard = commands.add_parser(
        "dashboard", help="Interactive dashboard (one offline HTML page) from results/ only"
    )
    dashboard.add_argument("--lang", choices=["hu", "en"], default="hu", help="Label language (default: hu)")
    dashboard.add_argument(
        "--out", type=Path, help="Output folder (default: docs/dashboard, or docs/dashboard/en with --lang en)"
    )
    commands.add_parser(
        "offline-check",
        help="Prove the offline stack's containers cannot reach the internet (docker-compose.offline.yml)",
    )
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
    if args.command == "offline-check":
        return _offline_check()
    if args.command == "doctor":
        return _doctor(args)
    if args.command == "charts":
        return _charts(args)
    if args.command == "dashboard":
        return _dashboard(args)
    if args.command == "watch":
        return _watch(args)
    if args.command == "speed":
        return _speed(args, argv)
    if args.command == "reference":
        return _reference(args, argv)
    if args.command == "features":
        return _features(args, argv)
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
        choices=[LocalAI.name, Ollama.name, Vllm.name],
        help=(
            f"Ask only this Runtime; repeat for several (default: {LocalAI.name} and {Ollama.name}). "
            f"{Vllm.name} serves a different Model file, so it runs alone, with "
            f"`docker compose --profile {Vllm.name} up -d` and the other Runtimes stopped"
        ),
    )
    _add_run_arguments(command)


def _add_reference_command(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    from harness.reference import REFERENCE_MODELS

    command = commands.add_parser(
        "reference",
        help="A Benchmark asked of a Reference model (Claude) over the Anthropic API; needs credentials and costs money",
    )
    command.add_argument("benchmark", choices=list(BENCHMARKS), help="The Benchmark to ask")
    command.add_argument("--model", choices=list(REFERENCE_MODELS), required=True, help="The Reference model")
    command.add_argument(
        "--thinking",
        choices=[mode.value for mode in ThinkingMode],
        default=ThinkingMode.ON.value,
        help="Thinking mode (default: on). claude-opus-5-5 cannot switch thinking off: off is its effort 'low'",
    )
    command.add_argument("--subset", type=int, help="The same reproducible Subset as the local runs (default: full split)")
    command.add_argument("--start", type=int, help="First test question index of a range")
    command.add_argument("--count", type=int, help="Number of questions in the range")
    command.add_argument("--yes", action="store_true", help="Skip the cost confirmation (for unattended runs)")


def _add_runtime_urls(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--localai-url", default="http://localhost:8080")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--vllm-url", default="http://localhost:8000")


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """The options of every command that sends questions to the Runtimes."""
    _add_runtime_urls(parser)
    parser.add_argument("--machine-id", help="Override the derived machine id")
    parser.add_argument(
        "--wait", type=int, default=600, help="Seconds to wait for the Runtimes to list the model"
    )


def _runtimes(http: httpx.Client, args: argparse.Namespace) -> list[Runtime]:
    """LocalAI and Ollama, the controlled comparison; vLLM only when ``--runtime`` names it."""
    names = getattr(args, "runtime", None) or [LocalAI.name, Ollama.name]
    runtimes: list[Runtime] = [
        LocalAI(http, args.localai_url),
        Ollama(http, args.ollama_url),
        Vllm(http, args.vllm_url),
    ]
    return [r for r in runtimes if r.name in names]


def _model_file(model: Model, runtimes: Sequence[Runtime] = ()) -> ModelFile:
    if any(r.name == Vllm.name for r in runtimes):
        if model.vllm is None:
            raise ValueError(f"{model.name} is not set up for {Vllm.name}; only {CORE_MODEL.name} is (#30).")
        if len(runtimes) > 1:
            raise ValueError(
                f"{Vllm.name} serves a different Model file than the other Runtimes, "
                f"so it runs alone: pass only `--runtime {Vllm.name}`."
            )
        return model.vllm.model_file()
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


def _offline_check() -> int:
    from harness.offline import all_passed, check_offline, docker_probe, format_report, machine_is_online

    results = check_offline(docker_probe)
    print(format_report(results, machine_online=machine_is_online()))
    return 0 if all_passed(results) else 1


def _charts(args: argparse.Namespace) -> int:
    from harness.chart_data import load_results
    from harness.charts import LANGUAGES, build_charts

    out_dir = args.out or (REPO_ROOT / "docs" / "charts" / ("" if args.lang == "hu" else args.lang))
    results = load_results(REPO_ROOT / "results", machine_id=args.machine_id)
    written = build_charts(results, out_dir, LANGUAGES[args.lang])
    for name, path in written.items():
        print(f"{name}: {_shown(path) if path else 'skipped, no data yet'}")
    return 0


def _dashboard(args: argparse.Namespace) -> int:
    from harness.chart_data import load_results
    from harness.dashboard import build_dashboard

    out_dir = args.out or (REPO_ROOT / "docs" / "dashboard" / ("" if args.lang == "hu" else args.lang))
    path = build_dashboard(load_results(REPO_ROOT / "results"), out_dir, args.lang)
    print(f"Dashboard written to {_shown(path)}; open it in a browser, no server needed")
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
    """The exact command that resumes this Measurement session, shown by the Run monitor when it is interrupted."""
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
        runtimes = _runtimes(http, args)
        try:
            model_file = _model_file(model, runtimes)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        try:
            benchmark.prepare()
            _wait_until_ready(runtimes, model, args.wait)
            path = run_benchmark(
                runtimes=runtimes,
                model=model.name,
                model_file=model_file,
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
                extra_settings=benchmark.plan_settings(),
                scoring_phase=benchmark.scoring_phase,
            )
        except (RuntimeUnavailable, RuntimeRequestFailed, RunInterrupted) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("Interrupted. Run the same command again to continue where it stopped.", file=sys.stderr)
            return 130

    _print_scores(benchmark, path)
    print(f"Result written to {path.relative_to(REPO_ROOT)}")
    return 0


def _print_scores(benchmark: _Benchmark, path: Path) -> None:
    """Each Run configuration's score, under the name the Benchmark gives it (pass@1 for HumanEval+)."""
    result = json.loads(path.read_text(encoding="utf-8"))
    for entry in result["results"]:
        print(f"{entry['runtime']}: {benchmark.metric} {entry['accuracy']}")


def _reference(args: argparse.Namespace, argv: Sequence[str]) -> int:
    import anthropic

    from harness.reference import (
        API_DEFAULTS,
        REFERENCE_MODELS,
        RESULTS_DIR,
        ClaudeReference,
        estimate_cost,
        session_settings,
    )

    benchmark = BENCHMARKS[args.benchmark]
    split = benchmark.test_split()
    try:
        indices, selection = select_problems(
            benchmark.count(split), subset=args.subset, start=args.start, count=args.count
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    problems = benchmark.load(split, indices)
    model = REFERENCE_MODELS[args.model]
    thinking_mode = ThinkingMode(args.thinking)

    print(f"Estimated cost: {estimate_cost(model, problems, thinking_mode).describe(model)}")
    if not args.yes:
        if not sys.stdin.isatty():
            print("error: not confirmed; pass --yes to run without asking.", file=sys.stderr)
            return 2
        try:
            answer = input("Start the reference run? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            print("Not started.")
            return 1

    try:
        client = anthropic.Anthropic(timeout=REQUEST_TIMEOUT_S)
    except anthropic.AnthropicError as error:
        print(f"error: no Anthropic credentials ({error}). Run `ant auth login` or set ANTHROPIC_API_KEY.", file=sys.stderr)
        return 1
    reference = ClaudeReference(client, model)
    machine = describe_machine(LocalHost(), machine_id=RESULTS_DIR)
    try:
        benchmark.prepare()
        path = run_benchmark(
            runtimes=[reference],
            model=model.id,
            model_file=model.model_file(),
            thinking_mode=thinking_mode,
            reasoning_effort=model.reasoning_effort(thinking_mode),
            sampling=API_DEFAULTS,
            benchmark=benchmark.name,
            problems=problems,
            selection=selection,
            machine=machine,
            results_dir=REPO_ROOT / "results",
            raw_dir=REPO_ROOT / "runs",
            now=datetime.now(UTC),
            progress=_print_progress,
            command=_resume_command(_confirmed(argv)),
            sample_machine=machine_sampler(LocalHost()),
            request_timeout_seconds=REQUEST_TIMEOUT_S,
            item_estimate_seconds=benchmark.item_estimate_seconds[thinking_mode],
            hardware_profile="api",
            item_cost=model.cost_usd,
            extra_settings={**benchmark.plan_settings(), **session_settings(model)},
            scoring_phase=benchmark.scoring_phase,
        )
    except (RuntimeUnavailable, RuntimeRequestFailed, RunInterrupted) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Run the same command again to continue where it stopped.", file=sys.stderr)
        return 130
    _print_scores(benchmark, path)
    print(f"Result written to {path.relative_to(REPO_ROOT)}")
    return 0


def _confirmed(argv: Sequence[str]) -> list[str]:
    """The command with ``--yes``, so resuming it from the Run monitor's hint asks nothing again."""
    return [*argv] if "--yes" in argv else [*argv, "--yes"]


def _features(args: argparse.Namespace, argv: Sequence[str]) -> int:
    from harness.features import markdown, plan, probe_all, result_document, result_name
    from harness.results import write_result

    now = datetime.now(UTC)
    machine = _machine(args)
    with httpx.Client(timeout=REQUEST_TIMEOUT_S) as http:
        runtimes = _runtimes(http, args)
        try:
            _wait_until_ready(runtimes, CORE_MODEL, args.wait)
            session = _one_shot_session(
                "features", f"features {CORE_MODEL.name}", machine, now, plan(runtimes, CORE_MODEL.name), argv
            )
            with session.running(machine_sampler(LocalHost()), lost=(RuntimeUnavailable, RuntimeRequestFailed)):
                versions = {r.name: r.version() for r in runtimes}
                matrix = probe_all(runtimes, CORE_MODEL.name, progress=_print_progress, session=session)
        except (RuntimeUnavailable, RuntimeRequestFailed) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("Interrupted; nothing written. Run the command again.", file=sys.stderr)
            return 130
    document = result_document(matrix, CORE_MODEL.name, machine, versions, now)
    path = write_result(REPO_ROOT / "results" / machine.machine_id / result_name(now), document)
    doc = REPO_ROOT / "docs" / "feature-matrix.md"
    doc.write_text(markdown(document), encoding="utf-8")
    session.event("session_ended", reason=COMPLETED, result=path.name)
    print(f"Result written to {path.relative_to(REPO_ROOT)}; {doc.relative_to(REPO_ROOT)} regenerated")
    return 0


def _one_shot_session(
    kind: str,
    title: str,
    machine: MachineDescription,
    now: datetime,
    configurations: Sequence[PlannedConfiguration],
    argv: Sequence[str],
) -> MeasurementSession:
    """A Measurement session for work that is not resumed: each start is a new session.

    Its command starts the work again from the beginning.
    """
    session_id = f"{stamp(now)}-{kind}"
    return MeasurementSession.start(
        REPO_ROOT / "runs" / machine.machine_id / session_id / SESSION_DIR,
        session_id=session_id,
        kind=kind,
        title=title,
        command=_resume_command(argv),
        machine_id=machine.machine_id,
        configurations=configurations,
        resumable=False,
        warn=_print_progress,
    )


def _speed(args: argparse.Namespace, argv: Sequence[str]) -> int:
    from harness.results import write_result
    from harness.speed import measure, plan, result_name

    now = datetime.now(UTC)
    machine = _machine(args)
    with httpx.Client(timeout=REQUEST_TIMEOUT_S) as http:
        runtimes = _runtimes(http, args)
        try:
            model_file = _model_file(CORE_MODEL, runtimes)
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        try:
            _wait_until_ready(runtimes, CORE_MODEL, args.wait)
            configurations = plan(runtimes, CORE_MODEL.name, model_file, args.levels, args.samples, args.max_tokens)
            session = _one_shot_session(
                "speed", f"speed {CORE_MODEL.name}, concurrency {'/'.join(map(str, args.levels))}",
                machine, now, configurations, argv,
            )
            with session.running(machine_sampler(LocalHost()), lost=(RuntimeUnavailable, RuntimeRequestFailed)):
                document = measure(
                    runtimes,
                    CORE_MODEL.name,
                    model_file,
                    machine,
                    now,
                    levels=args.levels,
                    samples=args.samples,
                    max_tokens=args.max_tokens,
                    progress=_print_progress,
                    session=session,
                )
        except (RuntimeUnavailable, RuntimeRequestFailed) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("Interrupted; nothing written. Run the command again.", file=sys.stderr)
            return 130
    path = write_result(REPO_ROOT / "results" / machine.machine_id / result_name(now, CORE_MODEL.name), document)
    session.event("session_ended", reason=COMPLETED, result=path.name)
    for entry in document["results"]:
        print(
            f"{entry['runtime']} x{entry['concurrency']}: {entry['tokens_per_second']} tok/s, "
            f"TTFT {(entry['ttft_seconds'] or {}).get('median')} s, VRAM peak {entry['vram_peak_mib']} MiB"
        )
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
    uses_gguf = any(r.name != Vllm.name for r in runtimes)
    if uses_gguf and _recorded_sha256(model.model_file) is None and model is not CORE_MODEL:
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
