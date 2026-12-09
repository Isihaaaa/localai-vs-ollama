"""HumanEval+ through the resumable run, with fake Runtimes and a fake sandbox (#6)."""

import json
from pathlib import Path

import pytest

from harness.benchmark_run import RunInterrupted
from harness.humaneval import Problem
from harness.sandbox import SandboxUnavailable, Verdict

from test_benchmark_run import FakeRuntimes, by_runtime
from test_session_contract import contract_run, of_type


class FakeSandbox:
    """Passes a program whose function returns ``2 * i``; ``hangs`` and ``down`` play a timeout and a lost Docker.

    With a ``clock`` (the fake Runtimes' clock) every program takes ``seconds``.
    """

    def __init__(self, clock: FakeRuntimes | None = None, seconds: float = 3.0) -> None:
        self.hangs: set[int] = set()
        self.down = False
        self.runs = 0
        self._clock = clock
        self._seconds = seconds

    def run(self, program: str) -> Verdict:
        if self.down:
            raise SandboxUnavailable("Docker is not running.")
        self.runs += 1
        if self._clock is not None:
            self._clock.seconds += self._seconds
        index = int(program.split("def f", 1)[1].split("(", 1)[0])
        if index in self.hangs:
            return Verdict("timeout")
        if f"return {2 * index}\n" in program:
            marker = program.rstrip().rsplit("print('", 1)[1].rstrip("')")
            return Verdict("passed", output=f"{marker}\n")
        return Verdict("failed", "AssertionError")


def problems(sandbox: FakeSandbox) -> list[Problem]:
    return [
        Problem(
            index=i,
            task_id=f"HumanEval/{i}",
            # FakeRuntimes reads the question number from "Question i:" in the prompt.
            signature=f'def f{i}() -> int:\n    """Question {i}: twice {i}."""\n',
            entry_point=f"f{i}",
            test=f"def check(candidate):\n    assert candidate() == {2 * i}\n",
            sandbox=sandbox,
        )
        for i in range(5)
    ]


def solutions(fake: FakeRuntimes, wrong: int | None = None) -> FakeRuntimes:
    for i in range(5):
        fake.replies[i] = f"```python\ndef f{i}() -> int:\n    return {2 * i + (i == wrong)}\n```"
    return fake


def humaneval_run(fake: FakeRuntimes, tmp_path: Path, sandbox: FakeSandbox, **extra: object) -> Path:
    return contract_run(
        fake,
        tmp_path,
        problems=problems(sandbox),
        benchmark="humaneval-python",
        command="uv run harness humaneval-python --start 0 --count 5",
        scoring_phase="test execution",
        **extra,
    )


def test_pass_at_1_is_the_share_of_problems_whose_tests_all_pass_per_runtime(tmp_path: Path) -> None:
    sandbox = FakeSandbox()
    sandbox.hangs = {4}
    path = humaneval_run(solutions(FakeRuntimes(), wrong=3), tmp_path, sandbox)

    results = by_runtime(json.loads(path.read_text(encoding="utf-8")))
    assert results["localai"]["accuracy"] == 0.6
    assert results["ollama"]["accuracy"] == 0.6
    assert results["localai"]["unparseable"] == 0
    assert sandbox.runs == 10


def test_a_response_without_code_is_unparseable_and_wrong(tmp_path: Path) -> None:
    fake = solutions(FakeRuntimes())
    fake.replies[2] = "I am not sure how to do this."
    path = humaneval_run(fake, tmp_path, FakeSandbox())

    results = by_runtime(json.loads(path.read_text(encoding="utf-8")))
    assert results["localai"]["unparseable_indices"] == [2]
    assert results["localai"]["accuracy"] == 0.8


def test_each_item_reports_generation_then_test_execution_as_phases(tmp_path: Path) -> None:
    humaneval_run(solutions(FakeRuntimes()), tmp_path, FakeSandbox())

    phases = [(e["configuration"], e["item"], e["phase"]) for e in of_type(tmp_path, "item_phase")]
    assert phases[:4] == [
        ("localai", "0", "generation"),
        ("localai", "0", "test execution"),
        ("localai", "1", "generation"),
        ("localai", "1", "test execution"),
    ]
    assert len(phases) == 20


def test_other_benchmarks_report_no_phases(tmp_path: Path) -> None:
    contract_run(FakeRuntimes(), tmp_path)

    assert of_type(tmp_path, "item_phase") == []


def test_a_lost_sandbox_stops_the_run_and_the_same_command_resumes_it(tmp_path: Path) -> None:
    sandbox = FakeSandbox()
    fake = solutions(FakeRuntimes())
    fake.kill_after = None
    sandbox.down = True
    with pytest.raises(RunInterrupted, match="Docker is not running"):
        humaneval_run(fake, tmp_path, sandbox)
    ended = of_type(tmp_path, "session_ended")[-1]
    assert ended["reason"] == "runtime_lost"

    sandbox.down = False
    path = humaneval_run(fake, tmp_path, sandbox)

    assert by_runtime(json.loads(path.read_text(encoding="utf-8")))["ollama"]["accuracy"] == 1.0


def test_an_items_time_includes_its_test_execution_but_its_generation_time_is_kept_apart(tmp_path: Path) -> None:
    fake = solutions(FakeRuntimes())  # every answer takes 1 s
    path = humaneval_run(fake, tmp_path, FakeSandbox(clock=fake, seconds=3.0))

    finished = of_type(tmp_path, "item_finished")
    assert {e["seconds"] for e in finished} == {4.0}
    assert {e["metrics"]["generation_seconds"] for e in finished} == {1.0}
    performance = by_runtime(json.loads(path.read_text(encoding="utf-8")))["localai"]["performance"]
    assert performance["generation_seconds"] == 5.0
    assert performance["scoring_seconds"] == 15.0
