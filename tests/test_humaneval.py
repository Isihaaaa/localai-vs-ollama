import gzip
import json
from pathlib import Path

import pytest

from harness.humaneval import convert_release, count_problems, extract_code, load_problems
from harness.sandbox import Verdict

ROWS = [
    {
        "task_id": "HumanEval/0",
        "prompt": 'from typing import List\n\n\ndef add(a: int, b: int) -> int:\n    """Add two numbers."""\n',
        "canonical_solution": "    return a + b\n",
        "entry_point": "add",
        "test": "\n\ndef check(candidate):\n    assert candidate(1, 2) == 3\n",
    },
    {
        "task_id": "HumanEval/1",
        "prompt": 'def double(x: int) -> int:\n    """Twice x."""\n',
        "canonical_solution": "    return 2 * x\n",
        "entry_point": "double",
        "test": "\n\ndef check(candidate):\n    assert candidate(2) == 4\n",
    },
]


class RecordingSandbox:
    """Remembers the programs it was given and answers with a fixed verdict.

    A passing program prints the marker its last line writes, as a real one would.
    """

    def __init__(self, verdict: Verdict = Verdict("passed"), reaches_the_end: bool = True) -> None:
        self.verdict = verdict
        self.reaches_the_end = reaches_the_end
        self.programs: list[str] = []

    def run(self, program: str) -> Verdict:
        self.programs.append(program)
        if self.verdict.status == "passed" and self.reaches_the_end:
            marker = program.rstrip().rsplit("print(", 1)[1].strip("')\"")
            return Verdict("passed", output=f"{marker}\n")
        return self.verdict


@pytest.fixture
def test_split(tmp_path: Path) -> Path:
    path = tmp_path / "test.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in ROWS), encoding="utf-8")
    return path


def test_loads_a_problem_by_index_with_its_task_id(test_split: Path) -> None:
    [problem] = load_problems(test_split, [1], RecordingSandbox())
    assert problem.index == 1
    assert problem.task_id == "HumanEval/1"
    assert problem.subject is None
    assert count_problems(test_split) == 2


def test_the_prompt_gives_the_signature_and_asks_for_one_python_code_block(test_split: Path) -> None:
    [problem] = load_problems(test_split, [0], RecordingSandbox())
    prompt = problem.prompt()
    assert ROWS[0]["prompt"] in prompt
    assert "```python" in prompt


@pytest.mark.parametrize(
    ("response", "code"),
    [
        ("```python\ndef add(a, b):\n    return a + b\n```", "def add(a, b):\n    return a + b"),
        ("Here:\n```py\ndef add(a, b):\n    return a + b\n```\nDone.", "def add(a, b):\n    return a + b"),
        ("```\ndef add(a, b):\n    return a + b\n```", "def add(a, b):\n    return a + b"),
        # The block that defines the function wins over a usage example after it.
        (
            "```python\ndef add(a, b):\n    return a + b\n```\nUsage:\n```python\nprint(add(1, 2))\n```",
            "def add(a, b):\n    return a + b",
        ),
        # A later corrected definition wins over an earlier one.
        (
            "```python\ndef add(a, b):\n    return a - b\n```\nOops:\n```python\ndef add(a, b):\n    return a + b\n```",
            "def add(a, b):\n    return a + b",
        ),
        # Code inside the thinking block is not the answer.
        ("<think>```python\ndef add(a, b): return 0\n```</think>\n```python\ndef add(a, b):\n    return a + b\n```",
         "def add(a, b):\n    return a + b"),
        # A block cut off at the token limit is taken as far as it goes.
        ("```python\ndef add(a, b):\n    return a + b", "def add(a, b):\n    return a + b"),
        # No fence at all, but the function is there.
        ("def add(a, b):\n    return a + b\n", "def add(a, b):\n    return a + b"),
    ],
)
def test_the_code_is_found_in_common_answer_formats(response: str, code: str) -> None:
    assert extract_code(response, "add") == code


@pytest.mark.parametrize("response", ["", "I cannot solve this.", "<think>```python\ndef add(): pass\n```</think>"])
def test_no_code_is_extracted_when_there_is_none(response: str) -> None:
    assert extract_code(response, "add") is None


def test_the_program_puts_the_solution_after_the_prompt_and_runs_the_tests_against_it(test_split: Path) -> None:
    sandbox = RecordingSandbox()
    [problem] = load_problems(test_split, [0], sandbox)

    assert problem.score("```python\ndef add(a, b):\n    return a + b\n```") == ("passed", True)

    [program] = sandbox.programs
    assert program.startswith(ROWS[0]["prompt"])  # keeps the prompt's imports and helpers
    assert program.index("return a + b") < program.index("def check(candidate)") < program.index("check(add)")


def test_a_solution_that_exits_before_the_tests_run_fails(test_split: Path) -> None:
    # e.g. sys.exit(0) at module level: exit code 0, but check() never ran.
    [problem] = load_problems(test_split, [0], RecordingSandbox(reaches_the_end=False))
    assert problem.score("```python\nimport sys\ndef add(a, b):\n    return 0\nsys.exit(0)\n```") == (
        "failed: exited before the tests finished",
        False,
    )


def test_every_program_gets_its_own_end_marker(test_split: Path) -> None:
    sandbox = RecordingSandbox()
    [problem] = load_problems(test_split, [0], sandbox)
    problem.score("```python\ndef add(a, b):\n    return a + b\n```")
    problem.score("```python\ndef add(a, b):\n    return a + b\n```")
    first, second = (p.rstrip().rsplit("\n", 1)[1] for p in sandbox.programs)
    assert first != second


def test_a_failing_solution_scores_wrong_with_the_error_as_its_extracted_answer(test_split: Path) -> None:
    sandbox = RecordingSandbox(Verdict("failed", "Traceback ...\nAssertionError\n"))
    [problem] = load_problems(test_split, [0], sandbox)
    assert problem.score("```python\ndef add(a, b):\n    return a - b\n```") == ("failed: AssertionError", False)


def test_a_hanging_solution_scores_wrong(test_split: Path) -> None:
    [problem] = load_problems(test_split, [0], RecordingSandbox(Verdict("timeout")))
    assert problem.score("```python\ndef add(a, b):\n    while True: pass\n```") == ("timeout", False)


def test_a_response_without_code_is_unparseable_and_never_reaches_the_sandbox(test_split: Path) -> None:
    sandbox = RecordingSandbox()
    [problem] = load_problems(test_split, [0], sandbox)
    assert problem.score("I don't know.") == (None, False)
    assert sandbox.programs == []


def test_out_of_range_index_is_a_clear_error(test_split: Path) -> None:
    with pytest.raises(IndexError, match="index 2.*2 problems"):
        load_problems(test_split, [2], RecordingSandbox())


def test_the_release_becomes_a_split_in_task_order(tmp_path: Path) -> None:
    archive = tmp_path / "HumanEvalPlus-OriginFmt.jsonl.gz"
    with gzip.open(archive, "wt", encoding="utf-8") as file:
        for row in reversed(ROWS):
            file.write(json.dumps(row) + "\n")

    split = convert_release(archive, tmp_path / "humaneval-python" / "test.jsonl")

    problems = load_problems(split, range(count_problems(split)), RecordingSandbox())
    assert [p.task_id for p in problems] == ["HumanEval/0", "HumanEval/1"]


def _release(path: Path, rows: list[dict[str, str]]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    return path


def test_the_release_s_broken_find_zero_test_is_repaired(tmp_path: Path) -> None:
    # v0.1.10 passes the candidate's root as the coefficients, so no solution could pass.
    broken = {
        "task_id": "HumanEval/32",
        "prompt": "def find_zero(xs: list):\n",
        "entry_point": "find_zero",
        "test": "def check(candidate):\n    for inp in inputs:\n        assert _poly(*candidate(*inp), inp) <= 0.0001\n",
    }
    split = convert_release(_release(tmp_path / "r.jsonl.gz", [broken]), tmp_path / "test.jsonl")

    [problem] = load_problems(split, [0], RecordingSandbox())
    assert "_poly(*candidate(*inp), inp)" not in problem.test
    assert "abs(_poly(*inp, out)) <= 0.0001" in problem.test


def test_a_release_whose_find_zero_test_changed_is_refused(tmp_path: Path) -> None:
    changed = {"task_id": "HumanEval/32", "prompt": "", "entry_point": "find_zero", "test": "def check(c): pass"}
    with pytest.raises(ValueError, match="HumanEval/32"):
        convert_release(_release(tmp_path / "r.jsonl.gz", [changed]), tmp_path / "test.jsonl")
