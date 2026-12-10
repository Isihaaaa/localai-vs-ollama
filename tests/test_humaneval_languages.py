"""HumanEval in Kotlin, C# and TypeScript (#7): the same Benchmark as HumanEval+ (Python), other languages.

The model's code is found in its answer, put together with the problem's tests into
one program in that language, and run in the language's sandbox. These tests use a
recording sandbox; ``test_humaneval_sandboxes.py`` runs the real toolchains.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from harness.humaneval import (
    CSHARP,
    KOTLIN,
    LANGUAGES,
    PYTHON,
    TYPESCRIPT,
    Language,
    Problem,
    convert_kotlin,
    convert_multipl_e,
    count_problems,
    extract_code,
    load_problems,
    write_split,
)
from harness.sandbox import Verdict

MARKER = re.compile(r"harness-tests-passed-[0-9a-f]+")


class RecordingSandbox:
    """Remembers the programs it was given; a passing one prints its end marker, as a real one would."""

    def __init__(self, verdict: Verdict = Verdict("passed"), reaches_the_end: bool = True) -> None:
        self.verdict = verdict
        self.reaches_the_end = reaches_the_end
        self.programs: list[str] = []

    def run(self, program: str) -> Verdict:
        self.programs.append(program)
        if self.verdict.passed and self.reaches_the_end:
            [marker] = MARKER.findall(program)
            return Verdict("passed", output=f"{marker}\n")
        return self.verdict


KOTLIN_ROW: dict[str, Any] = {
    "task_id": "HumanEval_kotlin/53",
    "prompt": "/**\n * Add two numbers x and y\n */\nfun add(x: Int, y: Int): Int {\n",
    "entry_point": "add",
    "test": (
        "fun main() {\n    var x0: Int = add(1, 2)\n    if (x0 != 3) {\n"
        '        throw Exception("Exception -- test case 0 did not pass. x0 = " + x0)\n    }\n}\n\n'
    ),
    "description": "",
    "language": "kotlin",
    "canonical_solution": ["fun add(x: Int, y: Int): Int {", "    return x + y", "}"],
}

CSHARP_ROW: dict[str, Any] = {
    "name": "HumanEval_53_add",
    "language": "cs",
    "prompt": (
        "using System;\nusing System.Diagnostics;\nusing System.Linq;\nclass Problem {\n"
        "    // Add two numbers x and y\n    public static long Add(long x, long y) {\n"
    ),
    "tests": (
        "    }\n    public static void Main(string[] args) {\n"
        "    Debug.Assert(Add((0L), (1L)) == (1L));\n    }\n\n}\n"
    ),
}

TYPESCRIPT_ROW: dict[str, Any] = {
    "name": "HumanEval_53_add",
    "language": "ts",
    "prompt": "//Add two numbers x and y\nfunction add(x: number, y: number): number {\n",
    "tests": (
        "declare var require: any;\nconst assert = require('node:assert');\n\n\nfunction test() {\n"
        "  let candidate = add;\n  assert.deepEqual(candidate(0, 1),1);\n}\n\ntest();"
    ),
}


def _problem(language: Language, row: dict[str, Any], sandbox: RecordingSandbox, tmp_path: Path) -> Problem:
    if language is KOTLIN:
        rows = convert_kotlin([row])
    else:
        rows = convert_multipl_e([row], language)
    split = write_split(rows, tmp_path / language.name / "test.jsonl")
    [problem] = load_problems(split, [0], sandbox, language)
    return problem


@pytest.fixture
def sandbox() -> RecordingSandbox:
    return RecordingSandbox()


# --- The Benchmarks ---------------------------------------------------------------


def test_every_language_is_its_own_benchmark_next_to_python() -> None:
    assert [language.benchmark for language in LANGUAGES] == [
        "humaneval-python",
        "humaneval-kotlin",
        "humaneval-csharp",
        "humaneval-typescript",
    ]
    assert PYTHON.benchmark == "humaneval-python"


def test_every_language_has_its_own_pinned_sandbox_image() -> None:
    images = [language.image for language in LANGUAGES]
    assert len(set(images)) == len(images)
    assert all(re.fullmatch(r"localai-vs-ollama/humaneval-[a-z]+:\d+", image) for image in images)
    for language in LANGUAGES:
        dockerfile = (Path(__file__).parents[1] / "docker" / language.docker_dir / "Dockerfile").read_text("utf-8")
        assert re.search(r"^FROM \S+:\S+@sha256:[0-9a-f]{64}$", dockerfile, re.MULTILINE), language.name


# --- Converting the published splits ----------------------------------------------


def test_kotlin_problems_keep_the_humaneval_number_in_task_order(tmp_path: Path) -> None:
    second = {**KOTLIN_ROW, "task_id": "HumanEval_kotlin/2"}
    split = write_split(convert_kotlin([KOTLIN_ROW, second]), tmp_path / "test.jsonl")

    problems = load_problems(split, range(count_problems(split)), RecordingSandbox(), KOTLIN)

    # JetBrains left out HumanEval/32, /38 and /50 and numbered the rest on: its 53 is HumanEval/56.
    assert [p.task_id for p in problems] == ["HumanEval/2", "HumanEval/56"]
    assert problems[1].entry_point == "add"
    assert problems[1].language is KOTLIN


def test_multipl_e_problems_get_their_entry_point_from_the_signature(tmp_path: Path) -> None:
    [csharp] = convert_multipl_e([CSHARP_ROW], CSHARP)
    [typescript] = convert_multipl_e([TYPESCRIPT_ROW], TYPESCRIPT)

    assert (csharp["task_id"], csharp["entry_point"]) == ("HumanEval/53", "Add")
    assert (typescript["task_id"], typescript["entry_point"]) == ("HumanEval/53", "add")


def test_multipl_e_problems_are_ordered_by_humaneval_number() -> None:
    later = {**TYPESCRIPT_ROW, "name": "HumanEval_120_maximum"}
    earlier = {**TYPESCRIPT_ROW, "name": "HumanEval_9_rolling_max"}
    assert [r["task_id"] for r in convert_multipl_e([later, earlier], TYPESCRIPT)] == ["HumanEval/9", "HumanEval/120"]


def test_a_csharp_test_keeps_only_its_main_method() -> None:
    [row] = convert_multipl_e([CSHARP_ROW], CSHARP)
    assert row["test"].strip().startswith("public static void Main(string[] args) {")
    assert row["test"].strip().endswith("}")
    assert row["test"].count("}") == 1


@pytest.mark.parametrize(
    ("language", "row"),
    [
        (CSHARP, {**CSHARP_ROW, "tests": "public static void Main(string[] args) { }\n"}),
        (TYPESCRIPT, {**TYPESCRIPT_ROW, "prompt": "// no function here\n"}),
    ],
)
def test_a_split_whose_shape_changed_is_refused(language: Language, row: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="HumanEval_53"):
        convert_multipl_e([row], language)


@pytest.mark.parametrize(("kotlin", "humaneval"), [(0, 0), (31, 31), (32, 33), (37, 39), (38, 40), (47, 49), (48, 51), (50, 53), (160, 163)])
def test_kotlin_s_renumbered_problems_get_their_humaneval_number_back(kotlin: int, humaneval: int) -> None:
    [row] = convert_kotlin([{**KOTLIN_ROW, "task_id": f"HumanEval_kotlin/{kotlin}"}])
    assert row["task_id"] == f"HumanEval/{humaneval}"


def test_a_csharp_prompt_without_the_problem_class_is_refused() -> None:
    with pytest.raises(ValueError, match="HumanEval_53"):
        convert_multipl_e([{**CSHARP_ROW, "prompt": CSHARP_ROW["prompt"].replace("class Problem", "class Solution")}], CSHARP)


def test_a_kotlin_split_whose_shape_changed_is_refused() -> None:
    with pytest.raises(ValueError, match="HumanEval_kotlin/53"):
        convert_kotlin([{**KOTLIN_ROW, "test": "class Tests { }"}])


# --- Prompts ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "row", "fence"),
    [(KOTLIN, KOTLIN_ROW, "```kotlin"), (CSHARP, CSHARP_ROW, "```csharp"), (TYPESCRIPT, TYPESCRIPT_ROW, "```typescript")],
)
def test_the_prompt_shows_the_problem_and_asks_for_one_code_block_in_its_language(
    language: Language, row: dict[str, Any], fence: str, sandbox: RecordingSandbox, tmp_path: Path
) -> None:
    problem = _problem(language, row, sandbox, tmp_path)
    prompt = problem.prompt()
    assert row["prompt"] in prompt
    assert fence in prompt
    assert language.title.split()[-1].strip("()") in prompt


# --- Finding the code -------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "response", "code"),
    [
        (KOTLIN, "```kotlin\nfun add(x: Int, y: Int): Int = x + y\n```", "fun add(x: Int, y: Int): Int = x + y"),
        (KOTLIN, "```kt\nfun <T> add(x: Int, y: Int): Int = x + y\n```", "fun <T> add(x: Int, y: Int): Int = x + y"),
        # The defining block wins over a usage example after it.
        (KOTLIN, "```kotlin\nfun add(x: Int, y: Int) = x + y\n```\n```kotlin\nprintln(add(1, 2))\n```",
         "fun add(x: Int, y: Int) = x + y"),
        (CSHARP, "```csharp\nclass Problem {\n    public static long Add(long x, long y) { return x + y; }\n}\n```",
         "class Problem {\n    public static long Add(long x, long y) { return x + y; }\n}"),
        (CSHARP, "```c#\npublic static long Add(long x, long y) => x + y;\n```", "public static long Add(long x, long y) => x + y;"),
        (CSHARP, "```cs\nstatic long Add(long x, long y) => x + y;\n```\n```cs\nConsole.WriteLine(Add(1, 2));\n```",
         "static long Add(long x, long y) => x + y;"),
        (TYPESCRIPT, "```typescript\nfunction add(x: number, y: number): number { return x + y; }\n```",
         "function add(x: number, y: number): number { return x + y; }"),
        (TYPESCRIPT, "```ts\nconst add = (x: number, y: number): number => x + y;\n```",
         "const add = (x: number, y: number): number => x + y;"),
        # Python code in a TypeScript answer is not the TypeScript answer.
        (TYPESCRIPT, "```python\ndef add(x, y): return x + y\n```\n```ts\nfunction add(x: number, y: number) { return x + y; }\n```",
         "function add(x: number, y: number) { return x + y; }"),
    ],
)
def test_the_code_is_found_in_the_language_s_code_blocks(language: Language, response: str, code: str) -> None:
    assert extract_code(response, "Add" if language is CSHARP else "add", language) == code


def test_a_code_block_in_another_language_only_is_no_answer() -> None:
    assert extract_code("```python\ndef add(x, y): return x + y\n```", "add", KOTLIN) is None


# --- Putting the program together -------------------------------------------------


def test_a_kotlin_program_is_the_solution_then_the_tests_then_the_marker(
    sandbox: RecordingSandbox, tmp_path: Path
) -> None:
    problem = _problem(KOTLIN, KOTLIN_ROW, sandbox, tmp_path)

    assert problem.score("```kotlin\nfun add(x: Int, y: Int): Int {\n    return x + y\n}\n```") == ("passed", True)

    [program] = sandbox.programs
    assert program.startswith("fun add(x: Int, y: Int): Int {")
    assert program.index("return x + y") < program.index("fun main()") < program.index("println(\"harness-tests-passed-")
    # The marker is printed inside main, after the last test.
    assert program.rstrip().endswith("}")
    assert program.index("test case 0") < program.index("harness-tests-passed-")


def test_a_kotlin_body_alone_continues_the_signature_and_is_closed(sandbox: RecordingSandbox, tmp_path: Path) -> None:
    problem = _problem(KOTLIN, KOTLIN_ROW, sandbox, tmp_path)

    problem.score("```kotlin\n    return x + y\n```")

    [program] = sandbox.programs
    solution = program.split("fun main()")[0]
    assert solution.startswith(KOTLIN_ROW["prompt"])
    assert solution.count("{") == solution.count("}")


def test_a_csharp_program_puts_the_tests_main_in_the_same_partial_class(
    sandbox: RecordingSandbox, tmp_path: Path
) -> None:
    problem = _problem(CSHARP, CSHARP_ROW, sandbox, tmp_path)
    answer = (
        "```csharp\nusing System.Collections.Generic;\n\npublic class Problem {\n"
        "    public static long Add(long x, long y) {\n        return x + y;\n    }\n}\n```"
    )

    assert problem.score(answer) == ("passed", True)

    [program] = sandbox.programs
    # The problem's usings, then the answer's own, before any class.
    assert program.index("using System.Diagnostics;") < program.index("using System.Collections.Generic;")
    assert program.index("using System.Collections.Generic;") < program.index("class Problem")
    assert "public partial class Problem {" in program
    assert program.count("partial class Problem") == 2
    assert program.index("Debug.Assert") < program.index("System.Console.WriteLine(\"harness-tests-passed-")


def test_a_csharp_method_without_its_class_is_put_in_the_class(sandbox: RecordingSandbox, tmp_path: Path) -> None:
    problem = _problem(CSHARP, CSHARP_ROW, sandbox, tmp_path)

    problem.score("```csharp\npublic static long Add(long x, long y) => x + y;\n```")

    [program] = sandbox.programs
    assert re.search(r"partial class Problem \{\s*public static long Add", program)
    assert program.count("{") == program.count("}")


def test_a_csharp_body_alone_continues_the_signature_and_is_closed(sandbox: RecordingSandbox, tmp_path: Path) -> None:
    problem = _problem(CSHARP, CSHARP_ROW, sandbox, tmp_path)

    problem.score("```csharp\n        return x + y;\n```")

    [program] = sandbox.programs
    assert "public static long Add(long x, long y) {\n        return x + y;" in program
    assert program.count("{") == program.count("}")
    assert program.count("partial class Problem") == 2


def test_a_typescript_program_is_the_solution_then_the_tests_then_the_marker(
    sandbox: RecordingSandbox, tmp_path: Path
) -> None:
    problem = _problem(TYPESCRIPT, TYPESCRIPT_ROW, sandbox, tmp_path)

    assert problem.score("```typescript\nfunction add(x: number, y: number): number {\n  return x + y;\n}\n```") == (
        "passed",
        True,
    )

    [program] = sandbox.programs
    assert program.startswith("function add(")
    assert program.index("return x + y") < program.index("test();") < program.index("console.log(\"harness-tests-passed-")


@pytest.mark.parametrize(
    ("language", "row", "answer"),
    [
        (KOTLIN, KOTLIN_ROW, "```kotlin\nfun add(x: Int, y: Int): Int = x + y\n```"),
        (CSHARP, CSHARP_ROW, "```csharp\npublic static long Add(long x, long y) => x + y;\n```"),
        (TYPESCRIPT, TYPESCRIPT_ROW, "```typescript\nfunction add(x: number, y: number) { return x + y; }\n```"),
    ],
)
def test_a_program_that_ends_without_its_marker_does_not_pass(
    language: Language, row: dict[str, Any], answer: str, tmp_path: Path
) -> None:
    # e.g. exitProcess(0) / Environment.Exit(0) / process.exit(0) before the tests: exit 0, nothing tested.
    problem = _problem(language, row, RecordingSandbox(reaches_the_end=False), tmp_path)
    assert problem.score(answer) == ("failed: exited before the tests finished", False)


def test_a_failing_test_scores_wrong_with_the_error_as_its_extracted_answer(tmp_path: Path) -> None:
    detail = 'Exception in thread "main" java.lang.Exception: test case 0 did not pass\n\tat SolutionKt.main(solution.kt)\n'
    problem = _problem(KOTLIN, KOTLIN_ROW, RecordingSandbox(Verdict("failed", detail)), tmp_path)
    assert problem.score("```kotlin\nfun add(x: Int, y: Int): Int = x - y\n```") == (
        'failed: Exception in thread "main" java.lang.Exception: test case 0 did not pass',
        False,
    )


def test_written_splits_are_json_lines(tmp_path: Path) -> None:
    split = write_split(convert_kotlin([KOTLIN_ROW]), tmp_path / "test.jsonl")
    [line] = split.read_text(encoding="utf-8").splitlines()
    assert json.loads(line)["task_id"] == "HumanEval/56"


@pytest.mark.parametrize(
    ("detail", "label"),
    [
        ("Traceback (most recent call last):\n  File \"<stdin>\", line 3\n    assert x\nAssertionError\n", "failed: AssertionError"),
        ("Process terminated.\nAssertion failed.\n1==2\n   at Problem.Main(String[] a)\ntimeout: the monitored command dumped core\n",
         "failed: Assertion failed."),
        ("solution.kt:1:25: error: initializer type mismatch.\nfun main() { val x: Int = \"s\" }\n                        ^\n",
         "failed: solution.kt:1:25: error: initializer type mismatch."),
        ("node:assert:152\n  throw new AssertionError(obj);\n  ^\n\nAssertionError [ERR_ASSERTION]: Expected values\n"
         "    at test (/tmp/solution.js:3:8)\n  code: 'ERR_ASSERTION',\n}\n\nNode.js v24.24.0\n",
         "failed: AssertionError [ERR_ASSERTION]: Expected values"),
        ("just one line\n", "failed: just one line"),
    ],
)
def test_a_failure_is_labelled_with_its_error_line_rather_than_a_stack_frame(detail: str, label: str) -> None:
    assert Verdict("failed", detail).label() == label


# --- Repairing MultiPL-E's C# tests -----------------------------------------------


def test_csharp_tests_compare_collections_by_their_elements_not_by_reference() -> None:
    # List<T>.Equals is reference equality: as published, no list-returning problem could pass.
    row = {
        **CSHARP_ROW,
        "tests": (
            "    }\n    public static void Main(string[] args) {\n"
            '    Debug.Assert(Split(("a (b) \\")")).Equals((new List<string>(new string[]{(string)"(", (string)")"}))));\n'
            "    Debug.Assert(Add((0L), (1L)) == (1L));\n    }\n\n}\n"
        ),
    }
    [converted] = convert_multipl_e([row], CSHARP)

    assert (
        'Debug.Assert(HarnessEquality.Same(Split(("a (b) \\")")), '
        '(new List<string>(new string[]{(string)"(", (string)")"}))));'
    ) in converted["test"]
    assert "Debug.Assert(Add((0L), (1L)) == (1L));" in converted["test"]
    assert ".Equals(" not in converted["test"]


def test_a_csharp_comparison_of_an_unexpected_shape_is_refused() -> None:
    row = {**CSHARP_ROW, "tests": CSHARP_ROW["tests"].replace("== (1L));", "== (1L)); var ok = x.Equals(y);")}
    with pytest.raises(ValueError, match="HumanEval_53"):
        convert_multipl_e([row], CSHARP)


def test_a_csharp_program_brings_the_element_wise_comparison(sandbox: RecordingSandbox, tmp_path: Path) -> None:
    problem = _problem(CSHARP, CSHARP_ROW, sandbox, tmp_path)
    problem.score("```csharp\npublic static long Add(long x, long y) => x + y;\n```")
    [program] = sandbox.programs
    assert "static class HarnessEquality" in program


def test_every_language_is_a_command_reporting_pass_at_1_with_its_sandbox() -> None:
    from harness.cli import BENCHMARKS

    for language in LANGUAGES:
        benchmark = BENCHMARKS[language.benchmark]
        assert benchmark.plan_settings() == {"metric": "pass@1", "sandbox": language.sandbox().describe()}
        assert benchmark.scoring_phase == "test execution"
        assert language.image in benchmark.plan_settings()["sandbox"]
