"""Kotlin, C# and TypeScript solutions compiled and run in their real sandboxes (#7).

Each language's tests are skipped where Docker or its image is missing; build one with
``docker build -t localai-vs-ollama/humaneval-kotlin:1 docker/humaneval-kotlin`` (or
``csharp``, ``typescript``). A Kotlin program takes about 8 s to compile.
"""

import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from harness.humaneval import (
    CSHARP,
    KOTLIN,
    TYPESCRIPT,
    Language,
    Problem,
    convert_kotlin,
    convert_multipl_e,
    load_problems,
    write_split,
)
from harness.sandbox import DockerSandbox


def _image_present(image: str) -> bool:
    try:
        done = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def _needs(language: Language) -> pytest.MarkDecorator:
    return pytest.mark.skipif(not _image_present(language.image), reason=f"Docker or the {language.image} image is missing")


def _problem(language: Language, rows: list[dict[str, str]], tmp_path: Path) -> Problem:
    split = write_split(rows, tmp_path / "test.jsonl")
    [problem] = load_problems(split, [0], language.sandbox(), language)
    return problem


KOTLIN_ROW: dict[str, Any] = {
    "task_id": "HumanEval_kotlin/9",
    "prompt": "/**\n * The running maximum of the numbers.\n */\nfun rollingMax(numbers: List<Any>): List<Any> {\n",
    "entry_point": "rollingMax",
    "test": (
        "fun main() {\n"
        "    var x0: List<Any> = rollingMax(mutableListOf(1, 3, 2))\n"
        "    var v0: List<Any> = mutableListOf(1, 3, 3)\n"
        '    if (x0 != v0) {\n        throw Exception("Exception -- test case 0 did not pass. x0 = " + x0)\n    }\n}\n'
    ),
}

CSHARP_ROW: dict[str, Any] = {
    "name": "HumanEval_9_rolling_max",
    "prompt": (
        "using System;\nusing System.Numerics;\nusing System.Diagnostics;\nusing System.Collections.Generic;\n"
        "using System.Linq;\nusing System.Text;\nusing System.Security.Cryptography;\nclass Problem {\n"
        "    // The running maximum of the numbers.\n    public static List<long> RollingMax(List<long> numbers) {\n"
    ),
    "tests": (
        "    }\n    public static void Main(string[] args) {\n"
        "    Debug.Assert(RollingMax((new List<long>(new long[]{(long)1L, (long)3L, (long)2L}))).Equals("
        "(new List<long>(new long[]{(long)1L, (long)3L, (long)3L}))));\n    }\n\n}\n"
    ),
}

TYPESCRIPT_ROW: dict[str, Any] = {
    "name": "HumanEval_9_rolling_max",
    "prompt": "//The running maximum of the numbers.\nfunction rolling_max(numbers: number[]): number[] {\n",
    "tests": (
        "declare var require: any;\nconst assert = require('node:assert');\n\n\nfunction test() {\n"
        "  let candidate = rolling_max;\n  assert.deepEqual(candidate([1, 3, 2]),[1, 3, 3]);\n}\n\ntest();"
    ),
}


@pytest.fixture
def kotlin(tmp_path: Path) -> Problem:
    return _problem(KOTLIN, convert_kotlin([KOTLIN_ROW]), tmp_path)


@pytest.fixture
def csharp(tmp_path: Path) -> Problem:
    return _problem(CSHARP, convert_multipl_e([CSHARP_ROW], CSHARP), tmp_path)


@pytest.fixture
def typescript(tmp_path: Path) -> Problem:
    return _problem(TYPESCRIPT, convert_multipl_e([TYPESCRIPT_ROW], TYPESCRIPT), tmp_path)


KOTLIN_SOLUTION = (
    "```kotlin\nfun rollingMax(numbers: List<Any>): List<Any> {\n"
    "    var best = Int.MIN_VALUE\n    return numbers.map { best = maxOf(best, it as Int); best }\n}\n```"
)


@_needs(KOTLIN)
def test_a_correct_kotlin_solution_passes_and_a_wrong_one_fails(kotlin: Problem) -> None:
    assert kotlin.score(KOTLIN_SOLUTION) == ("passed", True)
    label, correct = kotlin.score(KOTLIN_SOLUTION.replace("maxOf(best, it as Int)", "it as Int"))
    assert not correct
    assert label is not None and "test case 0 did not pass" in label


@_needs(KOTLIN)
def test_kotlin_code_that_does_not_compile_or_exits_early_fails(kotlin: Problem) -> None:
    label, correct = kotlin.score("```kotlin\nfun rollingMax(numbers: List<Any>): List<Any> = 42\n```")
    assert not correct
    assert label is not None and "error:" in label
    cheat = (
        "```kotlin\nfun rollingMax(numbers: List<Any>): List<Any> = kotlin.system.exitProcess(0)\n```"
    )
    assert kotlin.score(cheat) == ("failed: exited before the tests finished", False)


CSHARP_SOLUTION = (
    "```csharp\nusing System.Collections.Generic;\n\nclass Problem {\n"
    "    public static List<long> RollingMax(List<long> numbers) {\n"
    "        var result = new List<long>();\n        long best = long.MinValue;\n"
    "        foreach (var n in numbers) { best = Math.Max(best, n); result.Add(best); }\n"
    "        return result;\n    }\n}\n```"
)


@_needs(CSHARP)
def test_a_correct_csharp_solution_passes_even_when_it_returns_a_list(csharp: Problem) -> None:
    assert csharp.score(CSHARP_SOLUTION) == ("passed", True)


@_needs(CSHARP)
def test_a_wrong_csharp_solution_fails_its_assertion(csharp: Problem) -> None:
    assert csharp.score(CSHARP_SOLUTION.replace("Math.Max(best, n)", "n")) == ("failed: Assertion failed.", False)


@_needs(CSHARP)
def test_csharp_code_that_does_not_compile_or_exits_early_fails(csharp: Problem) -> None:
    label, correct = csharp.score("```csharp\npublic static List<long> RollingMax(List<long> numbers) => 42;\n```")
    assert not correct
    assert label is not None and "error CS" in label
    cheat = CSHARP_SOLUTION.replace("var result", "System.Environment.Exit(0);\n        var result")
    assert csharp.score(cheat) == ("failed: exited before the tests finished", False)


@_needs(CSHARP)
def test_a_csharp_solution_that_hangs_is_stopped(tmp_path: Path) -> None:
    problem = _problem(CSHARP, convert_multipl_e([CSHARP_ROW], CSHARP), tmp_path)
    hanging = CSHARP_SOLUTION.replace("var result", "while (true) { }\n        var result")
    fast = replace(problem, sandbox=DockerSandbox(CSHARP.image, time_limit_seconds=3, command=CSHARP.command))
    assert fast.score(hanging) == ("timeout", False)


TYPESCRIPT_SOLUTION = (
    "```typescript\nfunction rolling_max(numbers: number[]): number[] {\n"
    "  let best = -Infinity;\n  return numbers.map((n) => (best = Math.max(best, n)));\n}\n```"
)


@_needs(TYPESCRIPT)
def test_a_correct_typescript_solution_passes_and_a_wrong_one_fails(typescript: Problem) -> None:
    assert typescript.score(TYPESCRIPT_SOLUTION) == ("passed", True)
    label, correct = typescript.score(TYPESCRIPT_SOLUTION.replace("Math.max(best, n)", "n"))
    assert not correct
    assert label is not None and label.startswith("failed: AssertionError")


@_needs(TYPESCRIPT)
def test_typescript_with_a_type_error_fails_like_multipl_e(typescript: Problem) -> None:
    label, correct = typescript.score(TYPESCRIPT_SOLUTION.replace("number[] {", "string {"))
    assert not correct
    assert label is not None and "error TS" in label


@_needs(TYPESCRIPT)
def test_typescript_that_exits_early_fails(typescript: Problem) -> None:
    cheat = TYPESCRIPT_SOLUTION.replace("let best", "(globalThis as any).process.exit(0);\n  let best")
    assert typescript.score(cheat) == ("failed: exited before the tests finished", False)
