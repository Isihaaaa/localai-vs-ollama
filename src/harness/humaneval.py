"""HumanEval in Python, Kotlin, C# and TypeScript (#6, #7).

The model completes a function; its code is put together with the problem's
tests into one program in that language and run in the language's sandbox
(``sandbox.py``). The problem counts as solved only if the program compiles and
every test passes. With one answer per problem, accuracy is pass@1. Scoring
stays generative (ADR-0001): the code is taken from the visible answer text.

Each language is its own Benchmark (``humaneval-python``, ``humaneval-kotlin``,
``humaneval-csharp``, ``humaneval-typescript``) with its own published split:

- Python: EvalPlus's HumanEval+ release in the original HumanEval format, whose
  ``test`` holds a ``check(candidate)`` function with the base and the extra inputs.
- Kotlin: JetBrains's ``Kotlin_HumanEval`` (161 problems), whose test is a ``main``.
- C# and TypeScript: MultiPL-E's translations (158 and 159 problems): MultiPL-E
  could not translate the tests of a few problems, which it leaves out.

Every split is converted to the same JSON-lines shape (``task_id`` ``HumanEval/N``,
``prompt``, ``entry_point``, ``test``), ordered by HumanEval number; a problem's
index is its position there, which is its HumanEval number only where no problem
is left out (Python, Kotlin).
"""

import gzip
import hashlib
import io
import json
import re
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from harness.answers import visible_text
from harness.sandbox import IMAGE as PYTHON_IMAGE
from harness.sandbox import PYTHON as PYTHON_COMMAND
from harness.sandbox import DEFAULT_TIME_LIMIT_SECONDS, DockerSandbox, Sandbox

RELEASE_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus-OriginFmt.jsonl.gz"
)
KOTLIN_URL = (
    "https://huggingface.co/datasets/JetBrains/Kotlin_HumanEval/resolve/"
    "6c72744cdf05ba9eebbfb7b449d80354e530445c/data/train-00000-of-00001.parquet"
)
KOTLIN_SHA256 = "54c2765720acf0887c603f1eb1c08382cb7eba0c39a7a37be8e3b982aaddbc7b"
MULTIPL_E_URL = (
    "https://huggingface.co/datasets/nuprl/MultiPL-E/resolve/"
    "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2/humaneval-{language}/test-00000-of-00001.parquet"
)
MULTIPL_E_SHA256 = {
    "cs": "cfbfb0bf7d899a3f01f7a130274abf85c46cad678305a98143310abaf2759c54",
    "ts": "b9090cc4e5a0c06e671811f63d7c35737f8393f1b9d44685472d5a7b1877d136",
}

_REPAIRS = {
    # find_zero: the release's check passes the candidate's root as the coefficients
    # and the coefficients as the point, so every solution, the canonical one too,
    # fails. Swapped back, |poly(root)| <= 1e-4 still cannot hold in double precision
    # for EvalPlus's extreme inputs (coefficients up to ~2e9): even the canonical
    # solution and an exact bisection miss it there. So the candidate still runs on
    # every input (a crash or hang fails it), but the root is checked only where the
    # coefficients are within the original HumanEval's range, |c| <= 10 (293 of 886).
    "HumanEval/32": (
        "assert _poly(*candidate(*inp), inp) <= 0.0001",
        "out = candidate(*inp); assert max(map(abs, inp[0])) > 10 or abs(_poly(*inp, out)) <= 0.0001",
    ),
}
"""Known defects in the HumanEval+ release's tests: task id to (broken text, repaired text)."""

_FENCE = re.compile(r"^[ \t]*```([\w+#-]*)[^\n]*\n(.*?)(?:\n[ \t]*```|\Z)", re.DOTALL | re.MULTILINE)


@dataclass(frozen=True)
class Language:
    """One language HumanEval is asked in: how it is prompted, its code found, and its program built and run."""

    name: str
    title: str
    """The Benchmark's title, e.g. ``HumanEval (Kotlin)``."""
    fence_tags: frozenset[str]
    """Code block tags that mark code in this language; an untagged block counts too."""
    definition: str
    """Pattern of a definition of the entry point, with ``{name}`` for its name."""
    instruction: str
    """The prompt, with ``{prompt}`` for the problem's own prompt."""
    assemble: "Callable[[Problem, str, str], str]"
    """The program for a solution: (problem, code, marker) to source text that prints the marker last."""
    ensure_split: Callable[[Path], Path]
    """Downloads and converts the published split to the path, unless it is already there."""
    image: str
    """The sandbox image; bump its tag whenever its Dockerfile changes, so every machine rebuilds it."""
    docker_dir: str
    """The image's build context under ``docker/``."""
    command: tuple[str, ...]
    """What runs the program from stdin in the image: compiles it if need be, then runs it."""
    time_limit_seconds: float
    """Per program, compiling and all its tests together."""

    @property
    def benchmark(self) -> str:
        return f"humaneval-{self.name}"

    def defines(self, code: str, entry_point: str) -> bool:
        return re.search(self.definition.format(name=re.escape(entry_point)), code) is not None

    def sandbox(self) -> DockerSandbox:
        return DockerSandbox(self.image, self.time_limit_seconds, command=self.command)


@dataclass(frozen=True)
class Problem:
    index: int
    task_id: str
    """``HumanEval/N``, N the problem's number in the original HumanEval."""
    signature: str
    """The problem's own prompt: what precedes the function body (imports, the signature, its docs)."""
    entry_point: str
    test: str
    sandbox: Sandbox = field(compare=False, repr=False)
    language: Language = field(default_factory=lambda: PYTHON, compare=False, repr=False)

    @property
    def subject(self) -> None:
        """HumanEval has no subjects."""
        return None

    def prompt(self) -> str:
        return self.language.instruction.format(prompt=self.signature)

    def program(self, code: str, marker: str) -> str:
        """The solution and the problem's tests as one program, which prints ``marker`` last, once every test passed."""
        return self.language.assemble(self, code, marker)

    def score(self, content: str) -> tuple[str | None, bool]:
        """The sandbox's verdict as the extracted answer (None: no code), and whether every test passed.

        Exit status 0 is not enough: code that exits early (``sys.exit(0)``,
        ``exitProcess(0)``, ``Environment.Exit(0)``, ``process.exit(0)``) before
        the tests would pass. Only a program that printed its marker, which is new
        for every run and so unknown to the model, ran all its tests.
        """
        code = extract_code(content, self.entry_point, self.language)
        if code is None:
            return None, False
        marker = f"harness-tests-passed-{uuid.uuid4().hex}"
        verdict = self.sandbox.run(self.program(code, marker))
        if verdict.passed and not verdict.output.rstrip().endswith(marker):
            return "failed: exited before the tests finished", False
        return verdict.label(), verdict.passed


def extract_code(response: str, entry_point: str, language: "Language | None" = None) -> str | None:
    """The solution code in the visible answer, or None if there is none.

    Takes the last code block in the language (or untagged) that defines
    ``entry_point`` (a later correction wins over an earlier try, and a usage
    example after it does not count), else the last such block. A block cut off
    at the token limit counts as far as it goes. Without any such block, the
    whole answer is the code if it defines ``entry_point``. Code inside the
    thinking is never considered.
    """
    language = language or PYTHON
    visible = visible_text(response)
    blocks = [m.group(2) for m in _FENCE.finditer(visible) if m.group(1).lower() in language.fence_tags]
    blocks = [b.strip("\n").rstrip() for b in blocks if b.strip()]
    defining = [b for b in blocks if language.defines(b, entry_point)]
    if defining:
        return defining[-1]
    if blocks:
        return blocks[-1]
    if language.defines(visible, entry_point):
        return visible.strip()
    return None


# --- Programs, one per language ------------------------------------------------------


def _python_program(problem: Problem, code: str, marker: str) -> str:
    """The solution after the problem's prompt (its imports and helpers), then its ``check``."""
    if problem.language.defines(code, problem.entry_point):
        solution = f"{problem.signature}\n\n{code}\n"
    else:  # only the body, continuing the prompt's signature
        solution = f"{problem.signature}{code}\n"
    return f"{solution}\n\n{problem.test}\n\ncheck({problem.entry_point})\nprint('{marker}')\n"


def _kotlin_program(problem: Problem, code: str, marker: str) -> str:
    """The solution, then the problem's ``main`` with its tests, which prints the marker after them."""
    solution = _whole_function(problem, code)
    return f"{solution}\n\n{_before_last_brace(problem.test, f'println("{marker}")')}\n"


def _typescript_program(problem: Problem, code: str, marker: str) -> str:
    """The solution, then the problem's tests, then the marker."""
    solution = _whole_function(problem, code)
    return f"{solution}\n\n{problem.test.rstrip()}\nconsole.log(\"{marker}\");\n"


_CSHARP_CLASS = "class Problem"
_CSHARP_USING = re.compile(r"^(?:global\s+)?using\s+(?:static\s+)?[\w.]+(?:\s*=\s*[\w.<>, ]+)?\s*;[ \t]*\n?", re.MULTILINE)


def _csharp_program(problem: Problem, code: str, marker: str) -> str:
    """The problem's and the answer's ``using`` directives, the answer's class, and the tests' ``Main``.

    The tests call the method unqualified from ``Main``, as a member of the same
    class: ``Main`` goes into a second part of ``partial class Problem``. An
    answer with the whole class becomes the first part; a method alone is put
    into one, and a body alone continues the prompt's signature.
    """
    header, opening = problem.signature.split(_CSHARP_CLASS, 1)
    usings = "".join(m.group(0).strip() + "\n" for m in _CSHARP_USING.finditer(code))
    code = _CSHARP_USING.sub("", code).strip("\n")
    if not problem.language.defines(code, problem.entry_point):
        code = _closed(_CSHARP_CLASS + opening + code)
    elif not re.search(r"\bclass\s+Problem\b", code):
        code = f"{_CSHARP_CLASS} {{\n{code}\n}}"
    code = re.sub(r"(?<!partial )\bclass\s+Problem\b", "partial class Problem", code, count=1)
    tests = _before_last_brace(problem.test, f'System.Console.WriteLine("{marker}");')
    return f"{header}{usings}\n{code}\n\npartial class Problem {{\n{tests}\n}}\n\n{_CSHARP_EQUALITY}"


_CSHARP_EQUALITY = """\
static class HarnessEquality {
    // The tests' comparison (see _structural_equals in humaneval.py): collections and tuples element by element.
    public static bool Same(object a, object b) {
        if (a is null || b is null) return a is null && b is null;
        if (a is string || b is string) return a.Equals(b);
        if (a is System.Collections.IDictionary da && b is System.Collections.IDictionary db) {
            if (da.Count != db.Count) return false;
            foreach (System.Collections.DictionaryEntry e in da) {
                if (!db.Contains(e.Key) || !Same(e.Value, db[e.Key])) return false;
            }
            return true;
        }
        if (a is System.Collections.IEnumerable ea && b is System.Collections.IEnumerable eb) {
            var ia = ea.GetEnumerator();
            var ib = eb.GetEnumerator();
            while (true) {
                bool ma = ia.MoveNext(), mb = ib.MoveNext();
                if (ma != mb) return false;
                if (!ma) return true;
                if (!Same(ia.Current, ib.Current)) return false;
            }
        }
        if (a is System.Runtime.CompilerServices.ITuple ta && b is System.Runtime.CompilerServices.ITuple tb) {
            if (ta.Length != tb.Length) return false;
            for (int i = 0; i < ta.Length; i++) {
                if (!Same(ta[i], tb[i])) return false;
            }
            return true;
        }
        return a.Equals(b);
    }
}
"""


def _whole_function(problem: Problem, code: str) -> str:
    """The answer if it defines the function, else its body after the prompt's signature, with the braces closed."""
    if problem.language.defines(code, problem.entry_point):
        return code
    return _closed(problem.signature + code)


def _closed(code: str) -> str:
    """The code with as many closing braces added as it leaves open (counted naively, strings included)."""
    return code.rstrip() + "\n}" * max(0, code.count("{") - code.count("}"))


def _before_last_brace(block: str, statement: str) -> str:
    """``statement`` as the last line inside a block that ends with ``}``, e.g. a ``main`` function."""
    body = block.rstrip()
    end = body.rfind("}")
    return f"{body[:end].rstrip()}\n    {statement}\n{body[end:]}"


# --- Splits ----------------------------------------------------------------------------


def load_problems(
    path: Path, indices: Iterable[int], sandbox: Sandbox, language: "Language | None" = None
) -> list[Problem]:
    language = language or PYTHON
    lines = _lines(path)
    problems = []
    for index in indices:
        if not 0 <= index < len(lines):
            raise IndexError(f"{language.title} index {index} is out of range: the file has {len(lines)} problems")
        row = json.loads(lines[index])
        problems.append(
            Problem(
                index=index,
                task_id=row["task_id"],
                signature=row["prompt"],
                entry_point=row["entry_point"],
                test=row["test"],
                sandbox=sandbox,
                language=language,
            )
        )
    return problems


def count_problems(path: Path) -> int:
    return len(_lines(path))


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def write_split(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Write converted rows to ``path`` as JSON lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _number(task: str) -> int:
    """The HumanEval number in ``HumanEval/12``, ``HumanEval_kotlin/12`` or ``HumanEval_12_name``."""
    found = re.match(r"HumanEval\w*?[/_](\d+)", task)
    if found is None:
        raise ValueError(f"{task} is not a HumanEval task id")
    return int(found.group(1))


def convert_release(archive: Path, path: Path) -> Path:
    """Write the gzipped HumanEval+ release to ``path`` as a JSON-lines split, ordered by task number.

    A problem's index is then its HumanEval number on every machine. Known
    defects in the tests are repaired (``_REPAIRS``); a release where one is no
    longer as expected is refused, so a repair is never applied blindly.
    """
    with gzip.open(archive, "rt", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    rows.sort(key=lambda row: _number(row["task_id"]))
    for row in rows:
        if row["task_id"] in _REPAIRS:
            broken, repaired = _REPAIRS[row["task_id"]]
            if row["test"].count(broken) != 1:
                raise ValueError(f"{row['task_id']}'s test is not the known broken one; check the repair in humaneval.py")
            row["test"] = row["test"].replace(broken, repaired)
    return write_split(rows, path)


_KOTLIN_LEFT_OUT = (32, 38, 50)
"""The HumanEval problems Kotlin_HumanEval does not have (find_zero, decode_cyclic, decode_shift)."""
_KOTLIN_NUMBERS = [n for n in range(164) if n not in _KOTLIN_LEFT_OUT]
"""Kotlin_HumanEval numbers its problems on over the gaps: its number N is HumanEval ``_KOTLIN_NUMBERS[N]``."""


def convert_kotlin(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    """JetBrains's Kotlin_HumanEval rows in the common shape, ordered by HumanEval number.

    Its task ids are renumbered past the three problems it leaves out, so
    ``HumanEval_kotlin/50`` is HumanEval/53 (``add``): the task id gets the
    HumanEval number back. A row whose test is not a ``main`` function is
    refused: the marker goes at its end.
    """
    converted = []
    for row in rows:
        test = row["test"].strip()
        if not (test.startswith("fun main()") and test.endswith("}")):
            raise ValueError(f"{row['task_id']}'s test is not a main function; check convert_kotlin in humaneval.py")
        converted.append(
            {
                "task_id": f"HumanEval/{_KOTLIN_NUMBERS[_number(row['task_id'])]}",
                "prompt": row["prompt"],
                "entry_point": row["entry_point"],
                "test": test + "\n",
            }
        )
    return sorted(converted, key=lambda r: _number(r["task_id"]))


_MULTIPL_E_SIGNATURE = {
    "cs": re.compile(r"\bstatic\s+[^;{}()=]*?\b(\w+)\s*\([^\n]*\{\s*\Z"),
    "ts": re.compile(r"^function\s+(\w+)\s*\([^\n]*\{\s*\Z", re.MULTILINE),
}


def convert_multipl_e(rows: Iterable[Mapping[str, Any]], language: "Language") -> list[dict[str, str]]:
    """MultiPL-E's rows for C# or TypeScript in the common shape, ordered by HumanEval number.

    The entry point is the function the prompt ends with. A C# test closes the
    prompt's method, adds ``Main`` and closes the class: only ``Main`` is kept,
    as the program puts it into the class itself. A row of another shape is refused.
    """
    dataset = _MULTIPL_E_DATASETS[language.name]
    converted = []
    for row in rows:
        signature = _MULTIPL_E_SIGNATURE[dataset].search(row["prompt"])
        test = row["tests"]
        if dataset == "cs":
            stripped = test.strip()
            shaped = stripped.startswith("}") and stripped.endswith("}") and "Main(" in test
            if signature is None or not shaped or row["prompt"].count(_CSHARP_CLASS + " {") != 1:
                signature = None
            else:
                test = _structural_equals(stripped[1:-1].strip("\n").rstrip() + "\n", row["name"])
        if signature is None:
            raise ValueError(f"{row['name']} is not in the expected MultiPL-E shape; check convert_multipl_e in humaneval.py")
        converted.append(
            {
                "task_id": f"HumanEval/{_number(row['name'])}",
                "prompt": row["prompt"],
                "entry_point": signature.group(1),
                "test": test,
            }
        )
    return sorted(converted, key=lambda r: _number(r["task_id"]))


_MULTIPL_E_DATASETS = {"csharp": "cs", "typescript": "ts"}
"""MultiPL-E's name for each language, as in its ``humaneval-cs`` dataset."""

_ASSERT = re.compile(r"^(\s*)Debug\.Assert\((.*)\);\s*$")
_EQUALS = ".Equals("


def _structural_equals(test: str, name: str) -> str:
    """MultiPL-E's C# test with ``actual.Equals(expected)`` turned into ``HarnessEquality.Same(actual, expected)``.

    As published, ``Equals`` compares a ``List`` or ``Dictionary`` by reference,
    so a problem that returns one fails even with a correct solution. ``Same``
    compares collections and tuples element by element and anything else with
    ``Equals``, as the Python original compares values. A line of another shape
    is refused, so the repair is never applied blindly.
    """
    lines = []
    for line in test.splitlines(keepends=True):
        if _EQUALS in line:
            found = _ASSERT.match(line)
            split = _top_level(found.group(2), _EQUALS) if found else None
            if found is None or split is None or not found.group(2).endswith(")"):
                raise ValueError(f"{name}'s test compares in an unexpected way; check _structural_equals in humaneval.py")
            condition = found.group(2)
            actual, expected = condition[:split], condition[split + len(_EQUALS) : -1]
            line = f"{found.group(1)}Debug.Assert(HarnessEquality.Same({actual}, {expected}));\n"
        lines.append(line)
    return "".join(lines)


def _top_level(code: str, needle: str) -> int | None:
    """Where ``needle`` first occurs in ``code`` outside brackets and string or character literals."""
    depth, i, quote = 0, 0, ""
    while i < len(code):
        char = code[i]
        if quote:
            if char == "\\":
                i += 1
            elif char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif depth == 0 and code.startswith(needle, i):
            return i
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        i += 1
    return None


def ensure_test_split(path: Path) -> Path:
    """Download the HumanEval+ release and keep it at ``path``, unless it is already there."""
    if not path.exists():
        archive = path.with_name("HumanEvalPlus-OriginFmt.jsonl.gz")
        archive.parent.mkdir(parents=True, exist_ok=True)
        response = httpx.get(RELEASE_URL, follow_redirects=True, timeout=300)
        response.raise_for_status()
        archive.write_bytes(response.content)
        partial = path.with_name(path.name + ".partial")
        convert_release(archive, partial).replace(path)
        archive.unlink()
    return path


def _parquet_rows(url: str, sha256: str) -> list[dict[str, Any]]:
    """The rows of a pinned Parquet file, refused if it is not the file it was pinned as."""
    import pyarrow.parquet  # type: ignore[import-untyped]

    response = httpx.get(url, follow_redirects=True, timeout=300)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != sha256:
        raise ValueError(f"{url} is not the pinned file (sha256 {sha256}); the split cannot be reproduced from it.")
    rows: list[dict[str, Any]] = pyarrow.parquet.read_table(io.BytesIO(response.content)).to_pylist()
    return rows


def _ensure(path: Path, rows: Callable[[], list[dict[str, str]]]) -> Path:
    if not path.exists():
        partial = path.with_name(path.name + ".partial")
        write_split(rows(), partial).replace(path)
    return path


def ensure_kotlin_split(path: Path) -> Path:
    """Download JetBrains's Kotlin_HumanEval at a pinned revision and keep it at ``path``."""
    return _ensure(path, lambda: convert_kotlin(_parquet_rows(KOTLIN_URL, KOTLIN_SHA256)))


def _ensure_multipl_e(language_name: str) -> Callable[[Path], Path]:
    dataset = _MULTIPL_E_DATASETS[language_name]

    def ensure(path: Path) -> Path:
        """Download MultiPL-E's translation at a pinned revision and keep it at ``path``."""
        url = MULTIPL_E_URL.format(language=dataset)
        return _ensure(path, lambda: convert_multipl_e(_parquet_rows(url, MULTIPL_E_SHA256[dataset]), LANGUAGE[language_name]))

    return ensure


# --- The languages ---------------------------------------------------------------------

_ANSWER_RULE = "in a single ```{tag} code block. Do not include {omit} or tests.\n\n```{tag}\n{{prompt}}```"

PYTHON: Language = Language(
    name="python",
    title="HumanEval+ (Python)",
    fence_tags=frozenset({"", "python", "py", "python3"}),
    definition=r"\bdef\s+{name}\s*\(",
    instruction=(
        "Complete the following Python function.\n"
        "Reply with the complete function, including the imports it needs, "
        "in a single ```python code block.\n\n"
        "```python\n{prompt}```"
    ),
    assemble=_python_program,
    ensure_split=ensure_test_split,
    image=PYTHON_IMAGE,
    docker_dir="humaneval-sandbox",
    command=PYTHON_COMMAND,
    time_limit_seconds=DEFAULT_TIME_LIMIT_SECONDS,
)
KOTLIN: Language = Language(
    name="kotlin",
    title="HumanEval (Kotlin)",
    fence_tags=frozenset({"", "kotlin", "kt", "kts"}),
    definition=r"\bfun\s+(?:<[^>]*>\s*)?{name}\s*\(",
    instruction="Complete the following Kotlin function.\nReply with the complete function, including the imports it needs, "
    + _ANSWER_RULE.format(tag="kotlin", omit="a main function"),
    assemble=_kotlin_program,
    ensure_split=ensure_kotlin_split,
    image="localai-vs-ollama/humaneval-kotlin:1",
    docker_dir="humaneval-kotlin",
    command=("run-solution",),
    # Compiling alone takes kotlinc about 8 s on the sandbox's one CPU.
    time_limit_seconds=60.0,
)
CSHARP: Language = Language(
    name="csharp",
    title="HumanEval (C#)",
    fence_tags=frozenset({"", "csharp", "cs", "c#"}),
    definition=r"\bstatic\b[^;{{}}()=]*?\b{name}\s*(?:<[^>]*>)?\s*\(",
    instruction="Complete the static method of the following C# class.\n"
    "Reply with the complete class Problem, including the using directives it needs, "
    + _ANSWER_RULE.format(tag="csharp", omit="a Main method"),
    assemble=_csharp_program,
    ensure_split=_ensure_multipl_e("csharp"),
    image="localai-vs-ollama/humaneval-csharp:1",
    docker_dir="humaneval-csharp",
    command=("run-solution",),
    time_limit_seconds=30.0,
)
TYPESCRIPT: Language = Language(
    name="typescript",
    title="HumanEval (TypeScript)",
    fence_tags=frozenset({"", "typescript", "ts"}),
    definition=r"\bfunction\s+{name}\s*(?:<[^>]*>)?\s*\(|\b(?:const|let|var)\s+{name}\b",
    instruction="Complete the following TypeScript function.\nReply with the complete function "
    + _ANSWER_RULE.format(tag="typescript", omit="calls of it"),
    assemble=_typescript_program,
    ensure_split=_ensure_multipl_e("typescript"),
    image="localai-vs-ollama/humaneval-typescript:1",
    docker_dir="humaneval-typescript",
    command=("run-solution",),
    time_limit_seconds=30.0,
)

LANGUAGES = (PYTHON, KOTLIN, CSHARP, TYPESCRIPT)
LANGUAGE = {language.name: language for language in LANGUAGES}
