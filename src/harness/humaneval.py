"""HumanEval+ (Python): the 164 HumanEval problems with EvalPlus's extended tests (#6).

The model completes a function; its code is executed against the problem's
tests in the sandbox (``sandbox.py``), and the problem counts as solved only if
every test passes. With one answer per problem, accuracy is pass@1. Scoring
stays generative (ADR-0001): the code is taken from the visible answer text.

The split is EvalPlus's release in the original HumanEval format, whose ``test``
holds a ``check(candidate)`` function with the base and the extra inputs.
"""

import gzip
import json
import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from harness.answers import visible_text
from harness.sandbox import Sandbox

NAME = "humaneval-python"
RELEASE_URL = (
    "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus-OriginFmt.jsonl.gz"
)

PROMPT_TEMPLATE = (
    "Complete the following Python function.\n"
    "Reply with the complete function, including the imports it needs, "
    "in a single ```python code block.\n\n"
    "```python\n{prompt}```"
)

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
"""Known defects in the release's tests: task id to (broken text, repaired text)."""

_FENCE = re.compile(r"^[ \t]*```([\w+-]*)[^\n]*\n(.*?)(?:\n[ \t]*```|\Z)", re.DOTALL | re.MULTILINE)
_PYTHON_TAGS = frozenset({"", "python", "py", "python3"})


@dataclass(frozen=True)
class Problem:
    index: int
    task_id: str
    """EvalPlus's id, e.g. ``HumanEval/12``."""
    signature: str
    """The problem's own prompt: imports, the function signature and its docstring."""
    entry_point: str
    test: str
    sandbox: Sandbox = field(compare=False, repr=False)

    @property
    def subject(self) -> None:
        """HumanEval has no subjects."""
        return None

    def prompt(self) -> str:
        return PROMPT_TEMPLATE.format(prompt=self.signature)

    def program(self, code: str, marker: str) -> str:
        """The solution after the problem's prompt (its imports and helpers), then its tests.

        It prints ``marker`` last, once every test has passed.
        """
        if re.search(rf"\bdef\s+{re.escape(self.entry_point)}\s*\(", code):
            solution = f"{self.signature}\n\n{code}\n"
        else:  # only the body, continuing the prompt's signature
            solution = f"{self.signature}{code}\n"
        return f"{solution}\n\n{self.test}\n\ncheck({self.entry_point})\nprint('{marker}')\n"

    def score(self, content: str) -> tuple[str | None, bool]:
        """The sandbox's verdict as the extracted answer (None: no code), and whether every test passed.

        Exit status 0 is not enough: code that calls ``sys.exit(0)`` before the
        tests would pass. Only a program that printed its marker, which is new for
        every run and so unknown to the model, ran all its tests.
        """
        code = extract_code(content, self.entry_point)
        if code is None:
            return None, False
        marker = f"harness-tests-passed-{uuid.uuid4().hex}"
        verdict = self.sandbox.run(self.program(code, marker))
        if verdict.passed and not verdict.output.rstrip().endswith(marker):
            return "failed: exited before the tests finished", False
        return verdict.label(), verdict.passed


def extract_code(response: str, entry_point: str) -> str | None:
    """The solution code in the visible answer, or None if there is none.

    Takes the last Python code block that defines ``entry_point`` (a later
    correction wins over an earlier try, and a usage example after it does not
    count), else the last Python code block. A block cut off at the token limit
    counts as far as it goes. Without any block, the whole answer is the code if
    it defines ``entry_point``. Code inside the thinking is never considered.
    """
    visible = visible_text(response)
    definition = re.compile(rf"\bdef\s+{re.escape(entry_point)}\s*\(")
    blocks = [m.group(2) for m in _FENCE.finditer(visible) if m.group(1).lower() in _PYTHON_TAGS]
    blocks = [b.strip("\n").rstrip() for b in blocks if b.strip()]
    defining = [b for b in blocks if definition.search(b)]
    if defining:
        return defining[-1]
    if blocks:
        return blocks[-1]
    if definition.search(visible):
        return visible.strip()
    return None


def load_problems(path: Path, indices: Iterable[int], sandbox: Sandbox) -> list[Problem]:
    lines = _lines(path)
    problems = []
    for index in indices:
        if not 0 <= index < len(lines):
            raise IndexError(f"HumanEval+ index {index} is out of range: the file has {len(lines)} problems")
        row = json.loads(lines[index])
        problems.append(
            Problem(
                index=index,
                task_id=row["task_id"],
                signature=row["prompt"],
                entry_point=row["entry_point"],
                test=row["test"],
                sandbox=sandbox,
            )
        )
    return problems


def count_problems(path: Path) -> int:
    return len(_lines(path))


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def convert_release(archive: Path, path: Path) -> Path:
    """Write the gzipped release to ``path`` as a JSON-lines split, ordered by task number.

    A problem's index is then its HumanEval number on every machine. Known
    defects in the tests are repaired (``_REPAIRS``); a release where one is no
    longer as expected is refused, so a repair is never applied blindly.
    """
    with gzip.open(archive, "rt", encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    rows.sort(key=lambda row: int(row["task_id"].rsplit("/", 1)[1]))
    for row in rows:
        if row["task_id"] in _REPAIRS:
            broken, repaired = _REPAIRS[row["task_id"]]
            if row["test"].count(broken) != 1:
                raise ValueError(f"{row['task_id']}'s test is not the known broken one; check the repair in humaneval.py")
            row["test"] = row["test"].replace(broken, repaired)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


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
