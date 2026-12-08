"""MMLU Benchmark: the test split of the original release (14,042 questions, 57 subjects).

Scored generatively (ADR-0001): the model writes a letter, which is extracted
and compared with the reference. An answer with no clear letter counts as wrong.
"""

import csv
import io
import json
import tarfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import httpx

from harness.answers import extract_letter

ARCHIVE_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
LETTERS = "ABCD"

PROMPT_TEMPLATE = (
    "The following is a multiple choice question about {subject}.\n"
    "Choose the single best option.\n"
    "End your response with a final line in exactly this format:\n"
    "Answer: <letter>\n\n"
    "{question}\n"
    "{options}"
)


@dataclass(frozen=True)
class Question:
    index: int
    subject: str
    """The subject's file name in the release, e.g. ``high_school_geography``."""
    question: str
    choices: tuple[str, ...]
    answer: str
    """The correct option's letter."""

    def prompt(self) -> str:
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, self.choices))
        return PROMPT_TEMPLATE.format(
            subject=self.subject.replace("_", " "), question=self.question, options=options
        )

    def score(self, content: str) -> tuple[str | None, bool]:
        """The extracted letter, and whether it is the correct one."""
        letter = extract_letter(content)
        return letter, letter == self.answer


def load_questions(path: Path, indices: Iterable[int]) -> list[Question]:
    lines = _lines(path)
    questions = []
    for index in indices:
        if not 0 <= index < len(lines):
            raise IndexError(f"MMLU index {index} is out of range: the file has {len(lines)} questions")
        row = json.loads(lines[index])
        questions.append(
            Question(
                index=index,
                subject=row["subject"],
                question=row["question"],
                choices=tuple(row["choices"]),
                answer=row["answer"],
            )
        )
    return questions


def count_questions(path: Path) -> int:
    return len(_lines(path))


def _lines(path: Path) -> list[str]:
    # Split on "\n" only: splitlines() would also break at a U+2028 inside a question's text.
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def convert_archive(archive: Path, path: Path) -> Path:
    """Write the release's per-subject test CSVs to ``path`` as one JSON-lines split.

    Subjects are taken in alphabetical order and questions in file order, so a
    question's index is the same on every machine.
    """
    rows: list[dict[str, object]] = []
    with tarfile.open(archive) as tar:
        members = {
            PurePosixPath(m.name).name: m
            for m in tar.getmembers()
            if m.isfile() and PurePosixPath(m.name).parent.name == "test" and m.name.endswith("_test.csv")
        }
        for name in sorted(members):
            subject = name.removesuffix("_test.csv")
            file = tar.extractfile(members[name])
            assert file is not None, f"{name} is a regular file"
            for record in csv.reader(io.TextIOWrapper(file, encoding="utf-8", newline="")):
                question, *choices, answer = record
                rows.append({"subject": subject, "question": question, "choices": choices, "answer": answer})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def ensure_test_split(path: Path) -> Path:
    """Download the MMLU release and keep its test split at ``path``, unless it is already there."""
    if not path.exists():
        archive = path.with_name("data.tar")
        archive.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", ARCHIVE_URL, follow_redirects=True, timeout=300) as response:
            response.raise_for_status()
            with archive.open("wb") as file:
                for chunk in response.iter_bytes():
                    file.write(chunk)
        partial = path.with_name(path.name + ".partial")
        convert_archive(archive, partial).replace(path)
        archive.unlink()
    return path
