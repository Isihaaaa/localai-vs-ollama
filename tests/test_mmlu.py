import csv
import io
import json
import tarfile
from pathlib import Path

import pytest

from harness.answers import extract_letter
from harness.mmlu import convert_archive, count_questions, load_questions


@pytest.mark.parametrize(
    ("response", "letter"),
    [
        ("Answer: C", "C"),
        ("Paris is the capital.\nAnswer: B", "B"),
        ("**Answer:** (D)", "D"),
        ("Answer: A) Paris", "A"),
        ("Answer: [B]", "B"),
        ("The answer is C.", "C"),
        ("The correct answer is **(A)**", "A"),
        ("Final answer: $\\boxed{D}$", "D"),
        ("C", "C"),
        ("(B)", "B"),
        ("B. Paris", "B"),
        ("**C**", "C"),
        ("Answer: A\nWait, no.\nAnswer: B", "B"),
        ("<think>Answer: A</think>\nAnswer: D", "D"),
        ("<think>The answer is A</think>\nB", "B"),
        ("Answer: c", "C"),
        ("Final answer: $\\boxed{\\text{C}}$", "C"),
        ("Answer: Option C", "C"),
        ("The correct option is B.", "B"),
        ("Answer: C\n\nNote: I first thought the answer was D.", "C"),
        ("Answer: C\nThe answer is D", "D"),
    ],
)
def test_the_letter_is_found_in_common_answer_formats(response: str, letter: str) -> None:
    assert extract_letter(response) == letter


@pytest.mark.parametrize(
    "response",
    [
        "",
        "I think it is either A or B, hard to say.",
        "Answer: a lot depends on the context.",
        "Answer: E",
        "<think>Answer: A</think>",
        "<think>The answer is B and I keep thinking",
        "A good question.",
        "A) 1\nB) 2\nC) 3\nD) 4",
        "Answer: A/B",
        "Answer: C and D",
        "The answer is (A) or (B).",
        "Answer: A or maybe B",
        "I'd answer B because D is wrong.\nSo choose C",
        "Answer: A rock is heavier than a feather.",
    ],
)
def test_no_letter_is_extracted_when_the_answer_is_unclear(response: str) -> None:
    assert extract_letter(response) is None


ROWS = [
    {
        "subject": "anatomy",
        "question": "Which bone is in the arm?",
        "choices": ["Femur", "Humerus", "Tibia", "Fibula"],
        "answer": "B",
    },
    {
        "subject": "high_school_geography",
        "question": "What is the capital of France?",
        "choices": ["Berlin", "Madrid", "Paris", "Rome"],
        "answer": "C",
    },
]


@pytest.fixture
def test_split(tmp_path: Path) -> Path:
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in ROWS) + "\n", encoding="utf-8")
    return path


def test_loads_the_question_its_subject_and_options_by_index(test_split: Path) -> None:
    [question] = load_questions(test_split, [1])
    assert question.index == 1
    assert question.subject == "high_school_geography"
    assert question.answer == "C"
    assert count_questions(test_split) == 2


def test_the_prompt_names_the_subject_lists_the_lettered_options_and_asks_for_a_letter(
    test_split: Path,
) -> None:
    [question] = load_questions(test_split, [1])
    prompt = question.prompt()
    assert "high school geography" in prompt
    assert "What is the capital of France?\nA. Berlin\nB. Madrid\nC. Paris\nD. Rome" in prompt
    assert "Answer: <letter>" in prompt


def test_a_response_scores_on_its_extracted_letter(test_split: Path) -> None:
    [question] = load_questions(test_split, [1])
    assert question.score("Answer: C") == ("C", True)
    assert question.score("Answer: A") == ("A", False)
    assert question.score("Maybe Paris?") == (None, False)


def test_out_of_range_index_is_a_clear_error(test_split: Path) -> None:
    with pytest.raises(IndexError, match="index 2.*2 questions"):
        load_questions(test_split, [2])


def _archive(path: Path, files: dict[str, list[list[str]]]) -> Path:
    """A tar like the MMLU release: one CSV per subject and split, without a header row."""
    with tarfile.open(path, "w") as tar:
        for name, rows in files.items():
            out = io.StringIO()
            csv.writer(out).writerows(rows)
            content = out.getvalue().encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return path


def test_the_archive_becomes_one_split_ordered_by_subject_then_row(tmp_path: Path) -> None:
    archive = _archive(
        tmp_path / "data.tar",
        {
            "data/test/virology_test.csv": [["Is a virus alive?", "Yes", "No", "Partly", "Unknown", "D"]],
            "data/test/anatomy_test.csv": [
                ["Which bone is in the arm?", "Femur", "Humerus", "Tibia", "Fibula", "B"],
                ['How many ribs, "usually"?', "12 pairs", "10", "14", "20", "A"],
            ],
            "data/dev/anatomy_dev.csv": [["Dev question", "a", "b", "c", "d", "A"]],
        },
    )

    split = convert_archive(archive, tmp_path / "mmlu" / "test.jsonl")

    questions = load_questions(split, range(count_questions(split)))
    assert [(q.subject, q.answer) for q in questions] == [("anatomy", "B"), ("anatomy", "A"), ("virology", "D")]
    assert questions[1].question == 'How many ribs, "usually"?'
    assert questions[1].choices == ("12 pairs", "10", "14", "20")


def test_a_question_with_a_unicode_line_separator_stays_one_question(tmp_path: Path) -> None:
    text = "First line\u2028second line\x85end"
    archive = _archive(tmp_path / "data.tar", {"data/test/philosophy_test.csv": [[text, "a", "b", "c", "d", "A"]]})

    split = convert_archive(archive, tmp_path / "test.jsonl")

    assert count_questions(split) == 1
    assert load_questions(split, [0])[0].question == text
