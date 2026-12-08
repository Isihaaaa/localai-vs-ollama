"""Generative answer extraction (ADR-0001): a number for GSM8K, a letter for MMLU."""

import re
from decimal import Decimal, InvalidOperation

THINK_BLOCK = re.compile(r"<think>(.*?)(?:</think>|\Z)", re.DOTALL)
"""A thinking block, closed or cut off at the token limit; group 1 is its text.

With ``HARMONY_ANALYSIS`` the definition of thinking left in the answer text,
for scoring here and for the Reasoned answer count in ``runtimes.has_reasoning``.
"""
HARMONY_ANALYSIS = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|\Z)", re.DOTALL)
"""gpt-oss's reasoning in its harmony format, should a Runtime leave it in the content."""
_HARMONY_FINAL = "<|channel|>final<|message|>"
_HARMONY_TOKEN = re.compile(r"<\|[a-z]+\|>(?:assistant)?")
_NUMBER = r"-?\$?\s*\d[\d,]*(?:\.\d+)?"
_ANSWER_LINE = re.compile(rf"Answer:\**\s*({_NUMBER})", re.IGNORECASE)
_ANY_NUMBER = re.compile(_NUMBER)

# An uppercase letter may be followed by punctuation and text ("Answer: A) Paris") but
# not by a word ("Answer: A rock is..."); a lowercase one only by punctuation or the
# line end, so "Answer: a lot depends" names no letter.
_LETTER = r"(?:([A-D])(?![A-Za-z0-9])(?![ \t]+[a-z])|([a-d])(?=[).\]:*]|[ \t]*$))"
# "Answer: C", "The answer is C", "The correct option is C", "Answer: Option C",
# \boxed{C} or \boxed{\text{C}}. A bare "answer" ("I'd answer B because") is not one.
_LETTER_ANSWER = re.compile(
    r"(?:(?i:\banswer|\bcorrect\s+(?:option|choice))(?:[ \t]+is\b|[ \t*]*:)[ \t*$(\[]*(?i:option[ \t]+)?"
    rf"[(\[]?{_LETTER})|\\boxed\{{\s*(?:\\text(?:bf)?\{{\s*)?{_LETTER}",
    re.MULTILINE,
)
# A second letter right after the first: "Answer: A/B", "C and D", "(A) or (B)".
_HEDGE = re.compile(r"[^\n]*?(?:/|\bor\b|\band\b)\s*(?:maybe\s+|possibly\s+)?[(\[*]*[A-D](?![A-Za-z0-9])")
_LONE_LETTER = re.compile(r"^\W*([A-D])(?:[).\]:].*|\W*)$")


def extract_answer(response: str) -> Decimal | None:
    """Return the model's final numeric answer, or None if it gave none.

    Prefers the last explicit ``Answer: <number>`` line the prompt asks for and
    falls back to the last number in the response. Text inside the Thinking
    mode's ``<think>`` block is never considered.
    """
    visible = visible_text(response)
    answer_lines = _ANSWER_LINE.findall(visible)
    if answer_lines:
        return _to_decimal(answer_lines[-1])
    numbers = _ANY_NUMBER.findall(visible)
    return _to_decimal(numbers[-1]) if numbers else None


def extract_letter(response: str) -> str | None:
    """Return the option letter (A-D) the model chose, or None if it named none clearly.

    Takes the last ``Answer: <letter>`` (or "the answer is C", ``\\boxed{C}``)
    the response gives, so a corrected answer wins, and falls back to a last
    line that is just a letter, such as ``C``, ``(C)`` or ``C. Paris``. A hedge
    between letters ("A or B") and options merely repeated as the last lines
    name no letter. Text inside a ``<think>`` block is never considered.
    """
    visible = visible_text(response)
    matches = list(_LETTER_ANSWER.finditer(visible))
    if matches:
        last = matches[-1]
        if _HEDGE.match(visible, last.end()):
            return None
        return next(group for group in last.groups() if group).upper()
    lines = [line.strip() for line in visible.splitlines() if line.strip()]
    lone_letters = [m for m in map(_LONE_LETTER.match, lines[-2:]) if m]
    # A last line like "D) 4" after "C) 3" is the options repeated, not a choice.
    if len(lone_letters) == 1 and lines and lone_letters[0].string == lines[-1]:
        return lone_letters[0].group(1)
    return None


def visible_text(response: str) -> str:
    """The response without its thinking: what the user would read as the answer."""
    if _HARMONY_FINAL in response:
        response = response.rsplit(_HARMONY_FINAL, 1)[1]
    response = HARMONY_ANALYSIS.sub("", response)
    # A lone closing tag means the chat template opened the block in the prompt.
    visible = THINK_BLOCK.sub("", response).rsplit("</think>", 1)[-1]
    return _HARMONY_TOKEN.sub("", visible)


def inline_reasoning(content: str) -> str:
    """Reasoning left in the answer text: a ``<think>`` block or a harmony analysis channel."""
    return "".join(m.group(1) for regex in (THINK_BLOCK, HARMONY_ANALYSIS) for m in regex.finditer(content))


def is_correct(extracted: Decimal | None, reference: Decimal) -> bool:
    return extracted is not None and extracted == reference


def _to_decimal(text: str) -> Decimal | None:
    cleaned = re.sub(r"[\s$,]", "", text)
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None
