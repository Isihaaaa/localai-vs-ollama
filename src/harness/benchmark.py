"""What the run code needs from a Benchmark's question, whichever Benchmark it is."""

from typing import Protocol


class BenchmarkQuestion(Protocol):
    """One question of a Benchmark: how it is asked and how an answer to it is scored."""

    @property
    def index(self) -> int:
        """Its position in the Benchmark's split, the same on every machine."""
        ...

    @property
    def subject(self) -> str | None:
        """The subject results are broken down by (MMLU), or None if the Benchmark has none."""
        ...

    def prompt(self) -> str: ...

    def score(self, content: str) -> tuple[str | None, bool]:
        """Extract the answer from the visible response text: the answer (None if there
        is none), and whether it is correct (ADR-0001)."""
        ...
