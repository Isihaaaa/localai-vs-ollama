"""What every kind of run shares when it scores answers and writes a result file."""

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from harness.benchmark import BenchmarkQuestion
from harness.machine import MachineDescription
from harness.model_file import ModelFile
from harness.runtimes import CONTEXT_WINDOW, ThinkingMode, message_content
from harness.sampling import SamplingProfile

STAMP_FORMAT = "%Y%m%dT%H%M%SZ"


def stamp(moment: datetime) -> str:
    """The time prefix of result and raw-response file names."""
    return moment.strftime(STAMP_FORMAT)


@dataclass(frozen=True)
class ScoredResponse:
    """One Runtime response: its raw bytes as stored locally, and how it scored."""

    raw_bytes: bytes
    extracted: str | None
    correct: bool

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.raw_bytes).hexdigest()


def score_response(response: dict[str, Any], question: BenchmarkQuestion) -> ScoredResponse:
    """Serialize a response for local storage and score its visible answer (ADR-0001)."""
    raw_bytes = json.dumps(response, indent=2, ensure_ascii=False).encode("utf-8")
    extracted, correct = question.score(message_content(response))
    return ScoredResponse(raw_bytes=raw_bytes, extracted=extracted, correct=correct)


def model_fields(
    model: str,
    model_file: ModelFile,
    thinking_mode: ThinkingMode,
    sampling: SamplingProfile,
    reasoning_effort: str,
) -> dict[str, Any]:
    """The result-file fields naming what was run.

    ``reasoning_effort`` is what the Runtimes were sent for the Thinking mode;
    it differs from the usual ``high`` / ``none`` for a Model such as gpt-oss,
    whose Thinking mode off is its lowest effort, not no reasoning.
    """
    return {
        "model": model,
        "model_file": model_file.to_dict(),
        "thinking_mode": thinking_mode.value,
        "reasoning_effort": reasoning_effort,
        "sampling": {"profile": sampling.name, **sampling.request_fields()},
        "context_window": CONTEXT_WINDOW,
    }


def machine_field(machine: MachineDescription, runtime_versions: dict[str, str | None]) -> dict[str, Any]:
    return {**machine.to_dict(), "runtime_versions": runtime_versions}


def tokens_per_second(completion_tokens: int | None, seconds: float) -> float | None:
    """Throughput: completion tokens (reasoning included) over wall time, prompt processing included."""
    if completion_tokens and seconds > 0:
        return round(completion_tokens / seconds, 2)
    return None


def write_result(path: Path, result: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
