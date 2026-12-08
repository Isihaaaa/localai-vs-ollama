"""The Reference model: Claude through the Anthropic SDK, asked the same Benchmark questions (#8).

``ClaudeReference`` plugs into ``run_benchmark`` like a Runtime, so a reference run is
resumable, retried and scored exactly like a local one. Its result goes to
``results/reference/``, where the charts read it. Local runs never import this module's
SDK client, so they need no API key.

The Thinking mode cannot be switched the same way on every Claude model:

- Claude Sonnet 5.5: on is adaptive thinking; off is ``between_tools``, which in a request
  without tools means no thinking.
- Claude Haiku 5.5: on is adaptive thinking; off is ``disabled``.
- Claude Opus 5.5: thinking cannot be switched off, so off is its lowest effort, like
  gpt-oss (ADR-0004), recorded as ``reasoning_effort: low``.

Claude takes no sampling settings (temperature and the like return a 400), so a reference
run records the API defaults as its ``vendor`` profile and sends none of them.
"""

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harness.benchmark import BenchmarkQuestion
from harness.model_file import ModelFile
from harness.runtimes import (
    MAX_TOKENS,
    Runtime,
    RuntimeRequestFailed,
    RuntimeTimeout,
    RuntimeUnavailable,
    ThinkingMode,
)
from harness.sampling import SEED, SamplingProfile

if TYPE_CHECKING:
    import anthropic

RESULTS_DIR = "reference"
"""Under ``results/``: the folder ``chart_data`` reads Reference results from."""

API_DEFAULTS = SamplingProfile(
    "vendor", temperature=1.0, top_p=1.0, presence_penalty=0.0, top_k=0, min_p=0.0, repeat_penalty=1.0, seed=SEED
)
"""Recorded, never sent: what the API samples with when a request sets nothing."""

THINKING_EFFORT = "high"
"""The effort of every reference request, matching the local runs' ``reasoning_effort: high``."""

_STOP_TO_FINISH = {"end_turn": "stop", "max_tokens": "length", "stop_sequence": "stop", "refusal": "refusal"}


@dataclass(frozen=True)
class ReferenceModel:
    id: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    thinking_off: dict[str, str] | None
    """The ``thinking`` setting for Thinking mode off; ``None`` if it cannot be switched off."""
    reasoning_efforts: Mapping[ThinkingMode, str] = field(default_factory=dict)
    """Like ``models.Model.reasoning_efforts``: what Thinking mode off is, where it is not ``none``."""

    def reasoning_effort(self, mode: ThinkingMode) -> str:
        return self.reasoning_efforts.get(mode, mode.reasoning_effort)

    def model_file(self) -> ModelFile:
        """No file: the Anthropic API serves it. Its exact version is in ``runtime_versions``."""
        return ModelFile(name=self.id, sha256=None)

    def cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_usd_per_mtok + output_tokens * self.output_usd_per_mtok) / 1_000_000


PRICES_FILE = Path(__file__).with_name("reference_prices.toml")
"""The models' prices with the date they were taken; check them before a run."""
_PRICES = tomllib.loads(PRICES_FILE.read_text(encoding="utf-8"))
PRICES_AS_OF = str(_PRICES["as_of"])


def _priced(id: str, **switches: Any) -> ReferenceModel:
    price = _PRICES["models"][id]
    return ReferenceModel(id, float(price["input"]), float(price["output"]), **switches)


REFERENCE_MODELS = {
    m.id: m
    for m in [
        _priced("claude-sonnet-5-5", thinking_off={"type": "between_tools"}),
        _priced("claude-haiku-5-5", thinking_off={"type": "disabled"}),
        _priced("claude-opus-5-5", thinking_off=None, reasoning_efforts={ThinkingMode.OFF: "low"}),
    ]
}


def session_settings(model: ReferenceModel) -> dict[str, Any]:
    """The prices a reference run is costed with, for its Run plan's settings."""
    return {
        "prices_as_of": PRICES_AS_OF,
        "input_usd_per_mtok": model.input_usd_per_mtok,
        "output_usd_per_mtok": model.output_usd_per_mtok,
    }


class ClaudeReference(Runtime):
    """A Reference model behind the Anthropic API, answering in the shape the harness scores.

    ``chat`` returns the chat-completion fields the harness reads (``choices``, ``usage``)
    and keeps Claude's own response, unchanged, under ``anthropic``.
    """

    name = "claude-api"

    def __init__(self, client: "anthropic.Anthropic", model: ReferenceModel) -> None:
        self._client = client
        self._model = model

    def version(self) -> str | None:
        """The exact model behind the id, as the Models API reports it."""
        info = self._call(lambda: self._client.models.retrieve(self._model.id))
        return f"{info.id} ({info.display_name}, released {info.created_at:%Y-%m-%d})"

    def has_model(self, model: str) -> bool:
        return model == self._model.id

    def load(self, model: str) -> None:
        """Nothing to load: the API serves the model."""

    def unload(self, model: str) -> None:
        """Nothing to free."""

    def chat(
        self, model: str, prompt: str, reasoning_effort: str, sampling: SamplingProfile
    ) -> dict[str, Any]:
        request = self.request(prompt, reasoning_effort)
        message = self._call(lambda: self._client.messages.create(**request))
        return _as_chat_completion(message.to_dict())

    def request(self, prompt: str, reasoning_effort: str) -> dict[str, Any]:
        """The Messages API request for one question; no sampling settings (see the module doc)."""
        off = reasoning_effort == ThinkingMode.OFF.reasoning_effort
        if off and self._model.thinking_off is None:
            raise ValueError(f"{self._model.id} cannot switch thinking off; send its lowest effort instead.")
        thinking = self._model.thinking_off if off else {"type": "adaptive", "display": "summarized"}
        return {
            "model": self._model.id,
            "max_tokens": MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
            "thinking": thinking,
            "output_config": {"effort": THINKING_EFFORT if off or reasoning_effort == "high" else reasoning_effort},
        }

    def _call(self, call: Any) -> Any:
        import anthropic

        try:
            return call()
        except anthropic.APITimeoutError as error:
            raise RuntimeTimeout(f"{self.name} timed out: {error}") from error
        except anthropic.APIConnectionError as error:
            raise RuntimeUnavailable(f"{self.name} is not reachable: {error}") from error
        except anthropic.APIStatusError as error:
            raise RuntimeRequestFailed(
                f"{self.name} failed with HTTP {error.status_code}: {error.message}", status_code=error.status_code
            ) from error


def _as_chat_completion(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content") or []
    text = "".join(block.get("text", "") for block in content if block.get("type") == "text")
    reasoning = "\n".join(block.get("thinking", "") for block in content if block.get("type") == "thinking")
    usage = message.get("usage") or {}
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": text, "reasoning": reasoning},
                "finish_reason": _STOP_TO_FINISH.get(message.get("stop_reason") or "", message.get("stop_reason")),
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
        },
        "anthropic": message,
    }


# What a question costs is not known before it is asked; these are rough per-question output
# token counts for the estimate, from the local Core model runs. The worst case assumes every
# answer runs to MAX_TOKENS.
TYPICAL_OUTPUT_TOKENS = {ThinkingMode.ON: 2_000, ThinkingMode.OFF: 300}


@dataclass(frozen=True)
class CostEstimate:
    questions: int
    input_tokens: int
    typical_usd: float
    worst_case_usd: float

    def describe(self, model: ReferenceModel) -> str:
        return (
            f"{self.questions} questions to {model.id} "
            f"(${model.input_usd_per_mtok:.2f} / ${model.output_usd_per_mtok:.2f} per million input / output tokens): "
            f"about ${self.typical_usd:.2f}, at most ${self.worst_case_usd:.2f} "
            f"if every answer ran to {MAX_TOKENS:,} tokens."
        )


def estimate_cost(
    model: ReferenceModel, problems: Sequence[BenchmarkQuestion], thinking_mode: ThinkingMode
) -> CostEstimate:
    """A rough estimate before any request is sent: ~4 characters per input token."""
    input_tokens = sum(len(p.prompt()) // 4 + 10 for p in problems)
    typical = model.cost_usd(input_tokens, TYPICAL_OUTPUT_TOKENS[thinking_mode] * len(problems))
    worst = model.cost_usd(input_tokens, MAX_TOKENS * len(problems))
    return CostEstimate(len(problems), input_tokens, typical, worst)
