"""The Reference model (#8): Claude asked through the Anthropic SDK, scored and stored like a local run."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from anthropic.types import Message, ModelInfo

from harness.benchmark_run import run_benchmark
from harness.chart_data import load_results
from harness.gsm8k import Problem
from harness.measurement_session import read_jsonl
from harness.reference import (
    API_DEFAULTS,
    PRICES_AS_OF,
    PRICES_FILE,
    REFERENCE_MODELS,
    RESULTS_DIR,
    ClaudeReference,
    ReferenceModel,
    estimate_cost,
    session_settings,
)
from harness.runtimes import MAX_TOKENS, ThinkingMode

from fakes import MACHINE

SONNET = REFERENCE_MODELS["claude-sonnet-5-5"]
HAIKU = REFERENCE_MODELS["claude-haiku-5-5"]
OPUS = REFERENCE_MODELS["claude-opus-5-5"]
PROBLEMS = [Problem(index=i, question=f"What is {i} + {i}?", reference=Decimal(2 * i)) for i in range(3)]
START = datetime(2026, 12, 8, 14, 0, tzinfo=UTC)


class FakeClaude:
    """Stands in for ``anthropic.Anthropic``: answers ``2i`` to question ``i``, thinking if asked to."""

    def __init__(self, wrong: set[int] | None = None) -> None:
        self.requests: list[dict[str, Any]] = []
        self.wrong = wrong or set()
        self.messages = self
        self.models = self

    def create(self, **request: Any) -> Message:
        self.requests.append(request)
        index = int(request["messages"][0]["content"].split("What is ", 1)[1].split(" +", 1)[0])
        content: list[dict[str, Any]] = []
        if request["thinking"]["type"] == "adaptive":
            content.append({"type": "thinking", "thinking": f"{index} plus {index}.", "signature": "sig"})
        answer = 2 * index + (1 if index in self.wrong else 0)
        content.append({"type": "text", "text": f"Answer: {answer}"})
        return Message.model_validate(
            {
                "id": f"msg_{index}",
                "type": "message",
                "role": "assistant",
                "model": request["model"],
                "content": content,
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 40, "output_tokens": 120},
            }
        )

    def retrieve(self, model_id: str) -> ModelInfo:
        # Only the fields the harness reads; the rest of a real ModelInfo is left out.
        return ModelInfo.model_construct(
            id=model_id, type="model", display_name="Claude", created_at=datetime(2026, 10, 1, tzinfo=UTC)
        )


def request_for(model: ReferenceModel, mode: ThinkingMode) -> dict[str, Any]:
    return ClaudeReference(FakeClaude(), model).request("2+2?", model.reasoning_effort(mode))  # type: ignore[arg-type]


def test_thinking_on_is_adaptive_at_high_effort_on_every_model() -> None:
    for model in REFERENCE_MODELS.values():
        request = request_for(model, ThinkingMode.ON)
        assert request["thinking"]["type"] == "adaptive"
        assert request["output_config"] == {"effort": "high"}


@pytest.mark.parametrize(("model", "thinking"), [(SONNET, "between_tools"), (HAIKU, "disabled")])
def test_thinking_off_uses_each_models_own_switch(model: ReferenceModel, thinking: str) -> None:
    request = request_for(model, ThinkingMode.OFF)
    assert request["thinking"] == {"type": thinking}
    assert request["output_config"] == {"effort": "high"}


def test_opus_cannot_switch_thinking_off_so_off_is_its_lowest_effort() -> None:
    assert OPUS.reasoning_effort(ThinkingMode.OFF) == "low"
    request = request_for(OPUS, ThinkingMode.OFF)
    assert request["thinking"]["type"] == "adaptive"
    assert request["output_config"] == {"effort": "low"}


def test_no_sampling_settings_are_sent_and_the_token_limit_matches_local_runs() -> None:
    request = request_for(SONNET, ThinkingMode.ON)
    assert not {"temperature", "top_p", "top_k", "seed"} & request.keys()
    assert request["max_tokens"] == MAX_TOKENS


def reference_run(
    tmp_path: Path, fake: FakeClaude, mode: ThinkingMode = ThinkingMode.ON, **extra: Any
) -> dict[str, Any]:
    machine = MACHINE.__class__(**{**MACHINE.__dict__, "machine_id": RESULTS_DIR})
    path = run_benchmark(
        runtimes=[ClaudeReference(fake, SONNET)],  # type: ignore[arg-type]
        model=SONNET.id,
        model_file=SONNET.model_file(),
        thinking_mode=mode,
        reasoning_effort=SONNET.reasoning_effort(mode),
        sampling=API_DEFAULTS,
        benchmark="gsm8k",
        problems=PROBLEMS,
        selection="subset-3",
        machine=machine,
        results_dir=tmp_path / "results",
        raw_dir=tmp_path / "runs",
        now=START,
        sleep=lambda _: None,
        **extra,
    )
    assert path.parent == tmp_path / "results" / RESULTS_DIR
    result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return result


def test_a_reference_run_is_scored_and_stored_with_the_exact_model_version(tmp_path: Path) -> None:
    result = reference_run(tmp_path, FakeClaude(wrong={2}))
    [entry] = result["results"]
    assert (entry["correct"], entry["answered"], entry["reasoned"]) == (2, 3, 3)
    assert result["model"] == "claude-sonnet-5-5"
    assert result["machine"]["runtime_versions"]["claude-api"] == "claude-sonnet-5-5 (Claude, released 2026-10-01)"
    assert result["started_at"].startswith("2026-12-08")


def test_thinking_off_answers_count_as_not_reasoned(tmp_path: Path) -> None:
    [entry] = reference_run(tmp_path, FakeClaude(), ThinkingMode.OFF)["results"]
    assert entry["reasoned"] == 0


def test_claudes_own_response_is_kept_with_the_raw_responses(tmp_path: Path) -> None:
    reference_run(tmp_path, FakeClaude())
    [raw] = (tmp_path / "runs").rglob("0.json")
    assert json.loads(raw.read_text(encoding="utf-8"))["anthropic"]["id"] == "msg_0"


def test_the_charts_read_a_reference_run_as_reference(tmp_path: Path) -> None:
    reference_run(tmp_path, FakeClaude())
    [measurement] = load_results(tmp_path / "results", machine_id="some-other-machine").measurements
    assert measurement.configuration.is_reference
    assert measurement.configuration.model == "claude-sonnet-5-5"


def test_the_cost_estimate_bounds_the_typical_case_by_the_worst_case() -> None:
    estimate = estimate_cost(SONNET, PROBLEMS, ThinkingMode.ON)
    assert 0 < estimate.typical_usd < estimate.worst_case_usd
    assert estimate.worst_case_usd == pytest.approx(SONNET.cost_usd(estimate.input_tokens, MAX_TOKENS * 3))
    assert "claude-sonnet-5-5" in estimate.describe(SONNET)


def test_prices_are_kept_with_their_date_in_a_config_file() -> None:
    import tomllib

    prices = tomllib.loads(PRICES_FILE.read_text(encoding="utf-8"))
    assert PRICES_AS_OF == str(prices["as_of"])
    assert set(prices["models"]) == set(REFERENCE_MODELS)
    sonnet = prices["models"]["claude-sonnet-5-5"]
    assert (SONNET.input_usd_per_mtok, SONNET.output_usd_per_mtok) == (sonnet["input"], sonnet["output"])


def test_a_watched_reference_run_reports_each_answers_cost_and_its_prices(tmp_path: Path) -> None:
    reference_run(
        tmp_path,
        FakeClaude(),
        command="uv run harness reference --subset 3 --yes",
        item_cost=SONNET.cost_usd,
        extra_settings=session_settings(SONNET),
    )

    [session] = (tmp_path / "runs").rglob("plan.json")
    [configuration] = json.loads(session.read_text(encoding="utf-8"))["configurations"]
    assert configuration["settings"]["prices_as_of"] == PRICES_AS_OF
    assert configuration["settings"]["output_usd_per_mtok"] == SONNET.output_usd_per_mtok
    finished = [e for e in read_jsonl(session.parent / "events.jsonl") if e["type"] == "item_finished"]
    assert len(finished) == 3
    for event in finished:
        metrics = event["metrics"]
        assert metrics["cost_usd"] == SONNET.cost_usd(metrics["prompt_tokens"], metrics["completion_tokens"])
