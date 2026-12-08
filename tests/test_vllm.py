"""vLLM as a third Runtime (#30): its own Model file, its own Thinking switch, and it runs alone."""

import argparse
import json
import re
from typing import Any

import httpx
import pytest

from harness import cli
from harness.machine import REPO_ROOT
from harness.model_file import ModelFile
from harness.models import CORE_MODEL, GPT_OSS_20B
from harness.runtimes import CONTEXT_WINDOW, LocalAI, Ollama, ThinkingMode, Vllm
from harness.sampling import VENDOR
from fakes import chat_reply

VLLM_URL = "http://vllm:8000"


def sent_request(mode: ThinkingMode) -> dict[str, Any]:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=chat_reply("The answer is 4."))

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        Vllm(http, VLLM_URL).chat(CORE_MODEL.name, "2+2?", mode.reasoning_effort, VENDOR)
    [request] = sent
    return request


@pytest.mark.parametrize("mode", list(ThinkingMode))
def test_the_thinking_mode_is_switched_in_the_chat_template(mode: ThinkingMode) -> None:
    request = sent_request(mode)
    assert request["chat_template_kwargs"] == {"enable_thinking": mode is ThinkingMode.ON}


def test_the_pinned_repeat_penalty_is_sent_under_vllms_name() -> None:
    request = sent_request(ThinkingMode.ON)
    assert "repeat_penalty" not in request
    assert request["repetition_penalty"] == VENDOR.repeat_penalty
    assert request["top_k"] == VENDOR.top_k
    assert request["min_p"] == VENDOR.min_p


def test_the_vllm_model_file_records_repo_revision_and_quantization() -> None:
    assert CORE_MODEL.vllm is not None
    recorded = CORE_MODEL.vllm.model_file().to_dict()
    assert recorded["name"] == "RedHatAI/Qwen3.5-9B-quantized.w4a16"
    assert recorded["revision"] and recorded["quantization"]


def test_a_gguf_model_file_keeps_its_result_shape() -> None:
    assert ModelFile(name="x.gguf", sha256="abc").to_dict() == {"name": "x.gguf", "sha256": "abc"}


def test_compose_serves_the_checkpoint_the_harness_records() -> None:
    assert CORE_MODEL.vllm is not None
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert re.search(rf"^\s+- {re.escape(CORE_MODEL.vllm.repo)}\s*$", compose, re.MULTILINE)
    assert f"--revision={CORE_MODEL.vllm.revision}" in compose
    assert f"--served-model-name={CORE_MODEL.name}" in compose
    [max_len] = re.findall(r"--max-model-len=(\d+)", compose)
    assert int(max_len) == CONTEXT_WINDOW


def test_vllm_is_not_asked_unless_named() -> None:
    args = argparse.Namespace(
        runtime=None, localai_url="http://l", ollama_url="http://o", vllm_url="http://v"
    )
    with httpx.Client() as http:
        assert [r.name for r in cli._runtimes(http, args)] == ["localai", "ollama"]


@pytest.mark.parametrize("other", [LocalAI, Ollama])
def test_vllm_does_not_run_together_with_a_gguf_runtime(other: type[LocalAI] | type[Ollama]) -> None:
    with httpx.Client() as http, pytest.raises(ValueError, match="runs alone"):
        cli._model_file(CORE_MODEL, [Vllm(http, VLLM_URL), other(http, "http://other")])


def test_a_vllm_run_records_the_vllm_model_file() -> None:
    assert CORE_MODEL.vllm is not None
    with httpx.Client() as http:
        assert cli._model_file(CORE_MODEL, [Vllm(http, VLLM_URL)]) == CORE_MODEL.vllm.model_file()


def test_a_model_without_a_vllm_build_is_refused() -> None:
    assert GPT_OSS_20B.vllm is None
    with httpx.Client() as http, pytest.raises(ValueError, match="not set up"):
        cli._model_file(GPT_OSS_20B, [Vllm(http, VLLM_URL)])
