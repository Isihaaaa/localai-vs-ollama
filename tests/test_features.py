"""The feature probes (#12): a verdict per feature from what the Runtime answers."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from harness.features import (
    FEATURES,
    Verdict,
    markdown,
    probe_all,
    probe_anthropic_api,
    probe_embeddings,
    probe_json_schema,
    probe_openai_api,
    probe_tool_calling,
    result_document,
)
from harness.runtimes import LocalAI, Ollama, Runtime

from fakes import LOCALAI_URL, MACHINE, MODEL, OLLAMA_URL, chat_reply

Handler = Callable[[httpx.Request], httpx.Response]


def runtime(handler: Handler) -> Runtime:
    return LocalAI(httpx.Client(transport=httpx.MockTransport(handler)), LOCALAI_URL)


def answering(message: dict[str, Any], models: list[str] | None = None) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": m} for m in (models or [MODEL])]})
        reply = chat_reply("")
        reply["choices"][0]["message"] = {"role": "assistant", **message}
        return httpx.Response(200, json=reply)

    return handler


def failing(status: int) -> Handler:
    return lambda request: httpx.Response(status, json={"error": "not supported"})


def tool_call(name: str, arguments: str) -> dict[str, Any]:
    return {"content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": name, "arguments": arguments}}]}


def test_openai_api_works_when_the_model_is_listed_and_chat_answers() -> None:
    assert probe_openai_api(runtime(answering({"content": "ready"})), MODEL).verdict is Verdict.WORKS


def test_openai_api_is_partial_when_the_model_is_not_listed() -> None:
    outcome = probe_openai_api(runtime(answering({"content": "ready"}, models=["other"])), MODEL)
    assert outcome.verdict is Verdict.PARTIAL


@pytest.mark.parametrize(
    ("message", "verdict"),
    [
        (tool_call("get_weather", json.dumps({"city": "Budapest"})), Verdict.WORKS),
        (tool_call("get_weather", "{city: Budapest"), Verdict.PARTIAL),
        ({"content": '{"name": "get_weather", "arguments": {"city": "Budapest"}}'}, Verdict.PARTIAL),
        ({"content": "It is sunny in Budapest."}, Verdict.NOT),
    ],
)
def test_tool_calling_verdicts(message: dict[str, Any], verdict: Verdict) -> None:
    assert probe_tool_calling(runtime(answering(message)), MODEL).verdict is verdict


def test_the_tool_and_thinking_off_are_sent() -> None:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return answering(tool_call("get_weather", '{"city": "Budapest"}'))(request)

    probe_tool_calling(runtime(handler), MODEL)
    assert sent[0]["tools"][0]["function"]["name"] == "get_weather"
    assert sent[0]["reasoning_effort"] == "none"


@pytest.mark.parametrize(
    ("content", "verdict"),
    [
        ('{"name": "Ada", "age": 36, "languages": ["Python"]}', Verdict.WORKS),
        ('{"name": "Ada", "age": "36"}', Verdict.PARTIAL),
        ("Ada is 36 and writes Python.", Verdict.NOT),
    ],
)
def test_json_schema_verdicts(content: str, verdict: Verdict) -> None:
    assert probe_json_schema(runtime(answering({"content": content})), MODEL).verdict is verdict


def test_an_error_status_means_not_supported() -> None:
    for probe in (probe_tool_calling, probe_json_schema, probe_anthropic_api, probe_embeddings):
        assert probe(runtime(failing(404)), MODEL).verdict is Verdict.NOT


def test_anthropic_api_works_with_an_anthropic_shaped_answer() -> None:
    body = {"type": "message", "role": "assistant", "content": [{"type": "text", "text": "ready"}]}
    outcome = probe_anthropic_api(runtime(lambda request: httpx.Response(200, json=body)), MODEL)
    assert outcome.verdict is Verdict.WORKS


def test_embeddings_work_with_a_numeric_vector() -> None:
    body = {"data": [{"embedding": [0.1] * 16}]}
    outcome = probe_embeddings(runtime(lambda request: httpx.Response(200, json=body)), MODEL)
    assert (outcome.verdict, outcome.evidence) == (Verdict.WORKS, "a 16-dimensional vector")


def test_a_crashing_probe_is_recorded_and_the_others_still_run() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    matrix = probe_all([runtime(handler)], MODEL)
    assert set(matrix["localai"]) == {f.name for f in FEATURES}
    assert all(o.verdict is not Verdict.WORKS for o in matrix["localai"].values())


def test_the_matrix_doc_is_generated_from_the_result() -> None:
    http = httpx.Client(transport=httpx.MockTransport(answering({"content": "ready"})))
    matrix = probe_all([LocalAI(http, LOCALAI_URL), Ollama(http, OLLAMA_URL)], MODEL)
    document = result_document(
        matrix, MODEL, MACHINE, {"localai": "v4.12.1", "ollama": "0.40.16"}, datetime(2026, 12, 8, tzinfo=UTC)
    )
    text = markdown(document)
    assert "| Feature | LocalAI v4.12.1 | Ollama 0.40.16 |" in text
    assert "| OpenAI API | ✅ works | ✅ works |" in text
    assert "do not edit by hand" in text


def test_a_watched_probe_run_reports_each_feature_as_a_work_item(tmp_path: Path) -> None:
    from harness.features import plan
    from harness.measurement_session import MeasurementSession, read_jsonl

    runtimes = [runtime(answering({"content": "hello"}))]
    configurations = plan(runtimes, MODEL)
    session = MeasurementSession.start(
        tmp_path,
        session_id="features",
        kind="features",
        title="features",
        command="uv run harness features",
        machine_id=MACHINE.machine_id,
        configurations=configurations,
    )
    matrix = probe_all(runtimes, MODEL, session=session)

    assert [list(c.items) for c in configurations] == [[f.name for f in FEATURES]]
    events = read_jsonl(tmp_path / "events.jsonl")
    finished = {e["item"]: e["metrics"] for e in events if e["type"] == "item_finished"}
    assert list(finished) == [f.name for f in FEATURES]
    for name, metrics in finished.items():
        verdict = matrix["localai"][name].verdict
        assert metrics == {"works": verdict is Verdict.WORKS, "partial": verdict is Verdict.PARTIAL}
    assert [e["type"] for e in events].count("configuration_started") == 1
