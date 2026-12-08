"""The Runtime feature matrix (#12): one automated probe per feature, per Runtime.

Each probe sends one small request and gives a verdict:

- ``works``: the Runtime does what the feature promises;
- ``partial``: it answers, but not fully as specified (for example JSON that does not
  match the schema, or a tool call with unusable arguments);
- ``not``: an error status, or no sign of the feature at all.

The verdicts, with the evidence behind them, go into a ``feature-matrix`` result file, and
``docs/feature-matrix.md`` is generated from the newest one, never written by hand.
Probes run with Thinking mode off: they test the API surface, not the reasoning.
"""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

import httpx

from harness.machine import MachineDescription
from harness.measurement_session import MeasurementSession, PlannedConfiguration
from harness.results import machine_field, stamp
from harness.runtimes import Runtime, RuntimeUnavailable, ThinkingMode

PROBE_MAX_TOKENS = 1024
PROBE_ESTIMATE_SECONDS = 10.0
"""A rough per-probe duration for the Run monitor, before anything is measured."""


class Verdict(StrEnum):
    WORKS = "works"
    PARTIAL = "partial"
    NOT = "not"


@dataclass(frozen=True)
class Outcome:
    verdict: Verdict
    evidence: str
    """One line a reader can check the verdict against."""


@dataclass(frozen=True)
class Feature:
    name: str
    title: str
    probe: Callable[[Runtime, str], Outcome]


def _chat(runtime: Runtime, model: str, content: str, **extra: Any) -> httpx.Response:
    return runtime.send(
        "POST",
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": PROBE_MAX_TOKENS,
            "temperature": 0,
            "reasoning_effort": ThinkingMode.OFF.reasoning_effort,
            **extra,
        },
    )


def _error(response: httpx.Response) -> Outcome:
    return Outcome(Verdict.NOT, f"HTTP {response.status_code}: {response.text[:160]}")


def _message(response: httpx.Response) -> dict[str, Any]:
    message: dict[str, Any] = response.json()["choices"][0]["message"]
    return message


def probe_openai_api(runtime: Runtime, model: str) -> Outcome:
    """``/v1/models`` lists the model and ``/v1/chat/completions`` answers in the OpenAI shape."""
    models = runtime.send("GET", "/v1/models")
    if models.is_error:
        return _error(models)
    listed = any(entry.get("id", "").split(":")[0] == model for entry in models.json().get("data", []))
    response = _chat(runtime, model, "Reply with the single word: ready")
    if response.is_error:
        return _error(response)
    body = response.json()
    try:
        content = str(body["choices"][0]["message"].get("content") or "")
        usage = body["usage"]
    except (KeyError, IndexError, TypeError):
        return Outcome(Verdict.PARTIAL, f"answered, but not in the OpenAI shape: {json.dumps(body)[:160]}")
    if not listed:
        return Outcome(Verdict.PARTIAL, "chat works, but /v1/models does not list the model")
    if not content.strip() or "completion_tokens" not in usage:
        return Outcome(Verdict.PARTIAL, "answered without content or without token usage")
    return Outcome(Verdict.WORKS, f"models listed, chat answered {content.strip()[:40]!r}, usage reported")


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}


def probe_tool_calling(runtime: Runtime, model: str) -> Outcome:
    """The model calls a declared tool, returned as a structured ``tool_calls`` entry."""
    response = _chat(
        runtime, model, "What is the weather in Budapest right now? Use the tool.", tools=[WEATHER_TOOL]
    )
    if response.is_error:
        return _error(response)
    message = _message(response)
    calls = message.get("tool_calls") or []
    if not calls:
        content = str(message.get("content") or "")
        if "get_weather" in content:
            return Outcome(Verdict.PARTIAL, f"the call is in the text, not in tool_calls: {content.strip()[:120]!r}")
        return Outcome(Verdict.NOT, f"no tool call; answered {content.strip()[:120]!r}")
    function = calls[0].get("function", {})
    try:
        arguments = json.loads(function.get("arguments") or "")
    except json.JSONDecodeError:
        return Outcome(Verdict.PARTIAL, f"tool call with unparseable arguments: {function.get('arguments')!r}")
    if function.get("name") != "get_weather" or "budapest" not in str(arguments.get("city", "")).lower():
        return Outcome(Verdict.PARTIAL, f"unexpected tool call: {json.dumps(function)[:160]}")
    return Outcome(Verdict.WORKS, f"tool_calls: get_weather({json.dumps(arguments)})")


PERSON_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "languages": {"type": "array", "items": {"type": "string"}}},
    "required": ["name", "age", "languages"],
    "additionalProperties": False,
}


def _matches_person(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"name", "age", "languages"}
        and isinstance(value["name"], str)
        and isinstance(value["age"], int)
        and not isinstance(value["age"], bool)
        and isinstance(value["languages"], list)
        and all(isinstance(item, str) for item in value["languages"])
    )


def probe_json_schema(runtime: Runtime, model: str) -> Outcome:
    """``response_format: json_schema`` returns JSON that matches the schema."""
    response = _chat(
        runtime,
        model,
        "Invent a software developer: their name, age and the programming languages they use.",
        response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON_SCHEMA, "strict": True}},
    )
    if response.is_error:
        return _error(response)
    content = str(_message(response).get("content") or "").strip()
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return Outcome(Verdict.NOT, f"not JSON: {content[:120]!r}")
    if not _matches_person(value):
        return Outcome(Verdict.PARTIAL, f"JSON, but not the schema: {content[:120]}")
    return Outcome(Verdict.WORKS, f"matches the schema: {content[:120]}")


def probe_anthropic_api(runtime: Runtime, model: str) -> Outcome:
    """An Anthropic Messages API request (``/v1/messages``) is answered in Anthropic's shape."""
    response = runtime.send(
        "POST",
        "/v1/messages",
        {"model": model, "max_tokens": PROBE_MAX_TOKENS, "messages": [{"role": "user", "content": "Reply with the single word: ready"}]},
    )
    if response.is_error:
        return _error(response)
    try:
        body = response.json()
        text = "".join(block.get("text", "") for block in body["content"] if block.get("type") == "text")
    except (ValueError, KeyError, TypeError):
        return Outcome(Verdict.PARTIAL, f"answered, but not in the Anthropic shape: {response.text[:160]}")
    if body.get("type") != "message" or not text.strip():
        return Outcome(Verdict.PARTIAL, f"Anthropic shape without text: {json.dumps(body)[:160]}")
    return Outcome(Verdict.WORKS, f"/v1/messages answered {text.strip()[:40]!r}")


def probe_embeddings(runtime: Runtime, model: str) -> Outcome:
    """``/v1/embeddings`` returns a vector for the chat model (no separate embedding model is set up)."""
    response = runtime.send("POST", "/v1/embeddings", {"model": model, "input": "on-premise inference"})
    if response.is_error:
        return _error(response)
    try:
        vector = response.json()["data"][0]["embedding"]
    except (ValueError, KeyError, IndexError, TypeError):
        return Outcome(Verdict.PARTIAL, f"answered without an embedding: {response.text[:160]}")
    if not isinstance(vector, list) or len(vector) < 8 or not all(isinstance(x, int | float) for x in vector):
        return Outcome(Verdict.PARTIAL, f"embedding is not a numeric vector: {str(vector)[:80]}")
    return Outcome(Verdict.WORKS, f"a {len(vector)}-dimensional vector")


FEATURES = [
    Feature("openai_api", "OpenAI API", probe_openai_api),
    Feature("tool_calling", "Tool calling", probe_tool_calling),
    Feature("json_schema", "JSON-schema output", probe_json_schema),
    Feature("anthropic_api", "Anthropic API", probe_anthropic_api),
    Feature("embeddings", "Embeddings", probe_embeddings),
]
"""Not probed yet (#12, after the presentation): image input, and for LocalAI image
generation, speech-to-text and text-to-speech."""


def plan(runtimes: Sequence[Runtime], model: str) -> list[PlannedConfiguration]:
    """The Run plan for the Run monitor: per Runtime, one Work item per feature."""
    return [
        PlannedConfiguration(
            id=runtime.name,
            settings={"kind": "features", "model": model, "runtime": runtime.name, "thinking_mode": "off",
                      "max_tokens": PROBE_MAX_TOKENS},
            items=[f.name for f in FEATURES],
            item_estimate_seconds=PROBE_ESTIMATE_SECONDS,
        )
        for runtime in runtimes
    ]


def probe_all(
    runtimes: Sequence[Runtime],
    model: str,
    progress: Callable[[str], None] = lambda line: None,
    session: MeasurementSession | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, dict[str, Outcome]]:
    """Every feature on every Runtime, as outcomes by Runtime and feature name.

    With a ``session``, each probe is a Work item of the Run monitor's contract.
    """
    matrix: dict[str, dict[str, Outcome]] = {}
    for runtime in runtimes:
        if session:
            session.event("configuration_started", configuration=runtime.name, runtime_version=runtime.version())
        row: dict[str, Outcome] = {}
        for feature in FEATURES:
            if session:
                session.event("item_started", configuration=runtime.name, item=feature.name)
            started = clock()
            try:
                outcome = feature.probe(runtime, model)
            except RuntimeUnavailable:
                raise
            except Exception as error:  # a probe must never stop the others
                outcome = Outcome(Verdict.NOT, f"probe failed: {type(error).__name__}: {error}"[:200])
            row[feature.name] = outcome
            if session:
                session.item_finished(
                    runtime.name,
                    feature.name,
                    seconds=round(clock() - started, 3),
                    metrics={"works": outcome.verdict is Verdict.WORKS, "partial": outcome.verdict is Verdict.PARTIAL},
                )
            progress(f"{runtime.name} {feature.title}: {outcome.verdict} ({outcome.evidence})")
        matrix[runtime.name] = row
    return matrix


def result_document(
    matrix: dict[str, dict[str, Outcome]],
    model: str,
    machine: MachineDescription,
    runtime_versions: dict[str, str | None],
    now: datetime,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "feature-matrix",
        "started_at": now.isoformat(),
        "model": model,
        "machine": machine_field(machine, runtime_versions),
        "features": {f.name: f.title for f in FEATURES},
        "results": {
            runtime: {name: {"verdict": o.verdict.value, "evidence": o.evidence} for name, o in row.items()}
            for runtime, row in matrix.items()
        },
    }


def result_name(now: datetime) -> str:
    return f"{stamp(now)}-feature-matrix.json"


RUNTIME_TITLES = {"localai": "LocalAI", "ollama": "Ollama", "vllm": "vLLM"}
MARKS = {"works": "✅ works", "partial": "⚠️ partial", "not": "❌ not"}


def markdown(document: dict[str, Any]) -> str:
    """``docs/feature-matrix.md`` from one feature-matrix result file."""
    runtimes = list(document["results"])
    versions = document["machine"].get("runtime_versions", {})
    header = "| Feature | " + " | ".join(
        f"{RUNTIME_TITLES.get(r, r)} {versions.get(r) or ''}".strip() for r in runtimes
    ) + " |"
    lines = [
        "# Runtime feature matrix",
        "",
        "<!-- Generated by `uv run harness features`; do not edit by hand. -->",
        "",
        f"Probed {document['started_at'][:10]} with `{document['model']}` on `{document['machine']['machine_id']}`, "
        "Thinking mode off. Each verdict comes from one automated probe (`src/harness/features.py`); "
        "the evidence is what the Runtime answered.",
        "",
        header,
        "|---|" + "---|" * len(runtimes),
    ]
    for name, title in document["features"].items():
        cells = [MARKS.get(document["results"][r][name]["verdict"], "?") for r in runtimes]
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines += ["", "## Evidence", ""]
    for runtime in runtimes:
        lines.append(f"**{RUNTIME_TITLES.get(runtime, runtime)}**")
        lines.append("")
        for name, title in document["features"].items():
            entry = document["results"][runtime][name]
            lines.append(f"- {title}: {entry['verdict']}: {entry['evidence']}")
        lines.append("")
    lines += [
        "Embeddings are probed with the chat model. Neither Runtime is set up with an embedding model here, "
        "so a `not` means not configured in this project, not that the Runtime cannot serve embeddings.",
        "",
        "Not probed yet: image input, and for LocalAI image generation, speech-to-text and text-to-speech (#12).",
        "",
    ]
    return "\n".join(lines)
