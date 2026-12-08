"""Adapters for the Runtimes, reached through their OpenAI-compatible API.

Chat goes through ``/v1/chat/completions`` on both. Version and model
unloading use each Runtime's own endpoints.
"""

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import httpx

from harness.answers import inline_reasoning
from harness.sampling import SamplingProfile

# Set by the Runtimes' model configs (docker/localai/*.yaml `context_size`,
# docker/ollama/Modelfile `num_ctx`); kept here so result files record it.
CONTEXT_WINDOW = 16_384
# Room for the reasoning within the 16k Context window. Kept at 12k (ADR-0003): the longest
# correct solution in the pilots took ~8.6k, and a reasoning loop never ends.
MAX_TOKENS = 12_000


class ThinkingMode(StrEnum):
    """Whether the model may reason before it answers.

    Always switched explicitly per request through ``reasoning_effort``,
    never left to the model's default (decided in #4). For a model whose
    thinking is on/off only, like Qwen3.5, both LocalAI and Ollama turn any
    effort level into ``enable_thinking=true`` and ``"none"`` into ``false``.
    The ``reasoned`` count in the result file shows whether a Runtime
    actually honoured the switch.
    """

    ON = "on"
    OFF = "off"

    @property
    def reasoning_effort(self) -> str:
        """The usual switch; a Model that cannot switch reasoning off overrides it (``models``)."""
        return "high" if self is ThinkingMode.ON else "none"


class RuntimeUnavailable(RuntimeError):
    """The Runtime did not answer. Check `docker compose ps` and the container logs."""


class RuntimeTimeout(RuntimeUnavailable):
    """The Runtime accepted the request but did not answer in time."""


class RuntimeRequestFailed(RuntimeError):
    """The Runtime answered with an error status."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class Runtime(ABC):
    name: str
    _version_path: str
    keeps_model_loaded = False
    """True for a Runtime that loads its one Model at start and cannot unload it (vLLM)."""

    def __init__(self, http: httpx.Client, base_url: str) -> None:
        self._http = http
        self._base_url = base_url.rstrip("/")

    def version(self) -> str | None:
        response = self._request("GET", self._version_path, check=False)
        if response.status_code != 200:
            return None
        version = response.json().get("version")
        return str(version) if version else None

    def has_model(self, model: str) -> bool:
        """Whether the Runtime is up and lists ``model`` (raises if unreachable)."""
        response = self._request("GET", "/v1/models", check=False)
        if response.status_code != 200:
            return False
        return any(entry.get("id", "").split(":")[0] == model for entry in response.json()["data"])

    def load(self, model: str) -> None:
        """Get the model into memory with a one-token request.

        Called before the timed request, so its duration measures generation
        only, not loading the Model file into VRAM.
        """
        self._request(
            "POST",
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Hi"}],
                "temperature": 0,
                "max_tokens": 1,
            },
        )

    def chat(
        self, model: str, prompt: str, reasoning_effort: str, sampling: SamplingProfile
    ) -> dict[str, Any]:
        """Send one user message and return the raw JSON response.

        ``reasoning_effort`` is how the Thinking mode is switched for this
        Model (see ``ThinkingMode`` and ``models.Model.reasoning_effort``).
        """
        request = self._chat_request(model, prompt, reasoning_effort, sampling)
        response = self._request("POST", "/v1/chat/completions", json=request)
        body: dict[str, Any] = response.json()
        return body

    def stream_chat(
        self,
        model: str,
        prompt: str,
        reasoning_effort: str,
        sampling: SamplingProfile,
        *,
        max_tokens: int,
        clock: Callable[[], float] = time.perf_counter,
    ) -> "StreamTiming":
        """Send one user message as a streamed request and time it (speed measurements, #10).

        The first token is the first chunk carrying text, answer or reasoning. The
        token count comes from the final usage chunk where the Runtime sends one,
        else from the number of chunks carrying text (llama.cpp streams one token
        per chunk).
        """
        request = self._chat_request(model, prompt, reasoning_effort, sampling)
        request.update(max_tokens=max_tokens, stream=True, stream_options={"include_usage": True})
        path = "/v1/chat/completions"
        first_token: float | None = None
        chunks = 0
        usage_tokens: int | None = None
        with self._transport_errors("POST", path):
            started = clock()
            with self._http.stream("POST", f"{self._base_url}{path}", json=request) as response:
                if response.is_error:
                    response.read()
                    self._raise_for_status("POST", path, response)
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    usage = chunk.get("usage") or {}
                    if usage.get("completion_tokens") is not None:
                        usage_tokens = int(usage["completion_tokens"])
                    if _chunk_text(chunk):
                        chunks += 1
                        if first_token is None:
                            first_token = clock()
            finished = clock()
        return StreamTiming(
            seconds=finished - started,
            time_to_first_token=None if first_token is None else first_token - started,
            completion_tokens=chunks if usage_tokens is None else usage_tokens,
            tokens_counted_from="chunks" if usage_tokens is None else "usage",
        )

    def _chat_request(
        self, model: str, prompt: str, reasoning_effort: str, sampling: SamplingProfile
    ) -> dict[str, Any]:
        return {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": MAX_TOKENS,
            "reasoning_effort": reasoning_effort,
            **sampling.request_fields(),
        }

    @abstractmethod
    def unload(self, model: str) -> None:
        """Free the model's memory so the next Runtime has the VRAM to itself."""

    def _request(self, method: str, path: str, *, check: bool = True, **kwargs: Any) -> httpx.Response:
        with self._transport_errors(method, path):
            response = self._http.request(method, f"{self._base_url}{path}", **kwargs)
        if check and response.is_error:
            self._raise_for_status(method, path, response)
        return response

    @contextmanager
    def _transport_errors(self, method: str, path: str) -> Iterator[None]:
        """Turn httpx's connection and timeout errors into the Runtime's own."""
        try:
            yield
        except httpx.TimeoutException as error:
            raise RuntimeTimeout(
                f"{self.name} {method} {path} timed out ({type(error).__name__})."
            ) from error
        except httpx.TransportError as error:
            raise RuntimeUnavailable(
                f"{self.name} at {self._base_url} is not reachable ({error}). "
                "Is it running? Check `docker compose ps`."
            ) from error

    def _raise_for_status(self, method: str, path: str, response: httpx.Response) -> None:
        raise RuntimeRequestFailed(
            f"{self.name} {method} {path} failed with HTTP {response.status_code}: "
            f"{response.text[:500]}. Check `docker compose logs {self.name}`.",
            status_code=response.status_code,
        )


class LocalAI(Runtime):
    name = "localai"
    _version_path = "/version"

    def unload(self, model: str) -> None:
        path = "/backend/shutdown"
        response = self._request("POST", path, check=False, json={"model": model})
        # 404: the model is not loaded, which is what unloading is for.
        if response.is_error and response.status_code != 404:
            self._raise_for_status("POST", path, response)


class Ollama(Runtime):
    name = "ollama"
    _version_path = "/api/version"

    def unload(self, model: str) -> None:
        self._request("POST", "/api/generate", json={"model": model, "keep_alive": 0})


class Vllm(Runtime):
    """vLLM (#30): serves a different build of the Model, so it never runs alongside the others.

    It pre-allocates most of the VRAM at startup, so LocalAI and Ollama must be stopped
    while it runs, and it keeps its one Model loaded until the container stops.
    """

    name = "vllm"
    _version_path = "/version"
    keeps_model_loaded = True

    def unload(self, model: str) -> None:
        """Nothing to do: vLLM has no unload endpoint and serves only this Model."""

    def _chat_request(
        self, model: str, prompt: str, reasoning_effort: str, sampling: SamplingProfile
    ) -> dict[str, Any]:
        request = super()._chat_request(model, prompt, reasoning_effort, sampling)
        # vLLM renders the chat template itself and does not map reasoning_effort onto
        # Qwen's switch, so the switch is passed to the template directly. The Reasoned
        # count in the result file shows whether it was honoured.
        request["chat_template_kwargs"] = {"enable_thinking": reasoning_effort != ThinkingMode.OFF.reasoning_effort}
        # vLLM's name for llama.cpp's repeat_penalty; it ignores fields it does not know.
        request["repetition_penalty"] = request.pop("repeat_penalty")
        return request


@dataclass(frozen=True)
class StreamTiming:
    """How long one streamed request took, and how many tokens it produced."""

    seconds: float
    time_to_first_token: float | None
    """None if the Runtime streamed no text at all."""
    completion_tokens: int
    """Reasoning included."""
    tokens_counted_from: str
    """``usage`` (the Runtime's own count) or ``chunks`` (one token per streamed chunk)."""

    @property
    def decode_tokens_per_second(self) -> float | None:
        """Generation speed once the first token is out: prompt processing and queueing excluded."""
        if self.time_to_first_token is None or self.completion_tokens < 2:
            return None
        decode_seconds = self.seconds - self.time_to_first_token
        return (self.completion_tokens - 1) / decode_seconds if decode_seconds > 0 else None


def _chunk_text(chunk: dict[str, Any]) -> str:
    """The text a streamed chunk carries: answer or reasoning."""
    text = ""
    for choice in chunk.get("choices") or []:
        message_delta = choice.get("delta") or {}
        text += str(message_delta.get("content") or "")
        text += str(message_delta.get("reasoning_content") or message_delta.get("reasoning") or "")
    return text


def message_content(response: dict[str, Any]) -> str:
    """The visible answer text of a chat completion response."""
    content = response["choices"][0]["message"].get("content")
    return str(content or "")


def has_reasoning(response: dict[str, Any]) -> bool:
    """Whether the model reasoned before answering, in a separate field or a ``<think>`` block."""
    message = response["choices"][0]["message"]
    separate = str(message.get("reasoning") or message.get("reasoning_content") or "")
    # With thinking off, Qwen-style chat templates can still emit an empty <think></think>.
    return bool(separate.strip()) or bool(inline_reasoning(str(message.get("content") or "")).strip())
