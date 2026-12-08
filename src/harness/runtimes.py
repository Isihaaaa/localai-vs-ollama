"""Adapters for the Runtimes, reached through their OpenAI-compatible API.

Chat goes through ``/v1/chat/completions`` on both. Version and model
unloading use each Runtime's own endpoints.
"""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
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

    def stream_chat(
        self, model: str, prompt: str, reasoning_effort: str, sampling: SamplingProfile, max_tokens: int
    ) -> Iterator[dict[str, Any]]:
        """One chat request streamed: yields each server-sent chunk as it arrives (``speed``)."""
        request = self._chat_request(model, prompt, reasoning_effort, sampling)
        request.update(max_tokens=max_tokens, stream=True, stream_options={"include_usage": True})
        url = f"{self._base_url}/v1/chat/completions"
        try:
            with self._http.stream("POST", url, json=request) as response:
                if response.is_error:
                    response.read()
                    raise RuntimeRequestFailed(
                        f"{self.name} streaming chat failed with HTTP {response.status_code}: {response.text[:300]}",
                        status_code=response.status_code,
                    )
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        return
                    yield json.loads(data)
        except httpx.TimeoutException as error:
            raise RuntimeTimeout(f"{self.name} streaming chat timed out ({type(error).__name__}).") from error
        except httpx.TransportError as error:
            raise RuntimeUnavailable(f"{self.name} at {self._base_url} is not reachable ({error}).") from error

    def send(self, method: str, path: str, body: dict[str, Any] | None = None) -> httpx.Response:
        """One raw request, error statuses included, for the feature probes (``features``)."""
        return self._request(method, path, check=False, json=body)

    @abstractmethod
    def unload(self, model: str) -> None:
        """Free the model's memory so the next Runtime has the VRAM to itself."""

    def _request(self, method: str, path: str, *, check: bool = True, **kwargs: Any) -> httpx.Response:
        try:
            response = self._http.request(method, f"{self._base_url}{path}", **kwargs)
        except httpx.TimeoutException as error:
            raise RuntimeTimeout(
                f"{self.name} {method} {path} timed out ({type(error).__name__})."
            ) from error
        except httpx.TransportError as error:
            raise RuntimeUnavailable(
                f"{self.name} at {self._base_url} is not reachable ({error}). "
                "Is it running? Check `docker compose ps`."
            ) from error
        if check and response.is_error:
            raise RuntimeRequestFailed(
                f"{self.name} {method} {path} failed with HTTP {response.status_code}: "
                f"{response.text[:500]}. Check `docker compose logs {self.name}`.",
                status_code=response.status_code,
            )
        return response


class LocalAI(Runtime):
    name = "localai"
    _version_path = "/version"

    def unload(self, model: str) -> None:
        self._request("POST", "/backend/shutdown", json={"model": model})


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
