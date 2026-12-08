"""The Runtimes' model configs must match what the harness records in result files.

Ollama's OpenAI-compatible endpoint ignores ``top_k``, ``min_p`` and
``repeat_penalty`` in a request, so those come from its Modelfile. They are
pinned in both configs of every Model, and must equal what every Sampling
profile of that Model records.
"""

import re

import pytest

from harness.machine import REPO_ROOT
from harness.models import MODELS, Model
from harness.runtimes import CONTEXT_WINDOW

PINNED_IN_CONFIGS = ("top_k", "min_p", "repeat_penalty")


def localai_settings(model: Model) -> dict[str, float]:
    """The numeric ``key: value`` lines of the LocalAI model YAML, at any indentation."""
    text = (REPO_ROOT / "docker" / "localai" / f"{model.name}.yaml").read_text(encoding="utf-8")
    return {k: float(v) for k, v in re.findall(r"^\s*(\w+):\s*(-?[\d.]+)\s*$", text, re.MULTILINE)}


def localai_model_file(model: Model) -> str:
    text = (REPO_ROOT / "docker" / "localai" / f"{model.name}.yaml").read_text(encoding="utf-8")
    [name] = re.findall(r"^\s*model:\s*(\S+)\s*$", text, re.MULTILINE)
    return str(name)


def ollama_modelfile(model: Model) -> str:
    return (REPO_ROOT / "docker" / "ollama" / model.ollama_modelfile).read_text(encoding="utf-8")


def ollama_parameters(model: Model) -> dict[str, float]:
    return {
        k: float(v)
        for k, v in re.findall(r"^PARAMETER\s+(\w+)\s+(-?[\d.]+)\s*$", ollama_modelfile(model), re.MULTILINE)
    }


MODEL_PARAMS = pytest.mark.parametrize("model", MODELS.values(), ids=lambda m: m.name)


@MODEL_PARAMS
def test_both_runtimes_load_the_same_model_file(model: Model) -> None:
    assert localai_model_file(model) == model.model_file
    assert re.search(rf"^FROM /models/{re.escape(model.model_file)}$", ollama_modelfile(model), re.MULTILINE)


@MODEL_PARAMS
def test_both_runtimes_load_the_model_with_the_recorded_context_window(model: Model) -> None:
    assert localai_settings(model)["context_size"] == CONTEXT_WINDOW
    assert ollama_parameters(model)["num_ctx"] == CONTEXT_WINDOW


@MODEL_PARAMS
def test_both_runtimes_pin_the_sampling_settings_a_request_cannot_set_on_ollama(model: Model) -> None:
    localai, ollama = localai_settings(model), ollama_parameters(model)

    for profile in model.profiles.values():
        fields = profile.request_fields()
        for name in PINNED_IN_CONFIGS:
            assert localai[name] == fields[name], f"LocalAI {name}"
            assert ollama[name] == fields[name], f"Ollama {name}"


@MODEL_PARAMS
def test_compose_fetches_every_model_file(model: Model) -> None:
    compose = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert f"MODEL_FILE: {model.model_file}" in compose
    assert f"docker/localai/{model.name}.yaml:/models/{model.name}.yaml:ro" in compose
