"""The Models the harness can run, and what differs per Model.

Each Model is one Model file loaded by both Runtimes under the same name.
Its configs live in ``docker/localai/<name>.yaml`` and
``docker/ollama/<ollama_modelfile>``, and ``docker-compose.yml`` downloads
its Model file.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from harness.runtimes import ThinkingMode
from harness.sampling import GREEDY, SEED, VENDOR, SamplingProfile


@dataclass(frozen=True)
class Model:
    name: str
    """The name both Runtimes serve it under, used in run ids and result file names."""
    model_file: str
    ollama_modelfile: str
    """The Modelfile under docker/ollama/ that registers the Model file in Ollama."""
    profiles: Mapping[str, SamplingProfile]
    """Sampling profiles by name; ``vendor`` is the model vendor's recommendation."""
    reasoning_efforts: Mapping[ThinkingMode, str] = field(default_factory=dict)
    """The ``reasoning_effort`` sent for a Thinking mode, where it differs from
    ``ThinkingMode.reasoning_effort`` (``high`` / ``none``)."""

    def reasoning_effort(self, mode: ThinkingMode) -> str:
        return self.reasoning_efforts.get(mode, mode.reasoning_effort)


CORE_MODEL = Model(
    name="qwen3.5-9b",
    model_file="Qwen3.5-9B-Q4_K_M.gguf",
    ollama_modelfile="Modelfile",
    profiles={"vendor": VENDOR, "greedy": GREEDY},
)


# OpenAI's recommendation (github.com/openai/gpt-oss): temperature 1.0, top_p 1.0, and
# nothing else: top_k off (0), no min_p, and no repetition penalties (llama.cpp's gpt-oss
# guide warns against them). Pinned the same way as for Qwen3.5 (ADR-0003).
def _gpt_oss_profile(name: str, temperature: float) -> SamplingProfile:
    return SamplingProfile(
        name, temperature, top_p=1.0, presence_penalty=0.0, top_k=0, min_p=0.0, repeat_penalty=1.0, seed=SEED
    )


GPT_OSS_20B = Model(
    name="gpt-oss-20b",
    model_file="gpt-oss-20b-MXFP4.gguf",
    ollama_modelfile="gpt-oss-20b.Modelfile",
    profiles={
        "vendor": _gpt_oss_profile("vendor", temperature=1.0),
        "greedy": _gpt_oss_profile("greedy", temperature=0.0),
    },
    # gpt-oss reasons at low, medium or high effort and cannot switch it off,
    # so Thinking mode off is its lowest effort, recorded as such in results.
    reasoning_efforts={ThinkingMode.OFF: "low"},
)

MODELS = {model.name: model for model in (CORE_MODEL, GPT_OSS_20B)}
