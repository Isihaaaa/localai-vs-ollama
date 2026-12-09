import pytest

from harness.models import CORE_MODEL, GPT_OSS_20B, MODELS, Model
from harness.runtimes import ThinkingMode
from harness.sampling import GREEDY, VENDOR


def test_the_core_model_is_the_default_and_keeps_its_settings() -> None:
    assert CORE_MODEL.name == "qwen3.5-9b"
    assert CORE_MODEL.model_file == "Qwen3.5-9B-Q4_K_M.gguf"
    assert CORE_MODEL.profiles == {"vendor": VENDOR, "greedy": GREEDY}
    assert CORE_MODEL.reasoning_effort(ThinkingMode.ON) == "high"
    assert CORE_MODEL.reasoning_effort(ThinkingMode.OFF) == "none"


def test_gpt_oss_cannot_switch_reasoning_off_so_off_means_low_effort() -> None:
    assert GPT_OSS_20B.reasoning_effort(ThinkingMode.ON) == "high"
    assert GPT_OSS_20B.reasoning_effort(ThinkingMode.OFF) == "low"


def test_gpt_oss_vendor_sampling_is_openais_recommendation_without_penalties() -> None:
    vendor = GPT_OSS_20B.profiles["vendor"]
    assert (vendor.temperature, vendor.top_p, vendor.top_k, vendor.min_p) == (1.0, 1.0, 0, 0.0)
    assert (vendor.presence_penalty, vendor.repeat_penalty) == (0.0, 1.0)
    assert vendor.seed == VENDOR.seed


@pytest.mark.parametrize("model", MODELS.values(), ids=lambda m: m.name)
def test_every_model_offers_the_same_sampling_profile_names(model: Model) -> None:
    assert set(CORE_MODEL.profiles) == set(model.profiles)


@pytest.mark.parametrize("model", MODELS.values(), ids=lambda m: m.name)
def test_all_profiles_of_a_model_agree_on_the_settings_its_runtime_configs_pin(model: Model) -> None:
    profiles = model.profiles.values()
    pinned = {(p.top_k, p.min_p, p.repeat_penalty) for p in profiles}
    assert len(pinned) == 1


def test_the_quantization_comes_from_the_gguf_name_unless_it_is_recorded() -> None:
    from harness.model_file import ModelFile

    assert ModelFile("Qwen3.5-9B-Q4_K_M.gguf", None).quantization_label() == "Q4_K_M"
    assert ModelFile("gpt-oss-20b-MXFP4.gguf", None).quantization_label() == "MXFP4"
    assert ModelFile("RedHatAI/model", None, quantization="W4A16").quantization_label() == "W4A16"
    assert ModelFile("model.bin", None).quantization_label() is None
