# gpt-oss: Thinking mode off is its lowest reasoning effort

gpt-oss-20b, the second Model (#29), cannot switch reasoning off: it reasons at low, medium or high effort, and neither OpenAI's model card nor the Runtimes offer an "off". We still run it in both Thinking modes, so that its results sit in the same table as the Core model's. Thinking mode on sends `reasoning_effort: "high"`, as for Qwen3.5. Thinking mode off sends `"low"`. Every result file records the effort actually sent (`reasoning_effort`) next to `thinking_mode`, and the Reasoned answer count will be close to every answer for gpt-oss with Thinking mode off. Read "off" for gpt-oss as "the least reasoning this Model can do", not as an answer without reasoning. Never compare it with Qwen3.5's off as if they were the same setting.

Its `vendor` Sampling profile is OpenAI's recommendation: `temperature 1.0, top_p 1.0` and nothing else. So `top_k` is 0 (off), `min_p` is 0, and there are no presence or repetition penalties (llama.cpp's gpt-oss guide warns against them). The profile is pinned on both Runtimes as [ADR-0003](0003-pinned-sampling-profiles.md) describes, in `docker/localai/gpt-oss-20b.yaml` and `docker/ollama/gpt-oss-20b.Modelfile`. The Model file is the MXFP4 GGUF the model was released in (`ggml-org/gpt-oss-20b-GGUF`), not a further quantization, and both Runtimes load the same file.

## Consequences

- The run id of a gpt-oss run includes the reasoning effort, because it differs from Thinking mode's usual value. Core model run ids are unchanged, because their effort is the usual one.
- The context window, `max_tokens` and scoring stay the same as for the Core model, so a Benchmark's numbers for the two Models differ only in the Model, its Sampling profile and what Thinking mode means for it.
- Should a Runtime leave gpt-oss's harmony format in the answer text instead of splitting the reasoning out, only the `final` channel is scored, and the `analysis` channel counts as reasoning for the Reasoned count. An answer cut off before its `final` channel has no answer.
