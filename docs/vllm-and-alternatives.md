# vLLM and its alternatives

Context for the outlook slides of the 2026-12-10 presentation. It covers how vLLM works, where it helps and where it does not for a setting like ours, what the main alternatives are, and what public benchmarks say. Every number comes with its source, date and setup. Sources are marked as follows:

- **[vendor]**: the publisher sells a product built on one of the engines compared.
- **[secondary]**: we know the numbers only from someone else's report.
- **[unverified]**: we could not open the page ourselves.

Sources were last checked on 2026-12-08.

## How vLLM works

- **PagedAttention.** The KV cache is stored in fixed-size blocks that need not be contiguous in memory, much like virtual-memory pages. A request takes blocks as it grows, and requests with the same prefix can share blocks. Memory is barely fragmented, so many more sequences fit in the same VRAM ([Kwon et al., SOSP 2023, arXiv 2309.06180](https://arxiv.org/abs/2309.06180)).
- **Continuous batching.** The scheduler adds new requests to the running batch at every decode step. It does not wait for a whole batch to finish first. This is why throughput grows with the number of concurrent users.
- **Automatic prefix caching.** KV blocks of a prompt prefix seen before (a system prompt, a shared document) are reused instead of recomputed.
- **OpenAI-compatible server.** `vllm serve` exposes `/v1/chat/completions`. Our harness therefore talks to vLLM, LocalAI and Ollama through the same client (see `Vllm` in `src/harness/runtimes.py`).

## Strengths

- **Throughput under concurrent load.** It is the engine's main design goal; see the public numbers below.
- **Multi-GPU.** Supports tensor and pipeline parallelism across GPUs and nodes.
- **Server-grade quantizations.** Supports FP8, AWQ, GPTQ, and compressed-tensors checkpoints such as W4A16. That is the format we serve: `RedHatAI/Qwen3.5-9B-quantized.w4a16` (PR #40).
- **The de facto default for self-hosted serving.** Hugging Face itself now points new TGI users to vLLM and SGLang (see TGI below).

## Weaknesses in our setting

- **Officially Linux only.** The vLLM GPU install docs say Windows is not supported natively. The supported routes are WSL or Docker on WSL2; native Windows builds exist only as unofficial community forks ([vLLM GPU installation](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/); [Docker blog, vLLM on Windows](https://www.docker.com/blog/docker-model-runner-vllm-windows)). Our dev machine runs it through Docker Desktop on WSL2.
- **GGUF support is experimental.** The vLLM docs (page dated 2026-06-12) call GGUF support "highly experimental and under-optimized". Support has also moved out of core into a separate `vllm-gguf-plugin`. The docs advise passing the base model's tokenizer rather than converting the one inside the GGUF file ([vLLM GGUF docs](https://docs.vllm.ai/en/stable/features/quantization/gguf/)). This means vLLM cannot serve the same file as LocalAI and Ollama (Q4_K_M GGUF). Our vLLM numbers therefore come from a different Model file and a different Quantization; see the caveat below.
- **Built for weights that fit in VRAM.** vLLM pre-allocates most of the GPU memory for weights plus KV cache (`--gpu-memory-utilization`, 0.85 in our compose file). It has a CPU-offload switch (`--cpu-offload-gb`), but it is not the path the engine is tuned for. llama.cpp-based engines, by contrast, split layers between GPU and CPU routinely. We found no verified public measurement of vLLM against llama.cpp with offload on gpt-oss-20b. So this point stays qualitative here and comes with no number. It matters because gpt-oss-20b does not fit in our 16 GB card fully, and there is no vLLM build of it in our setup (the CLI refuses it).
- **Little gain for a single user.** At concurrency 1 the engines are close; see the numbers below.
- **More knobs to operate.** Memory utilisation, max model length, max sequences, the reasoning parser and the chat-template switches all have to be tuned. vLLM also cannot run beside LocalAI or Ollama on our card: it takes the VRAM they need.

## What public benchmarks say

### Single user: the engines are close

| Source | Date | Setup | vLLM | llama.cpp | Ollama |
|---|---|---|---|---|---|
| ComputingForGeeks | measured Oct 2026 | RTX 4090 24 GB, Qwen3.8-27B 4-bit¹ | 54.3 tok/s | 49.5 | 39.9² |
| ComputingForGeeks | measured Oct 2026 | L40S 48 GB, same model | 43.7 | 39.1 | 20.0² |
| ComputingForGeeks | measured Oct 2026 | RTX 5090 32 GB, same model | 85.7 | 77.8 | 76.8² |
| Red Hat **[vendor]** | 2026-06-15 | H200, Llama 3.1 8B 16-bit | "comparable rate" to llama.cpp at 1 request (no number in the text) | | |

Sources: [ComputingForGeeks, Ollama vs vLLM vs llama.cpp](https://computingforgeeks.com/ollama-vs-vllm-vs-llama-cpp/) (Josphat Mutai, page updated 2026-12-07; vLLM 0.31.0, llama.cpp v0.6.0, Ollama 0.35.1, Ubuntu 24.04, CUDA 13.2; prompt 474 tokens, output 256, temperature 0, medians); [Red Hat, llama.cpp vs vLLM](https://developers.redhat.com/articles/2026/06/15/llamacpp-vs-vllm-choosing-right-local-llm-inference-engine) (Cedric Clyburn, GuideLLM, 1–64 users).

¹ Each engine ran its own 4-bit format:

- llama.cpp: unsloth UD-Q4_K_M GGUF;
- Ollama: the library Q4_K_M build;
- vLLM: RedHatAI INT4 W4A16.

² Ollama with its draft model (speculative decoding) off. With its default MTP draft on, Ollama is faster at concurrency 1: 76.2 tok/s on the 4090, 57.3 on the L40S and 129.7 on the 5090. vLLM with MTP on gives 135.3 on the 5090. The article's own text gives slightly different numbers in places than its table (Ollama on the 4090: 39.1 vs 39.9; vLLM on the 5090: 82 vs 85.7).

On the 4090 and 5090, llama.cpp is within about 10% of vLLM at concurrency 1. Ollama is within about 10% only on the 5090. The 4090 and L40S gaps are put down to Ollama's bundled runner, not the method: the article calls the L40S cause established and the 4090 cause "likely, but not proven".

### Under concurrency: vLLM scales, Ollama largely serializes, llama.cpp is in between

| Source | Date | Setup | Result |
|---|---|---|---|
| ComputingForGeeks | Oct 2026 | RTX 5090, 32 concurrent requests | aggregate vLLM 936 tok/s, llama.cpp 369, Ollama 74; TTFT 2.3 s / 6.6 s / 54.1 s |
| ComputingForGeeks | Oct 2026 | L40S, 32 concurrent | vLLM 554, llama.cpp 241, Ollama 20; TTFT 3.0 s / 6.4 s / 200.3 s |
| Red Hat **[vendor]** | 2025-08-08 | A100 40 GB, Llama 3.1 8B unquantized, vLLM 0.9.1 vs Ollama 0.9.2, GuideLLM, 1–256 users | peak throughput vLLM 793 tok/s vs Ollama 41 tok/s; P99 latency 80 ms vs 673 ms at peak; Ollama flat even with `OLLAMA_NUM_PARALLEL=32` |
| Red Hat **[vendor]** | 2026-06-15 | H200, Llama 3.1 8B 16-bit, 64 users | vLLM about 44× the tokens/s of llama.cpp; llama.cpp P99 TTFT above 3 minutes |

Sources:

- [Red Hat, Ollama vs vLLM deep dive](https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking) (Harshith Umesh, last updated 2026-07-13).
- The Red Hat llama.cpp article and the ComputingForGeeks article listed under the single-user table.

The two Red Hat benchmarks are run on data-center GPUs with 16-bit weights, a setting that favours vLLM. The second article says itself that it is "a production-serving comparison, not a general statement that one engine is better". Red Hat sells a vLLM-based inference server, and both articles point to it.

In the ComputingForGeeks test Ollama did not batch at all: its log says the model does not support parallel requests and forces one slot. Its TTFT on the 4090 grew linearly with load: 10 s at 4 requests, 23 s at 8, 49 s at 16 and 101.7 s at 32.

### Tight VRAM on a consumer card: the lead shrinks

These figures are from ComputingForGeeks (Oct 2026), RTX 4090 24 GB, with the same model as above.

- **vLLM.** It had room for only about 17,294 tokens of KV cache, which is 4.22 requests of 4,096 tokens at once. Its aggregate throughput plateaued at about 300 tok/s from 8 requests on.
- **llama.cpp.** It reached 306 tok/s at 32 requests, slightly ahead of vLLM. Its default `-c 131072 -np 32` ran out of memory, so the run used `-c 32768`.
- **vLLM with MTP.** It did not start at all: it needed 0.93 GiB of KV cache and only 0.52 GiB was left.

Our own card has 16 GB, which is tighter still.

### Other sources not used for numbers

- **Ringarc Labs on a 16 GB desktop card** (Gemma 4 12B, RTX 5070 Ti), via [levelup.gitconnected.com](https://levelup.gitconnected.com/dont-use-ollama-in-production-try-these-inference-engines-0b74b579f592). **[secondary] [unverified]**: we know it only second-hand, and the page refused our fetch (HTTP 403). It is not used for any number here.
- **gpt-oss-20b with RAM offload.** We found no primary, verifiable measurement of vLLM against llama.cpp/Ollama with offload for this model. The weakness is stated qualitatively above.

## Our own numbers (dev machine, RTX 3080 Laptop 16 GB)

| Measurement | Date | Setup | Result |
|---|---|---|---|
| vLLM smoke test (PR #40) | 2026-12-08 | vLLM 0.34.0, `RedHatAI/Qwen3.5-9B-quantized.w4a16`, max model length 16,384, GSM8K questions 0–2 | ~42.7 tok/s for a single request; 84,728 tokens of KV cache (5.17× concurrency at 16k) |
| Speed smoke test (#10) | 2026-12-08 | Qwen3.5-9B Q4_K_M GGUF, 128 max tokens, one round per level, greedy, Thinking off | x1: LocalAI 58.1 tok/s (TTFT 0.23 s), Ollama 59.4 (0.16 s). x4 aggregate: LocalAI 141 tok/s (TTFT 0.41 s), Ollama 60.6 (3.3 s) |

**Caveat: these are not like-for-like.**

- **Different files.** vLLM serves a W4A16 checkpoint, while LocalAI and Ollama serve the Q4_K_M GGUF. These are a different Model file and a different Quantization, so vLLM's tok/s cannot be put directly beside theirs.
- **Smoke tests only.** Both rows are short smoke runs, not the full speed measurement. The full run (`uv run harness speed`, levels 1/4/8, 3 rounds, 512 tokens, plus vLLM alone) is still to come.

Even so, the shape matches the public picture:

- at concurrency 1 the engines are close;
- at 4 concurrent requests Ollama's aggregate throughput barely moves and its TTFT grows, so it serialises;
- LocalAI's llama.cpp backend batches.

## Alternatives

- **SGLang.** A serving engine from the same research community as vLLM. Its RadixAttention keeps KV caches in a radix tree and reuses shared prefixes automatically across requests, which helps chat, few-shot and agent workloads ([Zheng et al., arXiv 2312.07104](https://arxiv.org/abs/2312.07104)). It is a peer of vLLM for many-user servers.
- **TensorRT-LLM.** NVIDIA's engine. It runs on NVIDIA GPUs only and needs a per-model, per-GPU build (compile) step. It is usually the fastest on NVIDIA hardware but the heaviest to operate.
- **LMDeploy.** From the InternLM / Shanghai AI Lab team. It has its own TurboMind engine with continuous batching and strong quantized (AWQ) serving. It is a smaller ecosystem than vLLM.
- **TGI (Hugging Face Text Generation Inference).** It is in **maintenance mode**: only minor bug fixes, docs and light maintenance are accepted. Hugging Face recommends vLLM, SGLang, or llama.cpp / MLX for local use ([TGI docs](https://huggingface.co/docs/text-generation-inference/index)). The docs page carries no date. Secondary sources found by search date the switch to 2025-12-11 and say the repository was archived in March 2026. It is not a choice for new deployments.
- **llama.cpp.** A C/C++ engine with GGUF, CPU+GPU split and many backends (CUDA, Vulkan, Metal, CPU). It is the base of Ollama's runner and one of LocalAI's backends, so in our comparison it is already "under the hood" of both runtimes. Its server batches requests (`-np`), but less efficiently than vLLM at high concurrency.
- **MLX / MLC-LLM.** MLX is Apple's array framework, the usual way to run models on Apple Silicon. MLC-LLM compiles models for many targets (phones, browsers via WebGPU, desktop GPUs). Both suit edge devices and Macs, not a shared GPU server.

## Link to our project

LocalAI can already run vLLM behind the same API:

- **`vllm` backend.** It wraps the Python vLLM, with the same limits as above: Linux/CUDA and non-GGUF weights.
- **`vllm-cpp` backend** ([LocalAI docs](https://localai.io/docs/models/engines/vllm-cpp/), page dated 2026-11-14). It is the LocalAI team's C++20 reimplementation of vLLM, with no Python at inference time.
  - It has the same continuous-batching scheduler, paged KV cache and automatic prefix caching as vLLM.
  - It loads either a Hugging Face safetensors directory or a `.gguf` file.
  - It is new; the issue that opened this work calls it alpha. The page itself gives no maturity label.
  - Its prebuilt CUDA images target Blackwell GPUs only (sm_120a/sm_121a, CUDA 13). On Ampere/Ada/Hopper they fail at the first request, which rules our RTX 3080 out except through the Vulkan or CPU images.

So "LocalAI vs vLLM" is partly a false choice: LocalAI can be the API front end and model manager while vLLM (or its C++ port) does the serving.

## Positioning

| Use | Suggested engine | Why |
|---|---|---|
| Developer machine, prototype, offline demo, small team | **Ollama** or **LocalAI** | Easy setup on Windows and Mac, GGUF with CPU offload, single-user speed close to vLLM |
| Internal server with many concurrent users | **vLLM** or **SGLang** | Throughput and TTFT that scale with concurrency; multi-GPU; server-grade quantizations |
| Maximum speed on fixed NVIDIA hardware | TensorRT-LLM | At the cost of a build step and NVIDIA lock-in |
| Apple Silicon, edge devices | MLX / MLC-LLM | Native to that hardware |
