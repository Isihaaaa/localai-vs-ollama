# LocalAI vs Ollama

Running generative AI on-premise with **LocalAI** and **Ollama**: we compare the two Runtimes and measure how small open Models perform against the Reference model (Claude). The plan is in [`docs/plan.md`](docs/plan.md), terms in [`CONTEXT.md`](CONTEXT.md) and decisions in [`docs/adr/`](docs/adr/).

## Quick start: Windows + NVIDIA (Docker Desktop / WSL2)

This walking skeleton starts both Runtimes, sends one GSM8K problem to each, scores the answers and writes a result file to `results/<machine-id>/`.

### Prerequisites

- An NVIDIA GPU with a current **Windows** driver. Do not install a separate driver inside WSL2: the Windows driver serves WSL2 too.
- **Docker Desktop** with the WSL2 backend (Settings → General → "Use the WSL 2 based engine"). Check that containers can see the GPU:
  ```powershell
  docker run --rm --gpus all ubuntu nvidia-smi
  ```
- **uv** for the Python harness: `winget install astral-sh.uv`
- About 15 GB free disk space: ~6 GB for the Model file, plus the Runtime images.

### Run

From the repository root in PowerShell:

```powershell
# 1. Start both Runtimes. The first start downloads the Core model file (~6 GB).
docker compose up -d
docker compose logs -f model-fetch   # follow the download, Ctrl+C when it says "ready"

# 2. Check the prerequisites: Docker, GPU access, disk space, both Runtimes and the model.
uv run harness doctor

# 3. Send one GSM8K problem to each Runtime and record the result.
uv run harness skeleton
```

`harness doctor` prints a pass/fail checklist and exits non-zero if anything is missing. It also detects the platform (Windows + NVIDIA → Runtimes in Docker; macOS on Apple Silicon → Runtimes native on Metal) and the Hardware tier from the memory available to models: the VRAM of the largest GPU, or 75% of unified memory on Apple Silicon. S is below 12 GB, M up to 24 GB, L up to 48 GB, XL from 48 GB. Platform and tier are recorded in every result file's machine description.

`docker compose up -d` does all of this:

- downloads `Qwen3.5-9B-Q4_K_M.gguf` once into the shared `models` volume and records its sha256 in `.state/`;
- starts LocalAI (CUDA image), which loads the file through `docker/localai/qwen3.5-9b.yaml`;
- starts Ollama and registers the same file as `qwen3.5-9b` through `docker/ollama/Modelfile`.

Both Runtimes use the same Model file at the same 16k Context window.

The harness waits until both Runtimes list the model, then queries them **one after the other**. After each answer it unloads the model, so the two copies never share the 16 GB VRAM. It writes:

- `results/<machine-id>/<timestamp>-gsm8k-skeleton.json`: correct/incorrect per Runtime, plus the machine description (CPU, GPU, memory, OS, Runtime versions, script version) and the Model file checksum. This file is meant to be committed.
- `runs/<machine-id>/…`: the raw model responses. These stay on your machine (git-ignored); the result file holds only their checksums.

Options: `--index N` picks another GSM8K problem, `--machine-id NAME` overrides the derived machine id.

### Longer runs: resumable and fault-tolerant

```powershell
uv run harness gsm8k --count 50
```

asks both Runtimes the first 50 GSM8K test problems (`--start N` picks the first index). Which problems, which Runtimes, which Thinking mode and which Sampling profile:

- **Problems:** without options, the whole 1,319-problem test split. `--subset N` takes a fixed, reproducible subset of N problems: the split shuffled once with a fixed seed, so every machine gets the same problems, and a smaller subset is always part of a larger one. `--start N --count M` takes a contiguous range. The result file records the choice as `benchmark.selection` (`full-split`, `subset-500`, `range-0-49`).
- **Thinking mode:** switched explicitly with every request, never left to the model's default. `--thinking on` (default) sends `reasoning_effort: "high"`, `--thinking off` sends `"none"`; for an on/off-only model like Qwen3.5 both LocalAI and Ollama turn these into `enable_thinking=true/false` in the chat template. The prompt and every other setting stay the same. *Reasoned* in the results counts answers in which reasoning was actually observed: with Thinking mode off it should be 0, otherwise the Runtime ignored the switch.
- **Sampling profile:** every decoding setting is pinned, identically on both Runtimes, so neither falls back to its own defaults. `--sampling vendor` (default) is Qwen's recommendation for Qwen3.5 on reasoning tasks, the same in both Thinking modes: `temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 1.5, repeat_penalty 1.0`. `--sampling greedy` is `temperature 0, top_p 1.0, presence_penalty 0` with the rest the same. Both use a fixed seed. Why `vendor` is the default and `greedy` is kept only for comparison: [ADR-0003](docs/adr/0003-pinned-sampling-profiles.md). The harness sends the profile with every request; `top_k`, `min_p` and `repeat_penalty` are also pinned in `docker/localai/qwen3.5-9b.yaml` and `docker/ollama/Modelfile`, because Ollama's OpenAI-compatible endpoint ignores them in a request (a test keeps the three places in step). After changing those files, run `docker compose up -d --force-recreate localai ollama-model`. With `vendor` sampling the verification run on the other Runtime confirms the results statistically, not answer by answer.
- **Runtimes:** `--runtime localai` asks only that Runtime (repeat the option for several). Accuracy needs only one Runtime; the other confirms it on a subset.

Thinking mode and Sampling profile go into the run id and the result file name, so different settings never resume or overwrite each other.

**Pilot before the full-split runs:** 50 problems, Thinking mode on, one Runtime, `vendor` against `greedy`. Its results decided the default ([ADR-0003](docs/adr/0003-pinned-sampling-profiles.md)):

```powershell
uv run harness gsm8k --subset 50 --runtime localai --sampling vendor
```

```powershell
uv run harness gsm8k --subset 50 --runtime localai --sampling greedy
```

Then accuracy of the Core model on one Runtime, on the full split, in both Thinking modes:

```powershell
uv run harness gsm8k --runtime localai --thinking on
```

```powershell
uv run harness gsm8k --runtime localai --thinking off
```

Such runs can take all night, so:

- **Progress:** every answer, retry and resumed Runtime is printed with a timestamp, e.g. `21:14:03 ollama 12/50 #11: correct (20.2 s, 1158 tokens)`.
- **Resume:** progress is journaled after every answer under `runs/<machine-id>/<run-id>/`. If the run is killed (Ctrl+C, crash, reboot), run **the same command** again: finished questions are not asked again. The run id comes from the Benchmark, the model, the Model file (name and sha256), the Runtimes, the Thinking mode, the Sampling profile and the exact prompts, so different options, or a re-downloaded Model file, start a separate run.
- **Retries:** connection drops and HTTP 408/429/5xx are retried after 10, 30 and 90 seconds. A timeout is retried only once: with a fixed seed a model that does not finish within the request timeout usually does not finish on the next attempt either. A question that still fails is recorded as failed (it counts as incorrect) and the run goes on; resuming asks failed questions again. If a Runtime stays unreachable, the run stops and keeps its progress.
- **What is committed:** `results/<machine-id>/<start time>-gsm8k-qwen3.5-9b-thinking-<on|off>-<sampling profile>.json` holds the Run configuration (Model file, Thinking mode, Sampling profile with every setting, Context window, which problems) and per-Runtime aggregates and a checksum over the raw responses. The aggregates are: correct, failed (with their errors), truncated, unparseable, retries, accuracy, token counts, throughput, and the cold model load time (the first load of the run, since a resumed run can find the model still in memory). *Truncated* counts answers cut off at the token limit (`finish_reason: "length"`), typically a Thinking mode that used up its budget or got stuck in a loop. They are reported next to accuracy and **count as wrong**, even when the cut-off text happens to contain the right number: the user got no answer. *Unparseable* counts finished answers with no answer to extract (no number, no option letter); they count as wrong too. *Retries* counts attempts beyond the first, so a flaky night shows up in the results. The raw responses and the journal stay in the git-ignored `runs/`. To verify the checksum, take the answered questions in index order and hash the lines `<index> <sha256 of runs/…/<runtime>/<index>.json>\n` with sha256. The checksum only proves that the local raw responses are the ones the aggregates were computed from. It does not prove reproducibility: rerunning gives different bytes, if only because responses carry an `id` and a `created` time.

### MMLU

```powershell
uv run harness mmlu --subset 500 --runtime localai --thinking on
```

runs MMLU the same way as GSM8K: the same options (`--subset`, `--start`/`--count`, `--thinking`, `--sampling`, `--runtime`), the same journal, resume, retries and aggregates. Without options it asks the whole test split, 14,042 questions in 57 subjects. On first use the harness downloads the original release ([hendrycks/test](https://github.com/hendrycks/test), about 170 MB) and keeps its test split as `data/mmlu/test.jsonl`, subjects in alphabetical order, so a question's index is the same on every machine.

- **Scoring is generative** ([ADR-0001](docs/adr/0001-generative-scoring-for-all-benchmarks.md)): the prompt names the subject, lists the options A–D and asks for a final line `Answer: <letter>`. The harness takes the letter from the last `Answer: C` (also `**Answer:** (C)`, `Answer: Option C`, `The answer is C`, `The correct option is C`, `\boxed{C}`), so a corrected answer wins, or from a last line that is only a letter (`C`, `(C)`, `C. Paris`), never from the thinking. An answer with no clear letter is *unparseable* and counts as wrong: a hedge (`Answer: A or B`, `A/B`), options merely repeated at the end, or no letter at all. The result lists their indices in `unparseable_indices`, to look up in `runs/`.
- **Per-subject accuracy:** each Runtime's result has `subjects`, with questions, correct and accuracy for every subject asked, next to the overall accuracy. On a subset some subjects get only a few questions, so their accuracy is noisy; compare subjects on the full split.
- **Our numbers are not the model card's.** Model cards usually report MMLU with log-likelihood scoring (lm-evaluation-harness) or with few-shot prompts; we score zero-shot and generatively, because the Reference model's API returns no token probabilities. Absolute accuracy can differ by several points: **compare the ranking of Models** against published results, not the values.

### HumanEval+ (Python)

```powershell
uv run harness humaneval-python --runtime localai --thinking off
```

asks the model to complete each of the 164 HumanEval problems and runs its code against the problem's tests; a problem counts as solved only if every test passes. With one answer per problem, each Runtime's `accuracy` in the result file is **pass@1**, and the command prints it per Run configuration. Options, journal, resume, retries and aggregates are the same as for GSM8K. On first use the harness downloads [EvalPlus](https://github.com/evalplus/humanevalplus_release)'s HumanEval+ v0.1.10 in the original format (about 1.3 MB), whose tests add EvalPlus's extra inputs to the original ones, and keeps it as `data/humaneval-python/test.jsonl`, so a problem's index is its HumanEval number.

- **The code runs in a sandbox:** every solution runs in a fresh Docker container (`docker/humaneval-sandbox`: Python 3.12 with numpy, which the tests use to compare floats) with no network, no capabilities, a read-only file system apart from a small `/tmp`, 1 GB of memory, one CPU, at most 128 processes and a time limit of 30 s for all of a problem's tests. Nothing from the host is mounted; the program comes in on stdin. The harness builds the image on first use (it needs the internet once, like the dataset); after that it works offline. Docker is needed on macOS too: there the Runtimes run natively, but the sandbox still runs in a container.
- **A broken or hanging solution cannot stop the run:** code that does not compile, fails a test, runs out of memory or prints without end counts as wrong, and one that runs past the time limit (even one that ignores the stop signal) is stopped and counts as wrong. A solution passes only if its program prints, after the last test, a marker that is new for every run: code that calls `sys.exit(0)` before the tests does not pass. Only a sandbox that cannot run even an empty program (Docker stopped) stops the run, which keeps its progress: start Docker and run the same command again. On Ctrl+C the running container is killed too.
- **The time limit is fixed, not scaled per machine:** 30 s for all of a problem's tests, where the slowest canonical solution needs about 10 s on the RTX 3080 laptop's CPU. On a much slower machine a correct but slow solution could time out; EvalPlus scales its limits to each problem's canonical time instead.
- **Scoring is generative** ([ADR-0001](docs/adr/0001-generative-scoring-for-all-benchmarks.md)): the prompt shows the function's signature and docstring and asks for the complete function in one ```` ```python ```` block. The harness takes the last code block that defines the function (so a usage example after it, or an earlier attempt, does not count), else the last code block, never code from the thinking. The code goes after the problem's own prompt, so its imports and helper functions are there. An answer with no code is *unparseable*. The journal keeps each answer's verdict (`passed`, `timeout`, or `failed:` and the last error line) as its extracted answer.
- **One repaired test:** in the release, HumanEval/32 (`find_zero`) calls its checker with the arguments swapped, so no solution, not even the canonical one, can pass. The harness repairs it when it converts the release: the candidate still runs on all 886 inputs, but its root is checked (|poly(x)| ≤ 1e-4) only on the 293 inputs whose coefficients are within the original HumanEval's range of ±10. On EvalPlus's extreme inputs (coefficients up to ~2·10⁹) no double-precision root meets that bound, the canonical solution's included. The other 163 canonical solutions pass the release's tests unchanged in the sandbox, the slowest in about 10 s.
- **In the Run monitor** each problem shows the phases *generation* and *test execution*, and the settings name the metric and the sandbox.
- **The sandbox image is pinned:** `docker/humaneval-sandbox` starts from Python 3.12.16 by digest with numpy 2.2.6, tagged `localai-vs-ollama/humaneval-sandbox:2`.

### HumanEval in Kotlin, C# and TypeScript

```powershell
uv run harness humaneval-kotlin --runtime localai --thinking off
```
```powershell
uv run harness humaneval-csharp --runtime localai --thinking off
```
```powershell
uv run harness humaneval-typescript --runtime localai --thinking off
```

ask the same HumanEval problems in the firm's languages, each its own Benchmark with its own result file next to `humaneval-python`'s, and work exactly like it: the same options, journal, resume, sandbox isolation and limits, end marker, phases in the Run monitor and **pass@1** as each Runtime's `accuracy`. A problem counts as solved only if its program compiles and every test passes; a compile or type error counts as wrong, like a failing test. `harness reference humaneval-kotlin` (and the others) asks a Reference model the same way, and `harness charts` draws every language as its own panel after Python.

| Benchmark | Problems | Source (pinned revision, checked by sha256) | Toolchain in the sandbox (base image pinned by digest) | Time limit |
|---|---|---|---|---|
| `humaneval-kotlin` | 161 | [JetBrains/Kotlin_HumanEval](https://huggingface.co/datasets/JetBrains/Kotlin_HumanEval) | Kotlin 2.5.0 compiler (checked by sha256) on Temurin JDK 21.0.13 | 60 s |
| `humaneval-csharp` | 158 | [MultiPL-E](https://huggingface.co/datasets/nuprl/MultiPL-E) `humaneval-cs` | .NET SDK 10.0.405, C# `latest`, `DEBUG` defined | 30 s |
| `humaneval-typescript` | 159 | [MultiPL-E](https://huggingface.co/datasets/nuprl/MultiPL-E) `humaneval-ts` | TypeScript 7.0.2 on Node.js 24.24.0, type-checked as MultiPL-E does (`--strict false`) | 30 s |

- **Splits:** on first use the harness downloads the dataset's Parquet file at a pinned revision, refuses it if its sha256 differs, and keeps it as `data/humaneval-LANGUAGE/test.jsonl`, ordered by HumanEval number with the task id `HumanEval/N`. Kotlin_HumanEval leaves out HumanEval/32, 38 and 50 (find_zero, decode_cyclic, decode_shift) and numbers the rest on over the gaps (its `HumanEval_kotlin/50` is HumanEval/53, `add`): the harness gives each problem its HumanEval number back as its task id. MultiPL-E could not translate the tests of a few problems (C#: 32, 38, 50, 103, 125, 137; TypeScript: 32, 38, 50, 137, 148). So outside Python a problem's index is its position in the split, and the task id `HumanEval/N` is what names the same problem across languages.
- **Toolchain images:** `docker/humaneval-kotlin`, `docker/humaneval-csharp` and `docker/humaneval-typescript`, tagged `localai-vs-ollama/humaneval-LANGUAGE:1` and built on first use (it needs the internet once). Each has a `run-solution` script that compiles the program from stdin in `/tmp` and runs it. Compiling counts in the time limit: kotlinc takes about 8 s on the sandbox's one CPU, hence Kotlin's 60 s; C# calls the compiler directly, without MSBuild, about 1 s; TypeScript about 0.5 s. All 161 canonical Kotlin solutions pass in the sandbox; MultiPL-E has no canonical solutions, so for C# and TypeScript every problem's program was checked to compile with its tests.
- **What the program is:** the prompt shows the problem's own prompt and asks for the complete function (C#: the complete class `Problem`) in one ```` ```kotlin ````, ```` ```csharp ```` or ```` ```typescript ```` block, without a `main` or tests. Kotlin and TypeScript: the solution, then the problem's tests (Kotlin's `main`, TypeScript's `test()`). C#: the problem's `using` directives and the answer's own, the answer's class as one part of `partial class Problem`, and the tests' `Main` as its other part, so the tests call the method as written; a method without its class is put into one. An answer with only the function's body continues the prompt's signature. The marker is printed after the last test.
- **One repair for C#:** MultiPL-E's C# tests compare results with `Equals`, which compares a `List` or `Dictionary` by reference, so the 45 problems that return one could never pass, not even with a correct solution. The harness rewrites each `Debug.Assert(actual.Equals(expected))` into an element-by-element comparison of collections and tuples (`HarnessEquality.Same`, added to every C# program) when it converts the split, and refuses a split whose comparisons have another shape. Kotlin's tests compare lists by value already; TypeScript's use `assert.deepEqual`.
- **Code in another language does not count:** only code blocks tagged with the language (or untagged) are read, so a Python sketch before the Kotlin answer is ignored, and an answer with Python code alone is *unparseable*. The journal's verdict is the error line that matters (the compiler's message, the failed assertion or exception), not the stack frame after it.

### A second Model: gpt-oss-20b

```powershell
docker compose --profile gpt-oss-20b up -d
```

downloads gpt-oss-20b once (`gpt-oss-20b-MXFP4.gguf` from `ggml-org/gpt-oss-20b-GGUF`, about 12 GB, into the shared `models` volume) and registers it in Ollama. LocalAI loads it from `docker/localai/gpt-oss-20b.yaml`. Without the profile nothing about it is downloaded. Then `--model` picks it on `gsm8k` and `mmlu`; the default stays the Core model:

```powershell
uv run harness gsm8k --model gpt-oss-20b --subset 50 --runtime localai
```

- **Thinking mode:** gpt-oss cannot switch reasoning off. `--thinking on` sends `reasoning_effort: "high"`, `--thinking off` sends `"low"`, the least it can do. The result file records the effort actually sent as `reasoning_effort`, and the Reasoned count shows that it still reasons. See [ADR-0004](docs/adr/0004-gpt-oss-thinking-mode-off-is-low-effort.md).
- **Sampling profile:** `vendor` is OpenAI's recommendation, `temperature 1.0, top_p 1.0` with `top_k` off and no penalties. `greedy` is the same at temperature 0. Pinned on both Runtimes like the Core model's.
- The Model name goes into the run id and the result file name, so the two Models never resume or overwrite each other's runs.

### Reference results: Claude over the Anthropic API

The same Benchmark, with the same Subset, asked of a Reference model. Needs Anthropic credentials (`ant auth login`, or set `ANTHROPIC_API_KEY`) and **costs money**: the command shows an estimate and asks before it sends anything. No GPU is used, so it can run in the daytime.

```powershell
uv run harness reference gsm8k --model claude-sonnet-5-5 --subset 200
uv run harness reference mmlu --model claude-haiku-5-5 --subset 500 --thinking off
```

- Results go to `results/reference/` and are committed, so local runs and `harness charts` use them with **no API key**. The exact model version (Models API id, display name and release date) is under `runtime_versions`, the date under `started_at`; Claude's own responses stay in `runs/reference/`.
- **Thinking mode:** on is adaptive thinking at effort `high`. Off is `between_tools` on Claude Sonnet 5.5 and `disabled` on Claude Haiku 5.5. Claude Opus 5.5 cannot switch thinking off, so off is its effort `low`, recorded as `reasoning_effort: low` (as for gpt-oss, ADR-0004).
- **Sampling:** Claude takes no sampling settings; the run records the API defaults as its `vendor` profile and sends none.
- `--yes` skips the confirmation, for an unattended run. Interrupted runs resume like local ones.
- **Prices** are kept with the date they were taken in `src/harness/reference_prices.toml`; check them before a run. The estimate uses them, and so does the Run monitor's API cost panel (cost so far and the expected total), along with the waits caused by rate limits. The command the monitor shows for resuming an interrupted reference run includes `--yes`, because the cost was already confirmed.

### A third Runtime: vLLM (outlook, not part of the comparison)

> **vLLM uses a different Model file and Quantization.** It serves `RedHatAI/Qwen3.5-9B-quantized.w4a16` (W4A16, compressed-tensors, a community quantization, not an official Qwen release), not the GGUF Q4_K_M file LocalAI and Ollama load. Its **speed is comparable**, but its **accuracy is indicative only** and outside the controlled LocalAI-vs-Ollama comparison. The charts say so wherever vLLM appears.

vLLM pre-allocates most of the VRAM, so it runs alone:

```powershell
docker compose stop localai ollama
docker compose --profile vllm up -d vllm
uv run harness gsm8k --subset 200 --runtime vllm
docker compose stop vllm
```

The first start downloads the checkpoint (~11.5 GB, the vision encoder and MTP weights included; about 40 minutes without an `HF_TOKEN`) into the `hf-cache` volume. `--runtime vllm` cannot be combined with the other Runtimes. The result file records the repo, revision and Quantization under `model_file`, and the vLLM version under `runtime_versions`. The Thinking mode is switched with `chat_template_kwargs.enable_thinking`, because vLLM does not map `reasoning_effort` onto Qwen's switch; the Reasoned count shows whether it was honoured. Only the Core model is set up for vLLM.

### Speed and resources

```powershell
uv run harness speed
uv run harness speed --runtime vllm   # alone, with LocalAI and Ollama stopped
```

measures the Core model on each Runtime in turn: model load time (unload, then a one-token request; 3 samples), then after one warm-up request, 3 rounds each of 1, 4 and 8 simultaneous streamed requests with the same ~400-word prompt, Thinking mode off, greedy decoding and at most 512 tokens. Per level it records the median aggregate throughput (`tokens_per_second`, all tokens over the round's wall time) with its spread, time to first token, per-request tok/s, the GPU's peak used memory (`nvidia-smi`, the whole card, desktop included) and the Runtime container's memory (`docker stats`). The result is a `speed-run` file under `results/`, which `harness charts` draws. Run it when nothing else uses the GPU; it takes about 10-15 minutes for both Runtimes. `--levels`, `--samples` and `--max-tokens` shorten it for a check.

### Feature matrix

```powershell
uv run harness features
```

probes each Runtime with one small request per feature (OpenAI API, tool calling, JSON-schema output, Anthropic API, embeddings), records a `works` / `partial` / `not` verdict with its evidence in a `feature-matrix` result file, and regenerates [docs/feature-matrix.md](docs/feature-matrix.md) from it. Add `--runtime vllm` (alone, with vLLM running) to probe vLLM. Takes under a minute; Thinking mode is off.

### Charts for the deck

```powershell
uv run harness charts
```

builds static images from `results/` only, with Hungarian labels, into `docs/charts/` (`--lang en` writes English ones to `docs/charts/en/`). The file names are fixed (`accuracy.png`, `thinking.png`, `truncated.png`, `speed.png`, `summary.png`), so re-running after new results updates the images a deck links to.

- Each configuration (Model, Runtime or Reference model, Thinking mode, Benchmark) is shown once, from its largest problem selection, the newest run on a tie. Ranges and the `greedy` Sampling profile are left out.
- A configuration with no data is left out, not drawn as zero; a chart with no data at all is skipped and its old image removed. Every chart names the selections and the dates of its data.
- `thinking.png` also shows the Reference models' time per question, with a footnote: it is measured in the cloud over the API, network included, so it is not the local machine's speed. `speed.png` has no Reference models: they have no speed run.
- Reference results are read from `results/reference/`, speed measurements from `kind: speed-run` files (one entry per Runtime and concurrency level: `runtime`, `concurrency`, `tokens_per_second`).
- `--machine-id` limits the local runs to one machine.

### Dashboard

```powershell
uv run harness dashboard
```

builds the interactive dashboard from `results/` only, with Hungarian labels, as one self-contained page: [docs/dashboard/index.html](docs/dashboard/index.html) (`--lang en` writes [docs/dashboard/en/index.html](docs/dashboard/en/index.html), `--out` another folder). Open it straight from disk: it needs no server and no internet, and can be sent around as one file. Re-run it after new results are merged, the same as `harness charts`.

- It shows the same Measurements as the charts (one per configuration, from its largest problem selection), from every machine side by side with the Reference models.
- Filters for Benchmark, Model, Runtime (or Reference model), Thinking mode and machine, and a metric switch: accuracy, truncated answers or time per question. The filters are kept in the address (`#thinking=off&metric=seconds`), so a view can be shared as a link to the same file.
- Sections: bars per Benchmark (hover a bar for its selection, counts and date), a table of every configuration's accuracy across the Benchmarks with the best in each column highlighted, speed at each concurrency level, and the machines' descriptions (GPU, CPU, memory, OS, Hardware tier) from their newest result file.

### Watching a run: the Run monitor

```powershell
uv run harness watch
```

opens a live, read-only view of every Measurement session on this machine at `http://127.0.0.1:8765/`: the running ones first, interrupted ones with their stop reason and the exact command that resumes them, and the completed ones. A session's page shows progress (overall, per Run configuration, per Runtime), the remaining time as a band with an expected finish time, every setting of the running Run configuration, live results, speed (tok/s, load time, per-item times), machine state over the whole session (GPU %, VRAM, temperature, power draw, RAM), the running item's elapsed time against the usual item time and the request timeout (so an item that thinks without end shows before it is cut off), the event log, and the API cost for runs that have one. It needs no internet: the page and its chart library come from the repo.

- **Separate process:** the monitor only reads the files `harness gsm8k`, `mmlu`, `reference`, `speed` and `features` write under `runs/<machine-id>/<session-id>/session/` ([contract](docs/run-monitor.md), [ADR-0005](docs/adr/0005-run-monitor-reads-a-file-contract.md)). Start and stop it whenever you like, in as many windows as you like; it never affects a Measurement session. Stopping one stays Ctrl+C, and resuming stays the same command (`speed` and `features` are not resumed: their command starts them again).
- **Remaining time:** before a Run configuration starts, its estimate comes from this machine's earlier results with the same Model file, Runtime, Thinking mode and Sampling profile, or, without such results, from a rough per-question estimate, marked *assumed*. Measured item times take over as the run goes.
- **Interrupted:** a session that has written nothing for 30 s and has not ended is shown as interrupted, e.g. after a reboot or a killed process.
- `--tui` shows a compact view in the terminal instead, in panels: the Run plan with progress bars and the remaining time per Run configuration, the running item with its phases, the key settings on one line and the live results, machine state with sparklines, and the last few events below. Enter opens a session, Esc goes back, q quits.
- `--lan` opens the web page to the local network, for a phone on the same Wi-Fi: it prints the address with a random one-time access key and a QR code. Without the key nothing is served. Windows may ask once whether Python may accept connections on private networks. Without `--lan` the page is reachable only from this machine. `--port` picks another port.
- The harness samples machine state every 5 s itself, whether a monitor watches or not (with `nvidia-smi` on Windows + NVIDIA; on macOS only RAM). The result file gets a summary as `machine_state`: mean and max GPU temperature and whether thermal throttling occurred.
- Runs started before the monitor existed are not shown; resume one with the same command and it shows up from then on, its already answered questions included.

### Offline proof and the chat demo

`docker-compose.offline.yml` runs LocalAI, Ollama and Open WebUI on an internal Docker network (`internal: true`) with no route to the internet. Open WebUI is connected to both Runtimes, and deliberately not to the Reference model. Start the normal stack once online first, so the Model files, LocalAI's llama.cpp backend and the Ollama registrations are in their volumes, and pull the two extra images while still online:

```powershell
docker compose -f docker-compose.yml -f docker-compose.offline.yml pull open-webui gateway
```

Then switch to the offline stack (this recreates the Runtime containers; the volumes stay):

```powershell
docker compose -f docker-compose.yml -f docker-compose.offline.yml up -d localai ollama open-webui gateway
```

Open WebUI is at http://localhost:3000 with no login; the Core model shows up twice, as `qwen3.5-9b` (LocalAI) and `qwen3.5-9b:latest` (Ollama). A small nginx `gateway` is the only container on a normal network too: it publishes ports 3000, 8080 and 11434 to this machine only, so the harness keeps working, and forwards nothing else. It is the one container that can reach the internet, and the check below does not probe it. Restart it (`... restart gateway`) after recreating another container.

```powershell
uv run harness offline-check
```

proves the cut-off: from inside each of the three containers it opens a TCP connection to `1.1.1.1:443` and to `huggingface.co:443`, which must fail, and to its peers (Open WebUI to both Runtimes), which must succeed, so a stopped container cannot pass as offline. It exits non-zero on any failed probe. Run it with Wi-Fi on for the stronger proof: the report says whether this machine itself was online. Back to the normal stack: `docker compose up -d` (and `docker compose -f docker-compose.yml -f docker-compose.offline.yml down open-webui gateway`).

### Unattended nights (Windows)

Each night's measurements are a plain list of harness commands in `scripts/nights/night-<n>.ps1`. One command registers a one-shot Task Scheduler task that runs a night script:

```powershell
.\scripts\nights\Register-Night.ps1 -Night night-1 -StopAt 08:00
```

This starts at the next 00:00 (`-At 22:30` or a date and time to change it) and stops at the next 08:00 after the start. The night script:

- keeps the machine from sleeping until it ends (the screen may turn off);
- starts Docker Desktop if needed, runs `docker compose up -d` and waits up to 30 minutes for `harness doctor` to pass;
  a vLLM night (`night-3`) instead stops LocalAI and Ollama, starts vLLM alone and waits until it lists the Core model;
- runs the commands one after another, each with its own log in `runs/logs/<night>-<start time>/`, plus `night.log` with start, end and exit code of every command and a summary. A failing command is logged and the next one runs;
- at `-StopAt`, kills the running command and skips the rest. Every answer is already journaled, so only the question in progress is lost: run the same night script again (`.\scripts\nights\night-1.ps1`) to resume.

Before you leave it:

- **Plug the laptop in.** The task does not stop when it goes on battery, but a night on battery will not last.
- **Stay signed in and leave the lid open**, or set "When I close the lid" to "Do nothing" for "Plugged in". The task runs in your session because Docker Desktop does. Blocking idle sleep does not prevent sleep when the lid is closed.
- Check it with `Get-ScheduledTask -TaskPath '\localai-vs-ollama\'`. Remove it with `Unregister-ScheduledTask -TaskPath '\localai-vs-ollama\' -TaskName 'localai-vs-ollama night-1'`.

### Troubleshooting

- **The GPU is not used:** run `docker compose logs localai ollama` and look for CUDA in the output. Re-check the `nvidia-smi` test above.
- **LocalAI does not answer:** on first start it installs its llama.cpp backend, which can take a few minutes. Check `docker compose logs -f localai`.
- **Ollama does not list the model:** run `docker compose logs ollama-model`; it registers the model once Ollama is healthy.
- **The two Runtimes answer very differently:** the weights are identical, but each Runtime builds the prompt from the chat template in the GGUF on its own. Compare the two raw responses in `runs/<machine-id>/`. If Ollama's output looks unformatted (no `<think>` handling, chat tokens in the text), its template detection failed and `docker/ollama/Modelfile` needs an explicit `TEMPLATE`.
- **Image version not found:** the Runtime versions are pinned in `docker-compose.yml`. Override them in a `.env` file, e.g. `OLLAMA_VERSION=...` or `LOCALAI_VERSION=...`.

## Development

```bash
uv run pytest   # tests
uv run mypy     # type checking
```
