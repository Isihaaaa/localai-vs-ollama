# Run monitor file contract

The Run monitor (`uv run harness watch`) shows running and past Measurement sessions on this machine. It never talks to the harness: the harness writes the files below, and the monitor only reads them ([ADR-0005](adr/0005-run-monitor-reads-a-file-contract.md)). Every kind of work that writes this contract shows up in the monitor without changes to the monitor.

The harness side is `src/harness/measurement_session.py` (`MeasurementSession`), the monitor side `src/harness/monitor/`. `tests/test_session_contract.py` covers the contract written by `harness gsm8k`, `harness mmlu` and `harness reference`, `tests/test_speed.py` and `tests/test_features.py` the one written by `harness speed` and `harness features`; `tests/test_monitor_sessions.py` covers the reading, including a fake kind of work with phases and a cost metric.

## Model

- A **Measurement session** is one start: one `harness gsm8k`, `mmlu`, `humaneval-python` (or `-kotlin`, `-csharp`, `-typescript`), `reference`, `speed` or `features` command now, a Run preset later. A resumable kind of work (`gsm8k`, `mmlu`, the `humaneval-*` languages, `reference`) stays the same session across interruptions and resumes: starting the same command again appends to the same files. Work that is not resumed (`speed`, `features`) starts a new session each time, and its `command` starts it again from the beginning.
- A session has one or more **Run configurations**, each with its ordered **Work items**. A Work item is the smallest step that is retried and resumed on its own: a question, a HumanEval problem, a speed sample, a feature check.
- A Work item may report **phases** (generation → test execution; tool calls 12/50). The monitor shows them on the running item only; they are not steps of their own.
- **Metrics** are an open bag per Work item. The monitor draws them generically: booleans are counted (`correct`, `truncated`, `reasoned`), numbers are summed (`prompt_tokens`, `completion_tokens`, `tool_calls`, `cost_usd`). A few names mean more: `correct` gives accuracy, `completion_tokens` over the item's `seconds` gives tok/s (over its `generation_seconds` metric instead, when the item does more than generate, such as HumanEval running its tests), and `cost_usd` turns on the API cost panel.

## Files

All under `runs/MACHINE_ID/SESSION_ID/session/` (git-ignored, like the rest of `runs/`). For `gsm8k`, `mmlu`, the `humaneval-*` languages and `reference` the session id is the run id, so the folder sits next to the run's journal and raw responses (Reference model runs under `runs/reference/`). For `speed` and `features` it is the start time and the kind, e.g. `20261212T220000Z-speed`. Timestamps are ISO 8601 with a time zone.

### `plan.json`: the Run plan

Written once, when the session first starts, and never replaced: a monitor may have it open at any time.

```json
{
  "contract_version": 1,
  "session_id": "gsm8k-qwen3.5-9b-0250fceb6ebd",
  "kind": "gsm8k",
  "title": "gsm8k qwen3.5-9b, Thinking mode on, vendor, subset-200",
  "command": "uv run harness gsm8k --subset 200 --runtime localai",
  "resumable": true,
  "machine_id": "nvidia-geforce-rtx-3080-laptop-gpu-3908f7de",
  "created_at": "2026-12-12T22:00:00+00:00",
  "configurations": [
    {
      "id": "localai",
      "settings": {
        "kind": "gsm8k", "model": "qwen3.5-9b",
        "model_file": "Qwen3.5-9B-Q4_K_M.gguf", "model_file_sha256": "03b747…", "quantization": "Q4_K_M",
        "runtime": "localai", "hardware_profile": "vram",
        "thinking_mode": "on", "reasoning_effort": "high",
        "sampling_profile": "vendor", "sampling": {"temperature": 1.0, "top_p": 0.95, "…": "…"},
        "selection": "subset-200", "max_tokens": 12000, "context_window": 16384,
        "request_timeout_seconds": 1800
      },
      "items": ["1012", "37", "…"],
      "item_estimate_seconds": 90,
      "prior_key": {
        "kind": "gsm8k", "model_file": "Qwen3.5-9B-Q4_K_M.gguf", "runtime": "localai",
        "thinking_mode": "on", "sampling_profile": "vendor"
      }
    }
  ]
}
```

- `command` is the exact command that resumes the session; the monitor shows it for an interrupted session. `resumable` is `false` for work that is not resumed (`speed`, `features`): there the command starts the work again, and the monitor says so.
- `settings` is shown as it is: the names above are shown with labels, any other key as it is. The Runtime version is not known when the plan is written; it comes with the `configuration_started` event.
- `item_estimate_seconds` is the kind of work's rough per-item duration (a GSM8K question takes seconds, a speed sample longer). The monitor uses it only while nothing better is known, and marks the estimate as assumed.
- `prior_key` names the settings an earlier result of this machine must share to serve as a prior for the remaining time. The monitor matches it against `results/MACHINE_ID/*.json` files of `kind: benchmark-run` (`benchmark.name`, `model_file.name`, a `results[]` entry's `runtime`, `thinking_mode`, `sampling.profile`) and uses their `(generation_seconds + scoring_seconds) / answered`. Leave it empty when there is no such result.

### `events.jsonl`: what happened

One JSON object per line, appended, each with `t` and `type`. A line cut short by a kill is ignored.

| `type` | Fields | Meaning |
|---|---|---|
| `session_started` | | The session started or resumed. Items that failed before are pending again. |
| `configuration_started` | `configuration`, `runtime_version` | A Run configuration begins. |
| `model_loaded` / `model_unloaded` | `configuration`, `model`, `seconds` (load only) | Load time is shown under Speed. |
| `item_started` | `configuration`, `item` | The running item; its elapsed time counts from here. |
| `item_phase` | `configuration`, `item`, `phase`, optional `done`, `total` | A phase of the running item. |
| `item_retried` | `configuration`, `item`, `attempt`, `reason`, `wait_seconds` | One failed attempt, retried after the wait. |
| `item_finished` | `configuration`, `item`, `seconds`, `metrics`, optional `from_journal` | The item has a result. `seconds` is the item's own work time, without retries and waits: for HumanEval, generation and test execution (compiling included). |
| `item_failed` | `configuration`, `item`, `error`, `attempts` | The item kept failing; the session goes on. |
| `runtime_unreachable` | `runtime`, `error`, `wait_seconds` | A Runtime did not answer; the harness retries. |
| `rate_limited` | `configuration`, `seconds` | A wait caused by an API rate limit (Reference model runs). |
| `session_ended` | `reason`, optional `detail`, `result` | `completed`, `interrupted` (Ctrl+C), `runtime_lost` (a Runtime, or HumanEval's code sandbox, stayed unreachable) or `crashed`. |

The latest `item_finished` or `item_failed` of an item counts. `from_journal: true` marks items finished before the contract existed, reported once when such a run resumes: they count as done, but not as measured item times.

### `machine.jsonl`: machine state and heartbeat

One sample at least every 5 s, appended by a background thread of the harness while the session runs:

```json
{"t": "…", "gpu_percent": 97.0, "vram_used_mb": 9123.0, "vram_total_mb": 16384.0, "temperature_c": 83.0,
 "power_w": 141.5, "thermal_throttling": false, "ram_used_mb": 20480.0, "ram_total_mb": 65536.0}
```

On Windows + NVIDIA the GPU values come from `nvidia-smi`; on macOS only RAM is reported. A value that cannot be read is `null` or left out, and a sampler that fails still writes `{"t": …}`: the samples are also the **heartbeat**. A session with no sample and no event for 30 s and no `session_ended` event is shown as interrupted.

The result file gets a summary of the samples as `machine_state`: the number of samples, mean and max temperature, and whether thermal throttling was seen (`null` when unknown).

## Rules for a new kind of work

1. Create a `MeasurementSession` with `MeasurementSession.start(...)` when the session starts, giving every Run configuration its settings, its ordered Work items, a rough `item_estimate_seconds` and, if its results are comparable, a `prior_key`. Use the same folder and session id when the same command runs again.
2. Write the events above as the work goes. Report metrics with names the monitor knows where they fit, and add any others.
3. Run the work inside `with session.heartbeat(machine_sampler(LocalHost())):`.
4. End with a `session_ended` event with the reason; catch `KeyboardInterrupt` to write `interrupted`.
5. Never let a contract write stop the work: `MeasurementSession` already reports a failed write once and goes on.
6. Keep resuming compatible: the run id and existing journal records never change because of the contract.

`run_benchmark` (`src/harness/benchmark_run.py`) does all of this for `gsm8k`, `mmlu`, the `humaneval-*` languages and `reference`, and is the example to follow for resumable work. `speed` and `features` show the shorter form for work that is not resumed: the command builds the Run plan with the module's `plan()`, opens the session with `MeasurementSession.start`, wraps the work in `session.running(sampler, lost=...)`, which writes `interrupted`, `runtime_lost` or `crashed` when it stops early, and writes `completed` once the result file is written.

## What each kind of work reports

| Kind | Run configuration | Work items | Metrics |
|---|---|---|---|
| `gsm8k`, `mmlu` | a Runtime | the questions, by index | `correct`, `truncated`, `reasoned`, `unparseable`, `prompt_tokens`, `completion_tokens`, `attempts` |
| `humaneval-python`, `humaneval-kotlin`, `humaneval-csharp`, `humaneval-typescript` | a Runtime | the problems, by their index in the language's split (the HumanEval number for Python; the task id `HumanEval/N` names the problem in every language) | as above; `correct` means the program compiled and every test passed, so accuracy is pass@1. Each item reports the phases `generation` and `test execution` (`run_benchmark`'s `scoring_phase`); the settings add `metric` and `sandbox` (the language's image, with its version tag, and time limit). |
| `reference` | `claude-api` | the questions, by index | as above, plus `cost_usd`; the plan's settings carry the prices and their date (`prices_as_of`), from `src/harness/reference_prices.toml`. A retry after HTTP 429 is also a `rate_limited` wait. |
| `speed` | a Runtime | `load-1`…`load-3` (each with a `model_loaded` event), `warm-up`, then `xC-N`: round N at concurrency C | `requests`, `completion_tokens` (all of the round's requests, so tok/s is the round's aggregate throughput) |
| `features` | a Runtime | one per probed feature (`openai_api`, `tool_calling`, …) | `works`, `partial` (neither: not supported) |
