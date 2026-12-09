# The Run monitor reads a file contract and never talks to the harness

Long runs (a night for `standard`, several nights for `full`) need a view of where a run is, what is left and whether the machine is healthy (#27). We built the Run monitor as a separate, read-only process: the harness writes a Run plan, events and machine-state samples under `runs/MACHINE_ID/SESSION_ID/session/` ([docs/run-monitor.md](../run-monitor.md)), and the monitor only reads those files. There is no socket, no API and no shared state between the two.

We chose this over a monitor built into the harness, or a harness that serves its own status endpoint, because:

- **A Measurement session must never depend on its viewer.** Starting, stopping or crashing a monitor cannot affect a run, and any number of monitors (a browser, a phone over `--lan`, a terminal) can watch at once. The harness writes nothing differently whether anyone watches.
- **Past and interrupted sessions look the same as running ones.** The files outlive the process, so the monitor shows a session killed at 3 a.m. with its stop reason and the command that resumes it, which a status endpoint of a dead process cannot.
- **Every kind of work speaks the same contract.** GSM8K, MMLU, Reference results, speed measurements and the feature matrix write it now; HumanEval, verification and CPU-only runs, and Agent trials write the same files later and show up without changes to the monitor.

The **harness**, not the monitor, samples machine state (GPU %, VRAM, temperature, power draw, RAM, thermal throttling) every 5 s. So the full curve of an overnight run exists even when nobody watched it, and tok/s can be read against thermal throttling afterwards: the result file gets a summary (mean and max temperature, whether throttling occurred). The samples double as the heartbeat, so a run that dies without a word is detected after 30 s.

## Consequences

- Contract writes are best effort: a failed write is reported once and the run goes on. The Run plan is written once and never replaced, and the other files are only appended, so a monitor holding a file open never blocks the harness (on Windows, replacing a file another process has open fails).
- The run id and the journal are unchanged. A run started before the contract resumes with the new code, reports its already journaled items once (`from_journal`), and is visible from then on. Sessions in the old format, with no Run plan, are not shown.
- The monitor is read-only by design: pausing, stopping or skipping from the UI is out of scope. Stopping stays Ctrl+C, and resuming stays the same command.
- The web view is one dependency-free page with uPlot vendored, served by Starlette on `127.0.0.1`; `--lan` opens it to the network behind a random one-time key. It works offline, with no Node and no build step.
