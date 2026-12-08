# Night 2 (Tue→Wed in #34), shortened: MMLU on LocalAI only, Core model.
# Measured on 2026-12-08: ~17 s per question with Thinking mode off, ~62 s with it on, so the
# planned subset-500 with Thinking mode on (~8.6 h) does not fit; this takes ~2.7 h.
# GSM8K Thinking mode off is not rerun: the full split from PR #25 already covers it.
# Run it again to resume. Register it with: .\scripts\nights\Register-Night.ps1 -Night night-2 -StopAt 08:00
param([string]$StopAt)

& "$PSScriptRoot/Invoke-Night.ps1" -Name 'night-2' -StopAt $StopAt -Commands @(
    'mmlu --subset 200 --thinking off --runtime localai'
    'mmlu --subset 100 --thinking on --runtime localai'
)
