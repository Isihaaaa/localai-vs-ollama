# Night 3 (#30): GSM8K subset-100, Thinking mode on, Core model on vLLM alone (W4A16 build).
# Kept to 2-3 hours: GSM8K asks one question at a time, and vLLM runs one request at ~39 tok/s
# (measured on 2026-12-09, also at 3000 tokens). LocalAI and Ollama used ~250k completion tokens on
# these 100 questions, so this takes ~1.8 h; subset-200 (~520k tokens, ~3.8 h) does not fit.
# subset-100 is part of the subset-200 that LocalAI and Ollama answered in night 1.
# Without -StopAt it stops 3 hours after it starts. Run it again to resume.
# Register it with: .\scripts
ights\Register-Night.ps1 -Night night-3 -At 23:00 -StopAt 02:00
param([string]$StopAt)

if (-not $StopAt) { $StopAt = (Get-Date).AddHours(3).ToString('yyyy-MM-ddTHH:mm') }

& "$PSScriptRoot/Invoke-Night.ps1" -Name 'night-3' -Vllm -StopAt $StopAt -Commands @(
    'gsm8k --subset 100 --thinking on --runtime vllm'
)
