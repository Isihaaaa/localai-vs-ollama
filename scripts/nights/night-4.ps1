# Night 4 (#6): HumanEval+ (Python) subset-50 on LocalAI, both Models, both Thinking modes.
# Only Python is measured for now. The fast Thinking-off runs go first, so they are done even if the
# night is cut short. Estimated from GSM8K on this laptop: ~5-10 min per Model with Thinking off,
# ~45-110 min with it on, so ~2-4 hours in all.
# Without -StopAt it stops 9 hours after it starts. Run it again to resume.
# Register it with: .\scripts\nights\Register-Night.ps1 -Night night-4 -At 23:00
param([string]$StopAt)

# A running `harness watch` holds harness.exe, so `uv run` could not reinstall the project: use the environment as it is.
$env:UV_NO_SYNC = '1'
if (-not $StopAt) { $StopAt = (Get-Date).AddHours(9).ToString('yyyy-MM-ddTHH:mm') }

& "$PSScriptRoot/Invoke-Night.ps1" -Name 'night-4' -StopAt $StopAt -Commands @(
    'humaneval-python --subset 50 --thinking off --runtime localai --model qwen3.5-9b'
    'humaneval-python --subset 50 --thinking off --runtime localai --model gpt-oss-20b'
    'humaneval-python --subset 50 --thinking on --runtime localai --model qwen3.5-9b'
    'humaneval-python --subset 50 --thinking on --runtime localai --model gpt-oss-20b'
)
