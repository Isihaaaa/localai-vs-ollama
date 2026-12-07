# Night 1 (Mon→Tue in #34): GSM8K subset-200, Thinking mode on, Core model, LocalAI then Ollama.
# Run it again to resume. Register it with: .\scripts\nights\Register-Night.ps1 -Night night-1 -StopAt 08:00
param([string]$StopAt)

& "$PSScriptRoot/Invoke-Night.ps1" -Name 'night-1' -StopAt $StopAt -Commands @(
    'gsm8k --subset 200 --thinking on --runtime localai'
    'gsm8k --subset 200 --thinking on --runtime ollama'
)
