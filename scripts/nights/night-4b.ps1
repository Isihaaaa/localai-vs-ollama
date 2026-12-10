# Night 4b (#6): the gpt-oss-20b runs of night 4, whose Model file was still downloading when it started.
# Waits until night 4 has ended (one Model at a time: both do not fit in the VRAM) and the Model file is
# downloaded (.state/gpt-oss-20b-MXFP4.gguf.sha256), then runs HumanEval+ (Python) subset-50 on LocalAI
# with Thinking off, and with it on unless night 4 already wrote that result.
# Register it with: .\scripts\nights\Register-Night.ps1 -Night night-4b -At <now>
param([string]$StopAt)

$repo = (Resolve-Path "$PSScriptRoot/../..").Path
# A running `harness watch` holds harness.exe, so `uv run` could not reinstall the project: use the environment as it is.
$env:UV_NO_SYNC = '1'
if (-not $StopAt) { $StopAt = (Get-Date).AddHours(10).ToString('yyyy-MM-ddTHH:mm') }

# Keep the machine awake while waiting, too.
Add-Type -Namespace NightWait -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
[NightWait.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

$night4 = 'localai-vs-ollama night-4'
$downloaded = Join-Path $repo '.state/gpt-oss-20b-MXFP4.gguf.sha256'
while (((Get-ScheduledTask -TaskName $night4 -ErrorAction SilentlyContinue).State -eq 'Running') -or
       -not (Test-Path $downloaded)) {
    Start-Sleep -Seconds 60
}

$commands = @('humaneval-python --subset 50 --thinking off --runtime localai --model gpt-oss-20b')
$results = Join-Path $repo 'results'
$onDone = Get-ChildItem -Path $results -Recurse -Filter '*-humaneval-python-gpt-oss-20b-thinking-on-*.json' -ErrorAction SilentlyContinue
if (-not $onDone) {
    $commands += 'humaneval-python --subset 50 --thinking on --runtime localai --model gpt-oss-20b'
}

& "$PSScriptRoot/Invoke-Night.ps1" -Name 'night-4b' -StopAt $StopAt -Commands $commands
