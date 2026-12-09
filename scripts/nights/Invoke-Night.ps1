<#
.SYNOPSIS
Runs a night's `uv run harness ...` commands one after another, unattended.

.DESCRIPTION
Called by the night scripts (night-1.ps1, ...), not directly. It:
- keeps the machine from sleeping until it ends (the screen may turn off);
- starts Docker Desktop if needed, runs `docker compose up -d`, and waits until `harness doctor` passes;
  with -Vllm it stops LocalAI and Ollama instead, starts vLLM alone and waits until it lists the Core model;
- runs each command with its output in its own log file under runs/logs/<night>-<start time>/;
- goes on with the next command when one fails;
- with -StopAt, kills the running command at that time and skips the rest. The harness journals
  every answer, so running the same night script again resumes where it stopped.
#>
param(
    [Parameter(Mandatory)][string]$Name,
    [Parameter(Mandatory)][string[]]$Commands,
    # "HH:mm" (the next such time) or a date and time.
    [string]$StopAt,
    # vLLM pre-allocates most of the VRAM, so it runs alone: LocalAI and Ollama are stopped first.
    [switch]$Vllm,
    [string]$VllmUrl = 'http://localhost:8000',
    [int]$ReadyTimeoutMinutes = 30
)

$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/common.ps1"

$repo = (Resolve-Path "$PSScriptRoot/../..").Path
Set-Location $repo
$started = Get-Date
$deadline = if ($StopAt) { Resolve-ClockTime -Value $StopAt -After $started } else { $null }
$logDir = Join-Path $repo "runs/logs/$Name-$($started.ToString('yyyyMMdd-HHmmss'))"
New-Item -ItemType Directory -Force $logDir | Out-Null
$nightLog = Join-Path $logDir 'night.log'

function Write-NightLog([string]$Message) {
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Add-Content -Path $nightLog -Value $line
    Write-Host $line
}

function Test-PastDeadline { $null -ne $deadline -and (Get-Date) -ge $deadline }

# Keep the system awake while this thread runs; the display may still turn off.
Add-Type -Namespace NightRun -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1

function Wait-Docker {
    $limit = (Get-Date).AddMinutes($ReadyTimeoutMinutes)
    docker info --format '{{.ServerVersion}}' *> $null
    if ($LASTEXITCODE -eq 0) { return $true }
    $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (Test-Path $desktop) {
        Write-NightLog "Docker is not running; starting Docker Desktop"
        Start-Process $desktop
    }
    while ((Get-Date) -lt $limit -and -not (Test-PastDeadline)) {
        Start-Sleep -Seconds 10
        docker info --format '{{.ServerVersion}}' *> $null
        if ($LASTEXITCODE -eq 0) { return $true }
    }
    return $false
}

function Wait-Vllm {
    $limit = (Get-Date).AddMinutes($ReadyTimeoutMinutes)
    $upLog = Join-Path $logDir '00-vllm-up.log'
    docker compose stop localai ollama *>> $upLog
    docker compose --profile vllm up -d vllm *>> $upLog
    # `harness doctor` checks LocalAI and Ollama only, so wait for vLLM to list the model instead.
    while ($true) {
        try {
            $models = Invoke-RestMethod -Uri "$VllmUrl/v1/models" -TimeoutSec 10
            if ($models.data.id -contains 'qwen3.5-9b') { return $true }
        } catch { }
        if ((Get-Date) -ge $limit -or (Test-PastDeadline)) { return $false }
        Start-Sleep -Seconds 15
    }
}

function Wait-Runtimes {
    $limit = (Get-Date).AddMinutes($ReadyTimeoutMinutes)
    $doctorLog = Join-Path $logDir '00-doctor.log'
    docker compose up -d *>> $doctorLog
    while ($true) {
        uv run harness doctor *> $doctorLog
        if ($LASTEXITCODE -eq 0) { return $true }
        if ((Get-Date) -ge $limit -or (Test-PastDeadline)) { return $false }
        Start-Sleep -Seconds 30
    }
}

# Kills a process and everything it started (cmd -> uv -> python). It runs no external program:
# `taskkill` failed with "No process is on the other end of the pipe" once the shell that started
# the night had gone, and left the run going past its stop time (#30, 2026-12-09).
function Stop-ProcessTree([System.Diagnostics.Process]$Process) {
    $all = Get-CimInstance Win32_Process -Property ProcessId, ParentProcessId
    $tree = [System.Collections.Generic.List[int]]::new()
    $tree.Add($Process.Id)
    for ($i = 0; $i -lt $tree.Count; $i++) {
        foreach ($child in $all | Where-Object { $_.ParentProcessId -eq $tree[$i] }) {
            if (-not $tree.Contains([int]$child.ProcessId)) { $tree.Add([int]$child.ProcessId) }
        }
    }
    # Children first, so none is left without its parent while still running.
    for ($i = $tree.Count - 1; $i -ge 0; $i--) {
        Stop-Process -Id $tree[$i] -Force -ErrorAction SilentlyContinue
    }
}

function Invoke-HarnessCommand([int]$Number, [string]$Arguments) {
    $slug = ($Arguments -replace '--', '' -replace '[^A-Za-z0-9]+', '-').Trim('-')
    $log = Join-Path $logDir ('{0:D2}-{1}.log' -f $Number, $slug)
    Write-NightLog "[$Number] start: uv run harness $Arguments (log: $(Split-Path $log -Leaf))"
    # cmd /s /c strips the outer quotes; it sends stdout and stderr to the same log file.
    $process = Start-Process -FilePath cmd.exe -NoNewWindow -PassThru -WorkingDirectory $repo `
        -ArgumentList "/d /s /c `"uv run harness $Arguments > `"$log`" 2>&1`""
    $null = $process.Handle  # keeps ExitCode readable after the process ends
    while (-not $process.HasExited) {
        if (Test-PastDeadline) {
            Write-NightLog "[$Number] stop time $($deadline.ToString('yyyy-MM-dd HH:mm')) reached: stopping it"
            try {
                Stop-ProcessTree $process
            } catch {
                Write-NightLog "[$Number] could not stop it: $_; trying again"
            }
            if ($process.WaitForExit(30000)) { return 'stopped' }
            continue
        }
        Start-Sleep -Seconds 5
    }
    $process.WaitForExit()
    $code = $process.ExitCode
    Write-NightLog "[$Number] end: exit code $code"
    if ($code -eq 0) { return 'ok' } else { return "failed ($code)" }
}

$env:PYTHONUNBUFFERED = '1'
$outcomes = [ordered]@{}
[NightRun.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
try {
    $stopText = if ($deadline) { "stop at $($deadline.ToString('yyyy-MM-dd HH:mm'))" } else { 'no stop time' }
    Write-NightLog "$Name started, $($Commands.Count) commands, $stopText; machine kept awake"

    if (-not (Wait-Docker)) {
        Write-NightLog "Docker did not come up within $ReadyTimeoutMinutes minutes; the commands will probably fail"
    } elseif ($Vllm) {
        if (Wait-Vllm) {
            Write-NightLog "LocalAI and Ollama stopped; vLLM lists the model"
        } else {
            Write-NightLog "vLLM does not list the model after $ReadyTimeoutMinutes minutes (see 00-vllm-up.log); running the commands anyway"
        }
    } elseif (-not (Wait-Runtimes)) {
        Write-NightLog "harness doctor still fails after $ReadyTimeoutMinutes minutes (see 00-doctor.log); running the commands anyway"
    } else {
        Write-NightLog "harness doctor passed"
    }

    for ($i = 0; $i -lt $Commands.Count; $i++) {
        $number = $i + 1
        if (Test-PastDeadline) {
            $outcomes["[$number] $($Commands[$i])"] = 'skipped (stop time)'
            continue
        }
        try {
            $outcomes["[$number] $($Commands[$i])"] = Invoke-HarnessCommand $number $Commands[$i]
        } catch {
            Write-NightLog "[$number] could not run: $_"
            $outcomes["[$number] $($Commands[$i])"] = "failed ($_)"
        }
    }
} finally {
    [NightRun.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
    Write-NightLog "$Name finished; machine may sleep again. Summary:"
    foreach ($entry in $outcomes.GetEnumerator()) { Write-NightLog "  $($entry.Key): $($entry.Value)" }
}
