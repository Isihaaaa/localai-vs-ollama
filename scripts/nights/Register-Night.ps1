<#
.SYNOPSIS
Registers a one-shot Windows Task Scheduler task that runs a night script.

.EXAMPLE
.\scripts\nights\Register-Night.ps1 -Night night-1 -StopAt 08:00
Runs night-1.ps1 at the next 00:00 and stops it at the following 08:00.

.EXAMPLE
.\scripts\nights\Register-Night.ps1 -Night night-1 -At 22:30
#>
param(
    # Name of a night script in this folder, without .ps1.
    [Parameter(Mandatory)][string]$Night,
    # "HH:mm" (the next such time) or a date and time.
    [string]$At = '00:00',
    # "HH:mm" (the next such time after the start) or a date and time.
    [string]$StopAt
)

$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/common.ps1"

$script = Join-Path $PSScriptRoot "$Night.ps1"
if (-not (Test-Path $script)) { throw "No night script $script" }
$repo = (Resolve-Path "$PSScriptRoot/../..").Path

$start = Resolve-ClockTime -Value $At -After (Get-Date)
$arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$script`""
$stop = $null
if ($StopAt) {
    $stop = Resolve-ClockTime -Value $StopAt -After $start
    $arguments += " -StopAt $($stop.ToString('yyyy-MM-ddTHH:mm'))"
}

$action = New-ScheduledTaskAction -Execute (Get-Command pwsh).Source -Argument $arguments -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Once -At $start
# Must be plugged in (see README); these only keep a short unplug from killing the run.
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
# Interactive: Docker Desktop runs in the user's session, so the task runs there too (you stay signed in).
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive

$taskName = "localai-vs-ollama $Night"
Register-ScheduledTask -TaskName $taskName -TaskPath '\localai-vs-ollama\' -Action $action -Trigger $trigger `
    -Settings $settings -Principal $principal -Force | Out-Null

$stopText = if ($stop) { ", stops at $($stop.ToString('yyyy-MM-dd HH:mm'))" } else { '' }
Write-Host "Registered '\localai-vs-ollama\$taskName': starts at $($start.ToString('yyyy-MM-dd HH:mm'))$stopText."
Write-Host "Logs: runs/logs/$Night-<start time>/. Remove it with:"
Write-Host "  Unregister-ScheduledTask -TaskPath '\localai-vs-ollama\' -TaskName '$taskName'"
