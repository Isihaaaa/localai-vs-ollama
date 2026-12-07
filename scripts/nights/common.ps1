# Shared by the night scripts: dot-source it, do not run it.

function Resolve-ClockTime {
    <#
    .SYNOPSIS
    Turns "HH:mm" into the next such moment after -After; any other value is parsed as a date and time.
    #>
    param(
        [Parameter(Mandatory)][string]$Value,
        [Parameter(Mandatory)][datetime]$After
    )
    if ($Value -match '^\d{1,2}:\d{2}$') {
        $time = [datetime]::ParseExact($Value.PadLeft(5, '0'), 'HH:mm', [cultureinfo]::InvariantCulture)
        $moment = $After.Date + $time.TimeOfDay
        if ($moment -le $After) { $moment = $moment.AddDays(1) }
        return $moment
    }
    return [datetime]::Parse($Value, [cultureinfo]::InvariantCulture)
}
