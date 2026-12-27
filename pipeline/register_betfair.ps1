# Turns the Betfair price recorder on (or off with -Unregister). Checks every 5 minutes; does nothing unless a match is within 70 minutes.
param([switch]$Unregister)
$ErrorActionPreference = "Stop"
$Name = "xFPL betfair recorder"
if ($Unregister) { Unregister-ScheduledTask -TaskName $Name -Confirm:$false; "Removed."; return }
$Set = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 6)
$Act = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory (Split-Path $PSScriptRoot -Parent) `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $PSScriptRoot 'run_betfair_recorder.ps1')`""
$Trg = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
Register-ScheduledTask -TaskName $Name -Action $Act -Trigger $Trg -Settings $Set -Force `
    -Principal (New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited) | Out-Null
Get-ScheduledTask -TaskName $Name | Format-Table TaskName, State -AutoSize
