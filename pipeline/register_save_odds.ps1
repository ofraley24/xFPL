# Turns the odds saver on (or off with -Unregister). Hourly; does nothing until 24 hours before a gameweek deadline. See save_odds.py.
param([switch]$Unregister)
$ErrorActionPreference = "Stop"
$Name = "xFPL save odds"
if ($Unregister) { Unregister-ScheduledTask -TaskName $Name -Confirm:$false; "Removed."; return }
$Set = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 15)
$Act = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory (Split-Path $PSScriptRoot -Parent) `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $PSScriptRoot 'run_save_odds.ps1')`""
$Trg = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $Name -Action $Act -Trigger $Trg -Settings $Set -Force `
    -Principal (New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited) | Out-Null
Get-ScheduledTask -TaskName $Name | Format-Table TaskName, State -AutoSize
