# Turns the hourly v3 review runs on (or off with -Unregister). They write to data\forecasts_v3 only.
param([switch]$Unregister)
$ErrorActionPreference = "Stop"
$Name = "xFPL v3 review"
if ($Unregister) { Unregister-ScheduledTask -TaskName $Name -Confirm:$false; "Removed."; return }
$Set = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 1)
$Act = New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory (Split-Path $PSScriptRoot -Parent) `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $PSScriptRoot 'run_v3_review.ps1')`""
$Trg = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(5) -RepetitionInterval (New-TimeSpan -Hours 1)
Register-ScheduledTask -TaskName $Name -Action $Act -Trigger $Trg -Settings $Set `
    -Principal (New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited) | Out-Null
Get-ScheduledTask -TaskName $Name | Format-Table TaskName, State -AutoSize
