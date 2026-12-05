# Registers the two xFPL scheduled tasks for the current user (replaces the macOS launchd plists).
#   xFPL auto_refresh : every 10 minutes (was com.xfpl.auto_refresh, StartInterval 600)
#   xFPL fpl_snapshot : 08:00 (full) and 20:00 (light) daily (was com.xfpl.fpl_snapshot)
# Missed runs start when the laptop is next available (launchd's catch-up on wake), and the laptop may wake to run them.
# Run once from a normal (non-admin) PowerShell:  .\pipeline\register_tasks.ps1
# Remove with:  .\pipeline\register_tasks.ps1 -Unregister
param([switch]$Unregister)
$ErrorActionPreference = "Stop"
$Here = $PSScriptRoot
$Names = "xFPL auto_refresh", "xFPL fpl_snapshot"

if ($Unregister) {
    foreach ($n in ($Names + "xFPL backup" + "xFPL gdrive backup")) { Unregister-ScheduledTask -TaskName $n -Confirm:$false -ErrorAction SilentlyContinue }
    "Removed."; return
}

$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -RunOnlyIfNetworkAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2) `
    -RestartCount 2 -RestartInterval (New-TimeSpan -Minutes 5)
# Runs as you, only while you are signed in (no stored password).
$Principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited

function New-PsAction($script) {
    New-ScheduledTaskAction -Execute "powershell.exe" -WorkingDirectory (Split-Path $Here -Parent) `
        -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $Here $script)`""
}

# auto_refresh: every 10 minutes, indefinitely, starting now
$t1 = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 10)
Register-ScheduledTask -TaskName $Names[0] -Action (New-PsAction "run_auto_refresh.ps1") -Trigger $t1 `
    -Settings $Settings -Principal $Principal -Force | Out-Null

# fpl_snapshot: 08:00 and 20:00
$t2 = @((New-ScheduledTaskTrigger -Daily -At "08:00"), (New-ScheduledTaskTrigger -Daily -At "20:00"))
Register-ScheduledTask -TaskName $Names[1] -Action (New-PsAction "run_fpl_snapshot.ps1") -Trigger $t2 `
    -Settings $Settings -Principal $Principal -Force | Out-Null

# backup: nightly 03:00 dated snapshot of data/ to the external drive (see backup_data.ps1; skips if it is unplugged)
Register-ScheduledTask -TaskName "xFPL backup" -Action (New-PsAction "backup_data.ps1") `
    -Trigger (New-ScheduledTaskTrigger -Daily -At "03:00") -Settings $Settings -Principal $Principal -Force | Out-Null

# off-site: nightly 03:30 compressed archive to Google Drive (see backup_gdrive.ps1)
Register-ScheduledTask -TaskName "xFPL gdrive backup" -Action (New-PsAction "backup_gdrive.ps1") `
    -Trigger (New-ScheduledTaskTrigger -Daily -At "03:30") -Settings $Settings -Principal $Principal -Force | Out-Null

Get-ScheduledTask -TaskName ($Names + "xFPL backup" + "xFPL gdrive backup") | Format-Table TaskName, State -AutoSize
"Registered. Test one now with:  Start-ScheduledTask -TaskName 'xFPL auto_refresh'"
