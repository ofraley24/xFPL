# Scheduled FPL API snapshot (Windows Task Scheduler task "xFPL fpl_snapshot"; see register_tasks.ps1).
# Morning run (before 14:00): full snapshot (bootstrap, fixtures, every player's element summary, ~5 min).
# Evening run: bootstrap + fixtures only (injury flags / news after press conferences).
# Windows port of run_fpl_snapshot.sh.
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
$Log  = Join-Path $Root "data\logs"
New-Item -ItemType Directory -Force $Log | Out-Null
$LogFile = Join-Path $Log "fpl_snapshot.log"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
Set-Location $Root
$env:PYTHONUTF8 = "1"

$Mode = if ((Get-Date).Hour -lt 14) { "" } else { "--skip-players" }
$ModeName = if ($Mode) { $Mode } else { "full" }
"=== $((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')) start $ModeName" | Add-Content -Encoding utf8 $LogFile

if (-not (Test-Path $Py)) {
    "=== missing $Py (create the venv first)" | Add-Content -Encoding utf8 $LogFile
    exit 1
}

# cmd handles the redirection so python's stderr is appended as plain text (no PowerShell error records)
cmd /c "`"$Py`" pipeline\06_fetch_fpl_live.py $Mode >> `"$LogFile`" 2>&1"
$Status = $LASTEXITCODE
"=== $((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')) exit $Status" | Add-Content -Encoding utf8 $LogFile
exit $Status
