# Wrapper for the Task Scheduler task "xFPL auto_refresh" (every 10 minutes; see register_tasks.ps1).
# Extra arguments pass through, e.g.  .\run_auto_refresh.ps1 --dry-run
$Root = Split-Path -Parent $PSScriptRoot
$Py   = Join-Path $Root ".venv\Scripts\python.exe"
$Out  = Join-Path $Root "data\logs\auto_refresh.stdout.log"
New-Item -ItemType Directory -Force (Split-Path $Out) | Out-Null
Set-Location $Root
$env:PYTHONUTF8 = "1"
# node/npm/git live in Program Files; Task Scheduler's PATH can be thin
$env:Path = "C:\Program Files\nodejs;C:\Program Files\Git\cmd;" + $env:APPDATA + "\npm;" + $env:Path

if (-not (Test-Path $Py)) { "missing $Py (create the venv first)" | Add-Content $Out; exit 1 }
$args_ = ($args | ForEach-Object { "`"$_`"" }) -join " "
cmd /c "`"$Py`" pipeline\auto_refresh.py $args_ >> `"$Out`" 2>&1"
exit $LASTEXITCODE
