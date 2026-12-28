# Wrapper for the Task Scheduler task "xFPL v3 review" (hourly; see register_v3_review.ps1). Review only: publishes nothing.
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$env:PYTHONUTF8 = "1"; $env:OMP_NUM_THREADS = "6"
$env:Path = "C:\Program Files\Git\cmd;" + $env:Path
cmd /c "`"$Root\.venv\Scripts\python.exe`" pipeline\v3_review.py >> `"$Root\data\logs\v3_review.stdout.log`" 2>&1"
exit $LASTEXITCODE
