$Root = Split-Path $PSScriptRoot -Parent
$env:PYTHONUTF8 = "1"
& (Join-Path $Root ".venv\Scripts\python.exe") (Join-Path $PSScriptRoot "save_odds.py")
exit $LASTEXITCODE
