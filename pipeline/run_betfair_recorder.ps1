# Starts betfair_recorder.py with the login saved by setup_betfair.ps1. The login is decrypted in memory only, for this Windows user only.
param([switch]$Test)
$Root = Split-Path $PSScriptRoot -Parent
$File = Join-Path $Root ".betfair.json"
$env:PYTHONUTF8 = "1"
if (Test-Path $File) {
    $c = Get-Content $File -Raw | ConvertFrom-Json
    foreach ($k in "BF_USER", "BF_PASS", "BF_APPKEY") {
        $plain = (New-Object System.Net.NetworkCredential("", (ConvertTo-SecureString $c.$k))).Password
        Set-Item "env:$k" $plain
    }
}
$a = @((Join-Path $PSScriptRoot "betfair_recorder.py"))
if ($Test) { $a += "--test" }
& (Join-Path $Root ".venv\Scripts\python.exe") @a
$code = $LASTEXITCODE
foreach ($k in "BF_USER", "BF_PASS", "BF_APPKEY") { Remove-Item "env:$k" -ErrorAction SilentlyContinue }
exit $code
