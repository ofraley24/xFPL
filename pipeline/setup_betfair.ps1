# Run by the owner, once: asks for the Betfair login and app key, saves them encrypted (Windows DPAPI: readable only by this user on this
# laptop) in .betfair.json, which is git-ignored and outside data\ so it is not backed up, then tests the login.
$ErrorActionPreference = "Stop"
$File = Join-Path (Split-Path $PSScriptRoot -Parent) ".betfair.json"
$out = @{}
foreach ($q in @(@("BF_USER", "Betfair username"), @("BF_PASS", "Betfair password"), @("BF_APPKEY", "App key"))) {
    $s = Read-Host $q[1] -AsSecureString
    if ($s.Length -eq 0) { "Nothing entered for $($q[1]); nothing saved."; exit 1 }
    $out[$q[0]] = ConvertFrom-SecureString $s
}
$out | ConvertTo-Json | Set-Content $File -Encoding ascii
"Saved. Testing..."
& (Join-Path $PSScriptRoot "run_betfair_recorder.ps1") -Test
