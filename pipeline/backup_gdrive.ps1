# Nightly off-site copy: one compressed archive of data/ and understat/ in Google Drive (G:\My Drive\xfpl-backups).
# One big file syncs reliably; thousands of small files do not. Keeps the newest -Keep archives (default 2).
# The archive is built on C: first and moved into Drive only when complete; older archives are removed only after
# the new one is in place. Skips quietly (exit 2) if Google Drive is not mounted.
param([int]$Keep = 2, [string]$DriveRoot = "G:\My Drive")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root "data\logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null
$LogFile = Join-Path $LogDir "backup.log"
function Log($m) { "$((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')) gdrive: $m" | Tee-Object -Append -FilePath $LogFile }

if (-not (Test-Path $DriveRoot)) { Log "SKIPPED: $DriveRoot not available (Google Drive not running?)"; exit 2 }
$dest = Join-Path $DriveRoot "xfpl-backups"
New-Item -ItemType Directory -Force $dest | Out-Null
$name = "xfpl-data-$(Get-Date -Format 'yyyy-MM-dd').tar.gz"
if (Test-Path (Join-Path $dest $name)) { Log "already have $name; nothing to do"; return }

$tmpDir = Join-Path $Root "backup-tmp"          # on C:, outside data/ so it is never archived into itself
New-Item -ItemType Directory -Force $tmpDir | Out-Null
$tmp = Join-Path $tmpDir $name
if (Test-Path $tmp) { Remove-Item $tmp -Force }
Log "building $name"
& "$env:SystemRoot\System32\tar.exe" -czf $tmp -C $Root data understat
if ($LASTEXITCODE -ne 0) { Log "FAILED: tar exit $LASTEXITCODE"; Remove-Item $tmp -Force -ErrorAction SilentlyContinue; exit 4 }
$mb = [math]::Round((Get-Item $tmp).Length / 1MB)
Log "archive built ($mb MB); copying to $dest"
Copy-Item $tmp (Join-Path $dest "$name.uploading") -Force
Rename-Item (Join-Path $dest "$name.uploading") $name
Remove-Item $tmp -Force
Log "done: $name"

Get-ChildItem $dest -Filter "xfpl-data-*.tar.gz" | Sort-Object Name -Descending | Select-Object -Skip $Keep |
    ForEach-Object { Log "pruning $($_.Name)"; Remove-Item $_.FullName -Force }
exit 0
