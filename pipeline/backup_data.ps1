# Nightly dated snapshot of the untracked data (data/, understat/) to the external backup drive.
# data/ is not in git, so this is its only backup.
#   .\backup_data.ps1 -Init E:      mark a drive as the backup target (once, with the drive plugged in)
#   .\backup_data.ps1               take today's snapshot (what the scheduled task runs)
#   .\backup_data.ps1 -Keep 14      keep the newest 14 snapshots (default 7)
# The target drive is found by a marker file at its root, so a changed drive letter does not matter and no other
# drive is ever written to. Snapshots go to <drive>\xfpl-backups\yyyy-MM-dd. A snapshot is built under a ".partial"
# name and renamed only when complete; old snapshots are pruned only after a good one exists.
param([string]$Init, [int]$Keep = 7)
$ErrorActionPreference = "Stop"
$Root   = Split-Path -Parent $PSScriptRoot
$Marker = ".xfpl-backup-target"
$LogDir = Join-Path $Root "data\logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null
$LogFile = Join-Path $LogDir "backup.log"
function Log($m) { "$((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')) $m" | Tee-Object -Append -FilePath $LogFile }

if ($Init) {
    $d = ($Init.TrimEnd(':\') + ":")
    if ($d -eq "C:") { throw "Refusing to use the system drive C: as the backup target." }
    if (-not (Test-Path "$d\")) { throw "Drive $d not found." }
    New-Item -ItemType File -Force "$d\$Marker" | Out-Null
    (Get-Item "$d\$Marker" -Force).Attributes = "Hidden"
    New-Item -ItemType Directory -Force "$d\xfpl-backups" | Out-Null
    Log "backup target set: $d (marker $Marker)"; return
}

$target = Get-PSDrive -PSProvider FileSystem | Where-Object { $_.Root -ne "C:\" -and (Test-Path (Join-Path $_.Root $Marker)) } | Select-Object -First 1
if (-not $target) { Log "SKIPPED: backup drive not connected (no drive with $Marker)"; exit 2 }
$base = Join-Path $target.Root "xfpl-backups"
$name = Get-Date -Format "yyyy-MM-dd"
$final = Join-Path $base $name
if (Test-Path $final) { Log "already have $name on $($target.Root); nothing to do"; return }

$need = (Get-ChildItem "$Root\data","$Root\understat" -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum
$free = $target.Free
if ($free -lt $need * 1.2) { Log "FAILED: $([math]::Round($free/1GB,1)) GB free on $($target.Root), need $([math]::Round($need*1.2/1GB,1)) GB"; exit 3 }

$part = "$final.partial"
if (Test-Path $part) { Remove-Item $part -Recurse -Force }
Log "start snapshot $name -> $final ($([math]::Round($need/1GB,2)) GB)"
foreach ($sub in "data", "understat") {
    robocopy "$Root\$sub" "$part\$sub" /E /R:1 /W:2 /MT:8 /NFL /NDL /NJH /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Log "FAILED: robocopy $sub exit $LASTEXITCODE; snapshot discarded"; Remove-Item $part -Recurse -Force -ErrorAction SilentlyContinue; exit 4 }
}
Rename-Item $part $name
Log "snapshot $name complete"

$all = Get-ChildItem $base -Directory | Where-Object { $_.Name -match '^\d{4}-\d{2}-\d{2}$' } | Sort-Object Name -Descending
foreach ($old in ($all | Select-Object -Skip $Keep)) { Log "pruning $($old.Name)"; Remove-Item $old.FullName -Recurse -Force }
Get-ChildItem $base -Directory -Filter "*.partial" | ForEach-Object { Remove-Item $_.FullName -Recurse -Force }
exit 0
