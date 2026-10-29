# Mirror our own files out of the organizer checkout into ./code so git can track them.
#
# 2026-competition\ is the organizer's own git repository, so this repo cannot
# track files inside it. Our helper scripts live there (so commands run from
# that folder keep working); this script copies them to ./code before each
# commit. ./code is a READ-ONLY mirror: edit the originals under
# 2026-competition\, then run:   .\sync-code.ps1

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$clone = Join-Path $root "2026-competition"
$dest = Join-Path $root "code"

if (-not (Test-Path $clone)) { throw "2026-competition not found next to this script." }
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
New-Item -ItemType Directory -Force $dest | Out-Null

foreach ($dir in "scripts", "requirements") {
    $src = Join-Path $clone $dir
    if (Test-Path $src) {
        Copy-Item $src (Join-Path $dest $dir) -Recurse
        Get-ChildItem (Join-Path $dest $dir) -Recurse -Directory -Filter "__pycache__" |
            Remove-Item -Recurse -Force
    }
}
foreach ($file in "neuralbench_config.json") {
    $src = Join-Path $clone $file
    if (Test-Path $src) { Copy-Item $src $dest }
}

# Packaged submission sources (small, human-readable); ZIPs are git-ignored.
Get-ChildItem (Join-Path $root "submissions") -Directory -ErrorAction SilentlyContinue | ForEach-Object {
    $target = Join-Path $dest ("submissions\" + $_.Name)
    New-Item -ItemType Directory -Force $target | Out-Null
    Get-ChildItem $_.FullName -File -Filter "*.py" | Copy-Item -Destination $target
}

Write-Host "Mirrored to $dest"
Get-ChildItem $dest -Recurse -File | ForEach-Object { "  " + $_.FullName.Substring($dest.Length + 1) }
