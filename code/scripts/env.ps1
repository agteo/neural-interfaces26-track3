# Dot-source before running benchopt / tools\*.py from the 2026-competition folder:
#     . .\scripts\env.ps1
# (Not needed for `python scripts\nb.py ...`, which configures itself.)

$repo = Split-Path -Parent $PSScriptRoot

# tracks\sleep_onset\benchmark_utils is a symlink that Windows Git checks out
# as a text file; the real package is at the repo root.
$env:PYTHONPATH = $repo

# Keep benchopt's data and exca cache at a SHORT path. The default
# tracks\sleep_onset\data\... plus exca's nested cache folder exceeds Windows'
# 260-character path limit (WinError 3 while writing the cache parquet).
# BENCHOPT_DATA_HOME is read before any config file.
$env:BENCHOPT_DATA_HOME = "C:\bch"

Write-Host "PYTHONPATH=$env:PYTHONPATH"
Write-Host "BENCHOPT_DATA_HOME=$env:BENCHOPT_DATA_HOME"
