# 01 — Environment and Windows notes

## What is installed

| Item | Value |
|---|---|
| Python | 3.12 (uv-managed) in `2026-competition\.venv` |
| NeuralBench | 0.4.0 (the version the Track 3 start kit requires; older versions reject `_sleep_onset_stream`) |
| PyTorch | 2.14.1+cu126, CUDA visible |
| GPU | NVIDIA RTX 4060 Ti, 16 GB VRAM, driver 621.01 |
| RAM | 15.7 GB |
| Organizer repo | `2b53aec91c111f8b5423b6674f096c48cc1a99af` (2026-10-26) |

Pins live in `2026-competition/requirements/core.txt` (same stack as Track 1:
`neuralbench==0.4.0`, `benchopt==1.10.0`, `exca==0.5.29`, plus `nemar-py`,
`psutil`). There is deliberately **no bootstrap script** — an extra bootstrap
environment caused confusion on Track 1. Exactly one venv exists for this track.

Recreate it from scratch if ever needed (from inside `2026-competition`):

```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install --torch-backend=auto torch torchvision torchaudio
uv pip install -r requirements\core.txt
python scripts\check_environment.py --require-cuda
```

Always confirm which environment you are in: the prompt should start with
`(.venv)` and the path should be this track's `2026-competition`. If a Track 1
venv is active in the same terminal you will get the wrong packages.

## Why `scripts/nb.py` instead of `neuralbench`

1. **`resource` is Unix-only.** `neuralbench/main.py` line 11 imports it at
   module level and uses `resource.getrusage` (line ≈531) only to log peak CPU
   memory after training. The launcher injects a psutil-backed stand-in into
   `sys.modules` before NeuralBench is imported (`peak_wset` ≈ `ru_maxrss`).
2. **Exca's `local` backend spawns a fresh Python worker on Windows**, which
   cannot inherit an in-memory shim. `nb.py` patches
   `neuralbench.experiment_config.apply_cluster` to run jobs in-process, as in
   Track 2. This only changes scheduling.
3. It points `NEURALBENCH_CONFIG` at the track-local config (next section).

So every NeuralBench command in these docs is written
`python scripts\nb.py eeg _sleep_onset_stream ...`.

## Limiting workers: `neuralbench_config.json`

NeuralBench uses `N_CPUS` for DataLoader `num_workers` and for Exca
`cpus_per_task`; the default is 10. On this 15.7 GB machine, with a Track 1
experiment possibly running, that is too many (PyTorch warned that 8 is the
suggested maximum). The global `~/.neuralbench/config.json` is shared with the
other tracks, so Track 3 has its own file:

```text
2026-competition\neuralbench_config.json   (N_CPUS = 2, same data/cache/results dirs)
```

`nb.py` sets `NEURALBENCH_CONFIG` to it unless you have already set that
variable. If memory is still tight, change `N_CPUS` to 1. The directories are
shared with Tracks 1 and 2 (`BCI\data`, `BCI\cache`, `BCI\results`); datasets
are stored in per-dataset subfolders, so they do not collide.

Track 1 additionally forced `data.num_workers = 0` on Windows inside its
per-experiment run scripts, because spawned Windows workers re-import the whole
stack. The plain CLI has no flag for that. If `--debug` or a full run is slow
to start, write a `run_so00X.py` script (modelled on Track 1's
`scripts/run_nb001.py`) that builds the config and sets it.

## Data locations

| What | Path |
|---|---|
| Raw download (NEMAR nm000287, ≈1.1 GB) | `BCI\data\Interaxon2026Muse\download\nm000287` |
| Prepared windows | under `BCI\cache` |
| Results / metrics | under `BCI\results` |

## Interrupting `--prepare`

Re-running is safe: `--download` is documented as re-runnable. I did not read how
the cache handles a half-written entry. If a re-run errors on a corrupt or
partial cache entry, delete the Interaxon2026Muse subfolder under `BCI\cache`
and run `--prepare` again; the raw data in `BCI\data` is untouched.

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ModuleNotFoundError: No module named 'resource'` | you ran `neuralbench` directly; use `python scripts\nb.py ...` |
| `torch.cuda.is_available()` is `False` | reinstall the torch wheel with `--torch-backend=auto` (or `--index-url https://download.pytorch.org/whl/cu126`) |
| `benchopt run tracks\sleep_onset ...` → `No module named 'benchmark_utils'` | `tracks\sleep_onset\benchmark_utils` is a symlink that Git on Windows checked out as a text file (`../../benchmark_utils`). Set `$env:PYTHONPATH` to the `2026-competition` folder before running `benchopt` / `tools\...` |
| `benchopt prepare ...` → `FileNotFoundError: [WinError 3] Failed to open local file '...\data\neural_compet\cache\...parquet'` | Windows 260-char path limit (`LongPathsEnabled` is 0 here; the failing path was 264 chars). Benchopt's `data_home` defaults to `tracks\sleep_onset\data`, and exca nests a deep cache under it. Fix: `$env:BENCHOPT_DATA_HOME = "C:\bch"`, set by `. .\scripts\env.ps1` (run it first in every terminal). A `data_home` entry in a *global* benchopt config file does NOT work: only the env var or the benchmark's own `tracks\sleep_onset\config.yml` is read. The 1.1 GB download was moved to `C:\bch\neural_compet\Interaxon2026Muse` |
| `_sleep_onset_stream` is an invalid task | NeuralBench older than 0.4.0 |
| DataLoader worker-count warning | `N_CPUS` too high; edit `neuralbench_config.json` |
| `benchopt install` demands Conda | expected on Windows with uv; use the `--skip-install` forms (see [04](04-submission-playbook.md)) |
| Out of memory (CPU) | lower `N_CPUS`; close other tracks' jobs |
| Out of memory (GPU) | another job holds VRAM (`nvidia-smi`); wait or lower batch size |
