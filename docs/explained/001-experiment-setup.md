# 001 — Experiment setup: what is installed, and why

This note explains the machinery behind every experiment: which tools exist, what
each one does, and which Windows problems we had to work around. If a command
fails in the future, this page tells you where to look.

## The competition in one paragraph

Track 3 of the Neural Interfaces 2026 challenge asks: given a stream of
five-second windows of four-channel Muse headband EEG recorded at home, how many
seconds are left until the person's first N2 sleep epoch (capped at 600 s)? Models
are submitted as a ZIP (`submission.py` + weights). Codabench runs them and
scores them. There are two phases: **warm-up** (public data, indicative) and
**sealed** (hidden data, decides the ranking). See
[005](005-submission-and-rules.md) for the rules.

## The four tools, and what each is for

| Tool | What it is | What we use it for |
|---|---|---|
| **NeuralBench** (0.4.0) | Meta's benchmark library: data loading, preprocessing, training loop, metrics | train and evaluate reference models (EEGNet) on the `_sleep_onset_stream` task |
| **Benchopt** (1.10) | the framework the *competition itself* uses to score submissions | replay a packaged submission exactly as Codabench would; train the organizers' baselines |
| **Codabench** | the website that runs your ZIP on hidden data | the actual submission and leaderboard |
| **uv** | fast Python/venv manager | creates the one Python 3.12 environment |

NeuralBench trains; Benchopt evaluates and packages; Codabench is the judge.
Both routes end in the same artefact: a ZIP with `submission.py` and weights.

## The machine and the environment

- Windows 11, RTX 4060 Ti (16 GB), 15.7 GB RAM. Track 1 experiments may share it.
- **One** Python 3.12 environment: `2026-competition\.venv` (torch 2.14.1+cu126,
  NeuralBench 0.4.0). An extra "bootstrap" environment caused confusion on
  Track 1, so there is deliberately no bootstrap script.
- Pinned packages live in `requirements/core.txt` (same stack as Track 1).
- The organizer's repo is cloned at commit
  `2b53aec91c111f8b5423b6674f096c48cc1a99af`. It is their code; we never edit it.

## Folder layout and why it looks unusual

```
neural-interfaces26-track3/          <- our git repo (github.com/agteo/neural-interfaces26-track3)
├── docs/, experiments/, code/       <- notes, experiment records, mirrored scripts
├── submissions/                     <- built ZIPs (not tracked)
└── 2026-competition/                <- the organizer's own git repo (ignored by ours)
    ├── .venv/                       <- the Python environment
    ├── scripts/                     <- OUR scripts (they live here so commands work from this folder)
    └── tracks/sleep_onset/          <- the organizer's task, solvers, templates
```

`2026-competition` is itself a git repository, and one git repo cannot track
files inside another. So our scripts live inside it (convenient to run) and
`sync-code.ps1` mirrors them into `code/` before each commit.

## The Windows workarounds (each fixes a real failure we hit)

1. **`resource` shim** (`scripts/nb.py`). NeuralBench does `import resource`, a
   Unix-only module, so it crashes on Windows. We inject a small substitute
   backed by `psutil` that reports peak memory. We also run experiments in-process,
   because a spawned Windows worker cannot inherit that substitute.
2. **`N_CPUS = 2`** (`neuralbench_config.json`). NeuralBench uses `N_CPUS` as the
   number of data-loader workers (default 10). That exhausted RAM and made
   PyTorch warn. The file is track-specific so Tracks 1 and 2 keep their own.
3. **260-character path limit.** Benchopt's default cache path for this dataset
   was 264 characters, and Windows refused to write it (`WinError 3`). Setting
   `BENCHOPT_DATA_HOME=C:\bch` (via `. .\scripts\env.ps1`) keeps data and caches
   at a short path. A setting in a global Benchopt config file does *not* work;
   only the environment variable or the benchmark's own `config.yml` is read.
4. **The `benchmark_utils` symlink.** In `tracks/sleep_onset`, `benchmark_utils`
   is a symlink that Windows Git turned into a text file. Putting the repo root on
   `PYTHONPATH` (also done by `env.ps1`) fixes imports.
5. **No `zip` command.** ZIPs are built with `python -m zipfile`, which stores
   files flat at the archive root (what Codabench needs).

## Crash safety (what happens if the computer freezes)

NeuralBench saves only a weights-only `best.ckpt` when the validation metric
improves, so a killed run could not continue. `scripts/crashsafe.py` adds a
full-state checkpoint every epoch (atomic write, two rotating slots) and
resumes automatically when you re-run the identical command. We verified it by
killing a debug run with `os._exit(137)`. Details and limits:
[`../06-crash-recovery.md`](../06-crash-recovery.md). Benchopt's organizer
solvers are not resumable.

## How we keep experiments honest

- Every experiment gets an ID (`SO-000`, `SO-001`, ...) and a record in
  `experiments/configs/` written with the hypothesis and decision rule.
- Small result files (metrics, configs, logs) are copied to `experiments/results/`.
- Scores come from the competition's own metric code, never a re-implementation
  we did not check against it (SO-005 asserts the two agree).
- When a number is surprising we say whether it is measured or inferred.

## Reproduce the basics from scratch

```powershell
cd C:\Users\alext\Documents\BCI\neural-interfaces26-track3\2026-competition
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install --torch-backend=auto torch torchvision torchaudio
uv pip install -r requirements\core.txt
python scripts\check_environment.py --require-cuda
python scripts\nb.py eeg _sleep_onset_stream --download     # ~1.1 GB
. .\scripts\env.ps1                                           # for benchopt commands
```
