# Neural Interfaces 2026 — Track 3 (Sleep Onset)

Workspace for the sleep-onset track of the Neural Interfaces 2026 challenge:
predict, from a stream of five-second four-channel Muse EEG windows, how many
seconds remain until the first N2 sleep epoch (capped at 600 s).

Everything runs on one Windows machine (RTX 4060 Ti, 16 GB VRAM, 15.7 GB RAM).
Track 1 experiments may be running on the same GPU, so check `nvidia-smi` before
starting a long job.

**Start here:**

- Where are we and what is next? → [`docs/00-progress-and-index.md`](docs/00-progress-and-index.md)
- What do I type next? → [`docs/05-next-session-runbook.md`](docs/05-next-session-runbook.md)

## Layout

```text
neural-interfaces26-track3/
├── README.md                     this file
├── docs/                         research notes, numbered like Track 1
│   ├── 00-progress-and-index.md  status table + dated session log
│   ├── 01-environment-and-windows-notes.md
│   ├── 02-task-data-and-metric-primer.md
│   ├── 03-research-roadmap.md
│   ├── 04-submission-playbook.md
│   ├── 05-next-session-runbook.md
│   ├── 06-crash-recovery.md      what to do after a freeze / forced shutdown
│   ├── 07-reproducibility-and-script-policy.md   one script per experiment, provenance
│   └── explained/                plain-language series 001-005 (start here to learn)
├── experiments/
│   ├── README.md                 how experiments are named and recorded
│   └── configs/                  one record per experiment (SO-000, SO-001, ...)
├── code/                         tracked mirror of our scripts (made by sync-code.ps1)
├── sync-code.ps1                 refreshes code/ from 2026-competition/
├── submissions/                  built submission folders/ZIPs (git-ignored)
└── 2026-competition/             organizer repo checkout (do not commit)
    ├── .venv/                    the ONLY Python environment for this track
    ├── scripts/nb.py             NeuralBench launcher with the Windows shim
    ├── scripts/crashsafe.py      per-epoch resume checkpoints (see docs/06)
    ├── scripts/run_so001.py      EEGNet run: keeps checkpoint, metrics.json, run.log, resumable
    ├── scripts/explore_targets.py       SO-005: targets, metric weights, constants (no EEG)
    ├── scripts/bootstrap_time_only.py   SO-007: paired subject-level bootstrap
    ├── scripts/extract_features.py      band-power features for every window
    ├── scripts/countdown_experiment.py  SO-008: EEG countdown predictor, grouped CV (frozen)
    ├── scripts/provenance.py            records commit + script hashes beside results
    ├── scripts/record_provenance.py     retroactive, verified provenance for old results
    ├── scripts/experiments/             ONE SCRIPT PER NEW EXPERIMENT (copy _template.py)
    ├── scripts/check_environment.py
    ├── requirements/core.txt     pinned packages
    ├── neuralbench_config.json   Track 3 NeuralBench config (N_CPUS = 2)
    └── tracks/sleep_onset/       organizer's objective, solvers, templates
```

Unlike Tracks 1 and 2, **all commands run from inside `2026-competition`**
because the `.venv` and the helper scripts live there. The notes in `docs/` and
`experiments/` sit one level up so they are not mixed into the organizer's
git checkout.

## Git: what is tracked and how

This repository (`github.com/agteo/neural-interfaces26-track3`) is a **notes and
code log** for learning and progress tracking. It is not the Codabench
submission: that is a ZIP built from `submission.py` + weights (see
[`docs/04-submission-playbook.md`](docs/04-submission-playbook.md)).

`2026-competition/` is the organizer's own git repository, so this repo cannot
track files inside it, and it is git-ignored. Our helper scripts have to live
there so commands run from that folder keep working, so they are **mirrored**
into `code/` for tracking:

```powershell
.\sync-code.ps1        # copies scripts/, requirements/, neuralbench_config.json, submission .py sources
git add -A; git commit -m "..."; git push
```

`code/` is a read-only mirror — edit the originals under `2026-competition\`
and re-run the sync before committing.

## Repository boundaries

Tracked: `README.md`, `docs/`, `experiments/`, `code/`, `sync-code.ps1`.

Not tracked: `.venv`, datasets and caches (`C:\bch`, `BCI\data`, `BCI\cache`),
checkpoints, submission ZIPs, and the organizer's checkout itself.

The organizer repo was cloned at commit
`2b53aec91c111f8b5423b6674f096c48cc1a99af` (committed 2026-10-26). Record this
alongside any result you may later want to compare.

## Reproducibility record

For every serious run write down (use [`experiments/configs/TEMPLATE.md`](experiments/configs/TEMPLATE.md)):

- organizer-repo commit and NeuralBench version;
- dataset, split, seed, and the full resolved configuration;
- GPU, wall-clock time, and peak memory;
- validation and test metrics (`val/wbmae_stream_mean`, `test/wbmae_stream_mean`);
- the exact checkpoint that a submission was built from;
- any external data used (it must be declared in the final method description).
