# Neural Interfaces 2026 — Track 3 (Sleep Onset)

**Write-up:** [Three EEG decoding challenges: what worked and what didn't](https://alexteo.com/blog/eeg-decoding-challenges-2026.html) · [technical notes for all three tracks](https://alexteo.com/blog/eeg-decoding-challenges-2026-annex.html)

## About this repository

My entry for Track 3 (sleep onset) of the
[Neural Interfaces 2026 challenge](https://neural-interfaces26.github.io/), part of the Brain and
Body Workshop at NeurIPS 2026. From a stream of 5-second windows of four-channel Muse
headband EEG, the model predicts how many seconds remain until the person falls asleep
(the first N2 sleep epoch, capped at 600 s).

**Result:** sealed macro W-bMAE of 38.00 s (lower is better). Always guessing the best
constant scores 60.7 s, and the organisers' sealed EEGNet baseline about 54 s. The leaders
were at about 32–33 s, and I finished outside the top 100.

**How this was done:** on one home PC with an Nvidia RTX 4060 Ti (16 GB). I used Claude and ChatGPT agents as research assistants: they helped
write the experiment and training scripts and keep these notes. Where the notes mention
a "review" or "review pass", that was an AI model checking the evidence and suggesting
next steps. "I" in the notes is me; "we" is me working with those assistants.

No datasets, checkpoints or submission files are included. The datasets keep their own
licences, so download them from the original sources.

## Working notes

Everything runs on one Windows machine (RTX 4060 Ti, 16 GB VRAM, 15.7 GB RAM).
Track 1 experiments may be running on the same GPU, so check `nvidia-smi` before
starting a long job.

**Start here:**

- What did we build and what did we learn? → [`docs/10-project-summary.md`](docs/10-project-summary.md)
- Where are we and what is next? → [`docs/00-progress-and-index.md`](docs/00-progress-and-index.md)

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
│   ├── 06-crash-recovery.md      what to do after a freeze / forced shutdown
│   ├── 07-reproducibility-and-script-policy.md   one script per experiment, provenance
│   ├── 08-experiment-quick-reference.md          SO-NNN numbers, how to run each
│   ├── 10-project-summary.md     final write-up: result, model, lessons, risks
│   └── explained/                plain-language series 001-005 (start here to learn)
├── experiments/
│   ├── README.md                 how experiments are named and recorded
│   └── configs/                  one record per experiment (SO-000, SO-001, ...)
├── code/                         tracked mirror of our scripts (made by sync-code.ps1)
├── sync-code.ps1                 refreshes code/ from 2026-competition/
├── submissions/                  built submission folders/ZIPs (git-ignored)
└── 2026-competition/             organizer repo checkout (do not commit)
    ├── .venv/                    the ONLY Python environment for this track
    ├── scripts/                  EXPERIMENT SCRIPTS ARE NUMBERED: soNNN_name.py (see scripts/README.md)
    │   ├── so001_run_eegnet.py          SO-001 (and SO-000 with --debug): EEGNet, keeps checkpoint, resumable
    │   ├── so005_explore_targets.py     SO-005: targets, metric weights, constants (also the shared window/score module)
    │   ├── so007_bootstrap_time_only.py SO-007: paired subject-level bootstrap
    │   ├── so008_extract_features.py    SO-008 step 1: band-power features per window
    │   ├── so008_countdown_experiment.py SO-008 step 2: EEG countdown predictor (frozen)
    │   ├── _template_experiment.py      copy to so009_<name>.py for the next experiment
    │   ├── run.py                       run/inspect by number: run.py list | show so008 | so008
    │   ├── nb.py, crashsafe.py          tooling: NeuralBench launcher + Windows shim, per-epoch resume
    │   ├── provenance.py, record_provenance.py   tooling: commit + script hashes beside results
    │   └── check_environment.py, env.ps1         tooling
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
