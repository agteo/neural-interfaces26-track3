# scripts — naming

**Experiment scripts carry their experiment number**: `soNNN_name.py`. Refer to an
experiment by its number (`SO-008`) and run it with `python scripts\run.py so008`.

| File | Experiment / role |
|---|---|
| `so001_run_eegnet.py` | SO-001 (and SO-000 with `--debug`): NeuralBench EEGNet, keeps checkpoint, resumable |
| `so005_explore_targets.py` | SO-005: targets, metric weights, constant baselines. Also the shared module for windows, targets and scoring (`load_sessions`, `build_windows`, `Scorer`) |
| `so007_bootstrap_time_only.py` | SO-007: paired subject-level bootstrap. Also provides `cluster_bootstrap` |
| `so008_extract_features.py` | SO-008 step 1: band-power features per window (also the feature source for later experiments) |
| `so008_countdown_experiment.py` | SO-008 step 2: the countdown predictor |
| `so009_build_submission.py` | SO-009: trains the SO-008 EEG model, checks streaming-vs-offline equivalence, writes the Codabench ZIP |
| `so009_submission.py` | SO-009: the submission source (copied unchanged to `submission.py`): streaming features + numpy tree evaluation |
| `so010_capacity_check.py` | SO-010: capacity / regularisation variants of the EEG boosting model (the first script with its own `--test`) |
| `_template_experiment.py` | starting point for the next script (copy to `so010_<name>.py`) |

**Tooling (not experiments, not numbered):** `nb.py` (NeuralBench launcher with the
Windows shim), `crashsafe.py` (per-epoch resume), `provenance.py` and
`record_provenance.py` (reproducibility records), `run.py` (run by number),
`check_environment.py`, `env.ps1`.

**Test before the real run:** `python scripts\run.py soNNN --test` (tiny settings, output in
`C:\bch\tests\SO-NNN`, never in `experiments/results`).

Rules: a script that produced a reported result is frozen; a variant is a new
numbered script; the numbered modules other scripts import must not change any
earlier result. See `docs/07-reproducibility-and-script-policy.md`.

Renamed on 2026-10-29 (history before this is under the old names):
`explore_targets.py` → `so005_explore_targets.py`, `bootstrap_time_only.py` →
`so007_bootstrap_time_only.py`, `extract_features.py` →
`so008_extract_features.py`, `countdown_experiment.py` →
`so008_countdown_experiment.py`, `run_so001.py` → `so001_run_eegnet.py`.
