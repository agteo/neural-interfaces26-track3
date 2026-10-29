# scripts/experiments — one script per experiment

Convention (see `docs/07-reproducibility-and-script-policy.md`):

- **Each new experiment gets its own script here**, named by its id:
  `so009_feature_ablation.py`, `so010_near_onset_detector.py`, ... Copy
  `_template.py`.
- **A script that produced a reported result is frozen.** Do not edit it; make a
  new script for a variant.
- **Shared code stays in `scripts/`** as ordinary modules (`explore_targets.py`,
  `extract_features.py`, `bootstrap_time_only.py`, `crashsafe.py`,
  `provenance.py`). Changing one of them must not change any earlier reported
  number (re-run its quick check before and after).
- Every script calls `require_committed()` before a real run and
  `write_provenance()` after, so each results folder contains a
  `provenance.json` that names the exact commit.

Scripts from before this convention (`explore_targets.py`,
`bootstrap_time_only.py`, `countdown_experiment.py`, `run_so001.py`, `nb.py`)
stay where they are because documented commands and a run in progress use those
paths. Their provenance is attached retroactively with `record_provenance.py`.
