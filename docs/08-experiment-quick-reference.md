# 08 — Experiment quick reference (refer to experiments by number)

Every experiment has an id `SO-NNN`. Use the number in conversation and on the
command line. From `2026-competition` with `(.venv)` active:

```powershell
python scripts\run.py list            # all experiments, status and script
python scripts\run.py show so008      # what it is, command, record, results
python scripts\run.py so008           # run it (extra options are passed to the script)
python scripts\run.py so008 --test    # quick check first: tiny settings, output in C:\bch\tests\SO-008
```

`--test` never writes to `experiments\results` and allows uncommitted scripts; its numbers
are not results. SO-000 and SO-001 have no test mode.

**Keep `--test` quick (a few minutes).** Its job is to prove that the script runs end to end
(files found, shapes line up, report and figure written), not to estimate anything. A test that
takes as long as a small experiment is not a test. Rules of thumb, from SO-015 and SO-016 (whose
first test modes took 10-20 minutes because they still fitted every variant):

- cut the *number of fits*, which is what costs time: 1 repeat, 2 folds, only a few variants (the
  control plus one of each kind), every 8th training window, a handful of trees;
- keep at least one variant of every code path (each kind of variant, each branch the full run takes);
- print the work size first (variants x folds x protocols) so a slow test is easy to spot;
- if the expensive part is an input cache (embeddings, features), let the test build a *tiny*
  cache (a few recordings) instead of loading the full one, where the code allows it.

**Long runs must resume after a freeze or shutdown.** Any script that takes more than a few
minutes saves each finished unit of work (a variant, a fold) atomically, keyed by a fingerprint
of its settings, and skips saved units when the identical command is run again
([06](06-crash-recovery.md)). The cross-validation harness `cv_scores` in
`so015_feature_ablation.py` does this per fold; use it, or copy the pattern. The `--test` for such
a script should include an interrupt-and-resume check (Ctrl+C partway, run again, same numbers).

Accepted forms: `so008`, `SO-008`, `008`, `8`. New experiment scripts in
`scripts/` named `soNNN_name.py` are picked up automatically. Every experiment
script carries its number in the file name (`scripts/so008_countdown_experiment.py`);
tooling such as `nb.py` and `provenance.py` is not numbered.

| # | What | Script / how | Headline result | Record |
|---|---|---|---|---|
| SO-000 | EEGNet `--debug` smoke run | `run.py so000` | pipeline works (62.08, not comparable) | [SO-000](../experiments/configs/SO-000.md) |
| SO-001 | EEGNet full run, seed 33 | `run.py so001` | W-bMAE **60.20** (ref 60.6); corr 0.14 | [SO-001](../experiments/configs/SO-001.md) |
| SO-002 | organizer median ZIP | not a script | returns 0.0 s ⇒ ≈ 77.6; do not upload | [SO-002](../experiments/configs/SO-002.md) |
| SO-003 | Benchopt `Torch-Linear` | `benchopt run ... training.yml` | 155.80 | [SO-003](../experiments/configs/SO-003.md) |
| SO-004 | SO-001 checkpoint packaged + replay | `submissions\SO-004-eegnet.zip` | 60.13 | [SO-004](../experiments/configs/SO-004.md) |
| SO-005 | targets, metric weights, constants | `run.py so005` | best constant 35 s = **60.74**; last 40 s = 53% of the score | [SO-005](../experiments/configs/SO-005.md) |
| SO-006 | constant 35 s submission | `submissions\SO-006-constant35.zip` | replay **60.74** | [SO-006](../experiments/configs/SO-006.md) |
| SO-007 | paired bootstrap, time-only vs constant | `run.py so007` | gain +4.4 to +4.9 s, but fragile | [SO-007](../experiments/configs/SO-007.md) |
| SO-008 | countdown predictor, EEG band power | `so008_extract_features.py` once, then `run.py so008` | CV **50.0 vs 62.0** (+12.0 s); smoothing hurts | [SO-008](../experiments/configs/SO-008.md) |
| SO-009 | SO-008 EEG model as a streaming submission | `run.py so009` (build + checks), then the Benchopt replay | replay **57.40** = offline; `submissions\SO-009-eeg-train.zip` | [SO-009](../experiments/configs/SO-009.md) |

Each experiment writes small results to `experiments\results\SO-NNN\` (including a
`provenance.json` naming the commit), and its record explains the hypothesis,
setup, decision rule and interpretation. Plain-language background is in
[`explained/`](explained/README.md); the rules for adding experiments are in
[07](07-reproducibility-and-script-policy.md).

| SO-010 | capacity / regularisation check of the EEG boosting model | `run.py so010 --test`, then `run.py so010` | pending | [SO-010](../experiments/configs/SO-010.md) |

**Next number: SO-025** (SO-024, the streaming package of the SO-023 model, is planned; SO-023, the N2-likeness score confirmation, is done: macro +3.51 s, a candidate. SO-020, the latent-onset filter, was abandoned after its `--test` run: structural problem, full run about 1.5 h). (SO-019, shorter-term context on the SO-016 model, is done: `extra_short_all` +0.41 s, a candidate by its rule.) (SO-018, the all-540 retraining of the SO-017 package, is done: replay within 1e-3 of offline.) (SO-017, the streaming package of the SO-016 model, is done: replay 53.3495 = offline.) (SO-015, the feature-family ablation, and SO-016, richer per-window
features, are done.) (SO-013, frozen REVE embeddings, is done and rejected; SO-014, the
EEG + time streaming package, is done: replay 55.1370 = offline.) Copy
`scripts\_template_experiment.py` to `scripts\so025_<name>.py` and write
`experiments\configs\SO-025.md` first.
