# Experiments

One markdown record per experiment in `configs/`, named `SO-NNN.md` (SO = sleep
onset). Create the record **before** launching the run (hypothesis, controls,
decision rule), then fill in results afterwards. Copy
[`configs/TEMPLATE.md`](configs/TEMPLATE.md).

Status vocabulary: `planned` → `running` → `completed` | `failed` | `abandoned`.
Decision vocabulary: `promote`, `investigate`, `reject`, `readiness only`.

The status table lives in
[`../docs/00-progress-and-index.md`](../docs/00-progress-and-index.md); keep it
in sync. Run outputs themselves (checkpoints, caches, raw job files) stay under
`C:\Users\alext\Documents\BCI\results` and are not copied here — only small
metric summaries and resolved configurations belong in these records.

## Index

Refer to experiments by number. `python scripts\run.py list` prints this live
(from `2026-competition`); see also [docs/08](../docs/08-experiment-quick-reference.md).

| ID | Title | Status |
|---|---|---|
| [SO-000](configs/SO-000.md) | EEGNet `--debug` smoke run | completed |
| [SO-001](configs/SO-001.md) | EEGNet full run, seed 33 | completed |
| [SO-002](configs/SO-002.md) | organizer median ZIP (do not upload) | built |
| [SO-003](configs/SO-003.md) | Benchopt Torch-Linear | completed |
| [SO-004](configs/SO-004.md) | SO-001 checkpoint packaged + replay | replayed, not uploaded |
| [SO-005](configs/SO-005.md) | targets, metric weights, constants | completed |
| [SO-006](configs/SO-006.md) | constant 35 s submission | replayed, not uploaded |
| [SO-007](configs/SO-007.md) | paired bootstrap: time-only vs constant | completed |
| [SO-008](configs/SO-008.md) | countdown predictor on EEG band power | completed |
