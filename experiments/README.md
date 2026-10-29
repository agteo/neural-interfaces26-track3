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

| ID | Title | Status |
|---|---|---|
| [SO-000](configs/SO-000.md) | EEGNet `--debug` smoke run | pending |
| [SO-001](configs/SO-001.md) | EEGNet full run, seed 33 | planned |
