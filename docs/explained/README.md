# Explained: what we have been doing, in plain language

A narrative companion to the working notes in `docs/00`–`06`. Read in order:

| # | Note | What it explains |
|---|---|---|
| 001 | [Experiment setup](001-experiment-setup.md) | the tools, the machine, the folder layout, every Windows workaround and why |
| 002 | [The task, data and metric](002-task-and-metric.md) | what is predicted, how W-bMAE works (and the MAE, bMAE, Duration columns), why 35 s is the number to beat |
| 003 | [Baselines and lessons](003-baselines-and-lessons.md) | SO-000 to SO-007, in order, and what each taught us |
| 004 | [The countdown predictor](004-countdown-predictor.md) | the EEG-based model, its early results, its caveats, how to run it |
| 005 | [Submissions and rules](005-submission-and-rules.md) | the ZIP contract, quotas, the audit, what to upload and when |
| 006 | [Evaluation protocols and glossary](006-evaluation-protocols-and-glossary.md) | folds, repeats, protocols U and S, the bootstrap, and a glossary of acronyms (PCA, EMA, CV, HGB, ...) |
| 007 | [SO-015 and next steps](007-so015-ablation-and-next-steps.md) | what the feature ablation does, what we hope to see, and what long memory (a sequence model) or one band or sensor pair (targeted features) would mean |

For the exact numbers and decisions per experiment, see
`experiments/configs/` and the status table in
[`../00-progress-and-index.md`](../00-progress-and-index.md).
