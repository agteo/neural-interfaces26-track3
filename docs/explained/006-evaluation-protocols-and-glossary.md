# 006 — How we evaluate (folds, repeats, protocols U and S) and a glossary of acronyms

Plain-language companion to the progress lines you see while an experiment runs, for example

```
repeat 1/3 protocol U fold 2/5 (310 s)
```

(printed by `so012_seen_unseen.py` and `so013_reve_boosting.py`). For the metric itself see
[002](002-task-and-metric.md).

## Why cross-validation

The model must be scored on recordings it was not trained on. The 40-recording public test
set is too small and noisy for that (about ±14 s). So we use all 540 recordings:

1. split the recordings into 5 parts (**folds**);
2. train on 4 parts, predict the 5th;
3. rotate until every recording has a prediction from a model that never saw it.

Each of those rounds is a **fold**. "Fold 2/5" means the second round of five. Every
round fits every variant, so the cost is rounds x variants fits.

## Repeats

The whole 5-fold procedure is run **3 times** with different random fold assignments
("repeat 1/3"), and the scores are averaged. This reduces the luck of any single split.

## Protocol U and protocol S

The sealed ranking averages two groups of test recordings, so we imitate both. The two
protocols differ only in how the folds are made.

| | **U (unseen)** | **S (seen)** |
|---|---|---|
| Question | how well do we do on a **new person**? | how well do we do on a **new night from a person we already have**? |
| Folds | split by **person**: nobody is in both train and test | split by **recording**, with each sleeper's recordings forced into different folds |
| Training set | never contains the held-out person | always contains another recording of the held-out person |
| Held out | all 540 recordings | only sleepers with 2 or more recordings |
| Difficulty | harder | about 2 s easier in SO-012 |

Sleepers with a single recording cannot be held out in S, so they always stay in training
there. The sealed score is the **macro-average** of the two: `(U + S) / 2`. SO-008 to SO-011
only measured U; SO-012 added S.

## What one progress line costs

For each repeat x protocol x fold, the SO-013 script:

1. fits PCA on the **training-fold windows only** (nothing from the held-out recordings);
2. trains the three boosting variants on the training recordings;
3. predicts the held-out recordings and stores the predictions.

After all folds it scores each recording, compares the variants and runs the bootstrap. For
SO-013 that is 3 repeats x 2 protocols x 5 folds = 30 rounds of 3 fits (about 90 boosting
fits), plus one fit per variant for the official split.

## Fixed seeds and the parity check

The fold assignments come from fixed random streams (`default_rng(33)` for U, as in SO-008;
`[33, 12]` for S, as in SO-012; `[33, 13]` for the bootstrap). The control therefore sees
exactly the folds it saw before. The script checks that the control's scores equal SO-008 and
SO-012 to 1e-6. If the parity line says OK, the comparison between variants is fair, because
only the input columns differ.

## Bootstrap confidence intervals

The intervals are a **sleeper-level cluster bootstrap**: resample *sleepers* (not
recordings) with replacement 5,000 times and recompute every score. Recordings from one
person are not independent, so resampling recordings would give intervals that are too
narrow. "Interval excludes zero" is how our decision rules read an improvement.

## Glossary

| Term | Meaning |
|---|---|
| **A100** | the NVIDIA GPU the competition worker uses; evaluation is capped at 60 minutes on one |
| **B = 1** | batch size one: the model gets a single window per call, as the streaming evaluator feeds it |
| **Benchopt** | the benchmarking tool the organizers use; `benchopt run ...` replays a submission locally |
| **bMAE** | binned MAE: the MAE inside each true-time bin, bins averaged with equal weight |
| **Bootstrap** | resampling the data many times to see how much a number would move by chance |
| **CI** | confidence interval; here the 95% interval from the bootstrap |
| **Causal** | uses only the current and earlier windows, never later ones |
| **CUDA** | NVIDIA's GPU software layer; `torch` uses it when a GPU is available |
| **CV** | cross-validation (the fold procedure above) |
| **EEG** | electroencephalography: the brain-signal recording (here 4 Muse channels, 128 Hz) |
| **EMA** | exponential moving average: a running average that forgets the past gradually; our features use half-lives of 30 s and 120 s, computed backwards in time only |
| **Embedding** | a fixed-length vector of numbers that a neural network produces for an input (REVE gives 512 per window) |
| **Fold** | one held-out part of the cross-validation |
| **GPU** | graphics processor; needed for REVE extraction, not for the boosting models |
| **HGB** | `HistGradientBoostingRegressor`, our boosting model (many small decision trees added one after another) |
| **Hz** | samples per second (128 Hz for the Muse data, 200 Hz for REVE) |
| **MAE** | mean absolute error: the average of `|prediction - truth|` in seconds |
| **Macro-average** | the plain average of the seen and unseen scores, as the sealed ranking computes it |
| **N2** | a light-sleep stage; the target is the time until the first N2 epoch |
| **NaN** | "not a number": a missing value; the boosting models handle it |
| **OOF** | out-of-fold: a prediction for a recording made by a model that was not trained on it |
| **Parity check** | rerunning an old result and requiring the same number to 1e-6 before trusting new work built on it |
| **PCA** | principal component analysis: finds the directions in which a set of vectors varies most and keeps the first few. We shrink REVE's 512 numbers per window to 32 so the boosting model is not swamped. It is fitted inside each training fold only, so no held-out data leaks in |
| **PSD** | power spectral density: how much signal power sits at each frequency (computed with Welch's method) |
| **REVE** | a pretrained EEG foundation model (`brain-bzh/reve-base`); we use it frozen, without further training |
| **Sealed / warm-up** | the two Codabench phases: warm-up is practice (seen sleepers only, "indicative only"); sealed is the final ranking |
| **Seen / unseen sleeper** | a person who is / is not in the public training data |
| **SO-NNN** | our numbered experiments, each with a record in `experiments/configs/` |
| **W-bMAE** | weighted binned MAE (weights 10, 5, 3, 1 over the bins nearest to onset first): the ranking metric |
| **ZIP / submission** | the package uploaded to Codabench: `submission.py`, model files and a config at the ZIP root |
