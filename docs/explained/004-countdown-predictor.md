# 004 — The countdown predictor (SO-008)

**Status: scripts built and smoke-tested. The full run is yours to launch** (commands
below). The numbers on this page come from a *reduced smoke run* (3 folds,
1 repeat, 300 bootstrap draws) and are preliminary.

## The idea

Inside a recording the target falls by 5 s per window. The reference networks
ignore that and collapse to a constant. We want a model that:

1. recognises, from the EEG, how close the person is to N2, and
2. can turn that into a prediction that decreases over the stream.

Step 1 is a regression problem on EEG features. Step 2 was our "countdown"
idea: convert the prediction `p` into an onset estimate `tau = t + p` (window end
plus predicted remaining time), smooth `tau` over time, and convert back with
`max(tau_smooth − t, 0)`. A consistent onset estimate would produce a clean
countdown.

## What the model sees (all strictly causal)

Per 5 s window (`extract_features.py`, 36 s for all recordings): log band power
in delta, theta, alpha, sigma (spindle range) and beta, per channel and averaged
over channels, three band ratios, and an amplitude/artifact indicator: 29
numbers. Then `countdown_experiment.py` adds only **backward-looking** context:
exponential moving averages over the past (30 s and 120 s memory), and each
feature's difference from the recording's own first-minute baseline. Elapsed
time is a separate, optional input. No feature uses a later window, and none
uses the recording's length.

## The model and why its loss matches the metric

`HistGradientBoostingRegressor` with an **absolute-error loss weighted per
window**. A recording's W-bMAE is exactly a fixed weighted mean of its absolute
errors (each window's weight is its bin weight divided by the number of windows
in that bin and by the sum of the non-empty bins' weights), so minimising this
weighted L1 minimises the competition metric directly. Hyperparameters are fixed
in advance (not tuned): 150 trees, 15 leaves per tree, learning rate 0.06.

Three versions, differing only in inputs: elapsed time only, EEG only, EEG plus
time. Comparing them separates "the machinery" from "the EEG".

## How we judge it

Same protocol as SO-007: subject-grouped K-fold over all 540 recordings (so each
held-out person is unseen), paired per-recording differences against the best
constant, a subject-level bootstrap interval, the official 500/40 split, and a
separate look at the 6 early-onset recordings where the time-only table failed.

## Preliminary results (smoke run: 3 folds, 1 repeat)

W-bMAE in seconds; D = gain over the best constant; intervals from 300 bootstrap
draws.

| Model | grouped CV | D (CV) | official test (40) | D on early-onset (6 recs) |
|---|---:|---:|---:|---:|
| constant 35 s | 61.99 | — | 60.74 | — |
| time-only table | 57.24 | +4.8 [+2.8, +6.2] | 60.97 | −155 |
| boosting, time only | 56.71 | +5.3 | 60.52 | −148 |
| boosting, **EEG only** | **50.60** | **+11.4 [+8.5, +13.3]** | 57.40 | −85 |
| boosting, **EEG + time** | **50.30** | **+11.7 [+9.0, +13.9]** | 55.14 | −114 |

Correlation of prediction with truth (out-of-fold, all windows): EEGNet 0.14
(SO-001), time-only table 0.30, **boosting EEG-only 0.43, EEG + time 0.47**.

## What this suggests (and what it does not prove)

- **The EEG carries real signal.** A weighted-L1 model on simple band-power
  features improves on the constant by about 11 s across all recordings, with an
  interval far from zero, and its correlation is 3× the reference network's.
- **Where the gain comes from:** the 90–600 s range. Out-of-fold errors: 94 s vs
  157 s for the constant in the 90–300 s bin, about 340 s vs 483 s in the
  300–600 s bin. In the last 40 s the model is *worse* than the constant (26 s
  vs 17 s). So it separates "far from sleep" from "approaching sleep" but does
  not yet pin down the final minute, which carries 53% of the score.
- **Early-onset recordings are still a loss** (−85 to −114 s each), though much
  less than for the time-only table (−155). EEG evidence softens that failure but
  does not fix it.
- **The countdown smoothing did not help in this form.** Smoothing the onset
  estimate was neutral at its lightest setting (50.87 vs 50.30) and clearly worse
  at heavier smoothing (56.1 and 66.8). The idea as implemented is not supported.
  I have not diagnosed why (a candidate: the estimate `t + p` is biased where the
  true remaining time exceeds the 600 s cap, so smoothing carries that bias
  forward; that is a guess, untested).
- On the 40 test recordings the EEG + time model scores 55.14 (vs 60.74), which
  is in the range of the organizers' own unpublished W-bMAE-aware experiments
  (57.2 and 55.9). Its interval is about ±15 s, so on the test set alone this is
  consistent with a gain, not proof of one.

## Cautions

- This is a reduced smoke run. Fold count, repeat count and bootstrap draws are
  all below what the final run uses, so treat the figures as indicative.
- 14 variants were compared on the same folds, so the best-looking one is
  mildly optimistic. All are reported.
- "EEG only" is not strictly time-free: baseline-relative features are exactly
  zero at the start of a recording, which implicitly tells the model it is early.
  That is legitimate causal information, but it is not pure EEG.
- Hyperparameters were not tuned, and no check yet shows how much each feature
  family (alpha, theta, spindle band, amplitude) contributes.
- A real submission also needs `submission.py` to compute these features inside
  Codabench's one-window-at-a-time loop, carry the moving averages as state, and
  only import packages the worker image has (scikit-learn availability there is
  not yet verified).

## Run it yourself

From `2026-competition` with `(.venv)` active (the feature file is already built):

```powershell
python scripts\extract_features.py            # only if C:\bch\features\muse_bandpower_v1.npz is missing
python scripts\countdown_experiment.py        # full run: 5 folds x 3 repeats, 5000 bootstrap draws
```

It fits 45 models in the cross-validation plus 3 for the official split. The
smoke run's 9 fits took about 3.5 minutes, so expect roughly 15–25 minutes. It
uses only the CPU (not the GPU), so it will compete with a Track 1 job for CPU
time. Outputs go to `experiments/results/SO-008/` (`report.txt`, `summary.json`,
`countdown.png`). Quick-check variant: `--repeats 1 --folds 3 --boot 300`. The run also saves its
out-of-fold predictions (`oof_repeat0.npz`, not tracked by git), so
`python scripts\countdown_experiment.py --figure-only` re-draws the figure in
seconds without refitting anything.

## Next steps

1. Run the full experiment and replace the preliminary table.
2. Diagnose why smoothing hurt; try smoothing the prediction in a way that
   respects the cap, or a hazard-style model.
3. Add a feature-family ablation to see which signals matter.
4. Package a model into `submission.py` with streaming feature state, and check
   it with the local Benchopt replay before any upload.
