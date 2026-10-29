# 004 — The countdown predictor (SO-008)

**Status: completed.** The full run (3 repeats of 5-fold subject-grouped
cross-validation, 5,000 bootstrap draws) finished on 2026-10-29. Run it again with
`python scripts\run.py so008`. Numbers below are from that run.

## The idea

Inside a recording the target falls by 5 s per window. The reference networks
ignore that and collapse to a constant. We want a model that:

1. recognises, from the EEG, how close the person is to N2, and
2. can turn that into a prediction that decreases over the stream.

Step 1 is a regression problem on EEG features. Step 2 was our "countdown" idea:
convert the prediction `p` into an onset estimate `tau = t + p` (window end plus
predicted remaining time), smooth `tau` over time, and convert back with
`max(tau_smooth − t, 0)`.

## What the model sees (all strictly causal)

Per 5 s window (`so008_extract_features.py`, 36 s for all recordings): log band power
in delta, theta, alpha, sigma (spindle range) and beta, per channel and averaged
over channels, three band ratios, and an amplitude/artifact indicator: 29
numbers. `so008_countdown_experiment.py` then adds only **backward-looking** context:
exponential moving averages over the past (30 s and 120 s memory), and each
feature's difference from the recording's own first-minute baseline. Elapsed time
is a separate, optional input. No feature uses a later window, and none uses the
recording's length.

## The model and why its loss matches the metric

`HistGradientBoostingRegressor` with an **absolute-error loss weighted per
window**. A recording's W-bMAE is exactly a fixed weighted mean of its absolute
errors (each window's weight is its bin weight divided by the number of windows in
that bin and by the sum of the non-empty bins' weights), so minimising this
weighted L1 minimises the competition metric directly. Hyperparameters are fixed
in advance, not tuned: 150 trees, 15 leaves per tree, learning rate 0.06.

Three versions differ only in inputs: elapsed time only, EEG only, EEG plus time.
Comparing them separates "the machinery" from "the EEG".

## How we judge it

Same protocol as SO-007: subject-grouped K-fold over all 540 recordings (each
held-out person is unseen), paired per-recording differences against the best
constant, a subject-level bootstrap interval, the official 500/40 split, and a
separate look at the 6 early-onset recordings where the time-only table failed.

## Results (full run)

W-bMAE in seconds; D = gain over the best constant (61.99), with a 95% interval
from 5,000 subject-level bootstrap draws.

| Model | grouped CV | D (gain) | recordings improved | official test (40) | D on 6 early-onset |
|---|---:|---|---:|---:|---:|
| constant 35 s | 61.99 | — | — | 60.74 | — |
| time-only table | 57.71 | +4.29 [+2.16, +6.07] | 82% | 60.97 | −162.5 |
| boosting, time only | 56.99 | +5.00 [+3.02, +6.69] | 89% | 60.52 | −155.0 |
| boosting, **EEG only** | **50.43** | **+11.56 [+8.99, +13.78]** | 88% | 57.40 | −94.4 |
| boosting, **EEG + time** | **50.02** | **+11.98 [+9.14, +14.40]** | 88% | **55.14** | −119.8 |

Correlation of prediction with truth (out-of-fold, all windows): EEGNet 0.14
(SO-001), time-only table 0.29, **EEG only 0.43, EEG + time 0.47**.

Countdown smoothing of the onset estimate (EEG + time):

| smoothing a | 1 (none) | 0.3 | 0.1 | 0.03 |
|---|---:|---:|---:|---:|
| grouped-CV W-bMAE | **50.02** | 50.61 | 56.03 | 67.29 |

## What this shows (and what it does not prove)

- **The EEG carries real signal.** A weighted-L1 model on simple band-power
  features beats the constant by about 12 s across all recordings (interval
  +9.1 to +14.4, far from zero), improves 88% of recordings, and its correlation is
  3× the reference network's. The earlier smoke run (3 folds, 1 repeat) gave
  +11.7, so the result is stable.
- **The countdown smoothing does not help.** It is neutral at its lightest
  setting and clearly worse when stronger, in both the smoke and the full run. The
  idea as implemented is rejected. I have not diagnosed why (a guess, untested:
  the estimate `t + p` is biased where the true remaining time exceeds the 600 s
  cap, and smoothing carries that bias forward).
- **Where the gain comes from, and where it does not.** MAE per true-time bin
  (0–40 / 40–90 / 90–300 / 300–600 s): constant 17 / 28 / 157 / 483; EEG + time
  25 / 32 / 94 / 343. The model is *worse* than a constant in the last 90 seconds
  and much better in the 90–600 s range. Weighting by each bin's share of the
  score (53 / 27 / 16 / 5%) gives a rough per-bin effect of about +4.3 s and
  +1.2 s in the first two bins, and −9.8 s and −6.7 s in the last two (net about
  −11 s). Those are back-of-envelope figures. Since the last 90 seconds carry
  79% of the score, matching the constant there while keeping the gains would
  score roughly 48.
- **Early-onset recordings are still a loss**, but a smaller one than the
  time-only table's: −94 (EEG only) and −120 (EEG + time) against −163. Using the
  typical gain and this loss, break-even is where early-onset recordings reach
  about 12% (EEG only) or 10% (EEG + time) of the cohort, against 3.7% for the
  time-only table and 1.1% observed publicly. That assumes the per-group gains
  carry over to the unseen sealed cohort.
- **EEG alone or EEG plus time?** Adding elapsed time gives only a small
  improvement (50.02 vs 50.43) and more early-onset loss, so EEG-only is the more
  robust choice. It is not strictly time-free (see below).
- **Official test:** the EEG + time model scores 55.14 (constant 60.74), in the
  range of the organizers' own unpublished W-bMAE-aware experiments (57.2, 55.9).
  Its interval is about ±14 s, so by itself the test set is consistent with a gain
  and does not prove one. Grouped CV over all 540 recordings is the stronger
  evidence.

## Cautions

- 14 variants were compared on the same folds, so the best-looking one is mildly
  optimistic. All are reported.
- "EEG only" is not strictly time-free: baseline-relative features are exactly
  zero at the start of a recording, which implicitly tells the model it is early.
  That is legitimate causal information, but it is not pure EEG.
- Hyperparameters were not tuned, and no check yet shows which feature families
  (alpha, theta, spindle band, amplitude) matter.
- A submission must compute these features inside Codabench's one-window-at-a-time
  loop and carry the moving averages as state. `scikit-learn`, `scipy` and `mne`
  are in the worker's `requirements.txt`; its scikit-learn version may differ from
  ours (1.9.1), and a pickled model may not load across versions (unverified).

## Run it yourself

```powershell
python scripts\so008_extract_features.py   # once (36 s): builds C:\bch\features\muse_bandpower_v1.npz
python scripts\run.py so008          # full run, CPU only, roughly 20 minutes
```

Outputs go to `experiments/results/SO-008/` (`report.txt`, `summary.json`,
`countdown.png`, `provenance.json`). `python scripts\so008_countdown_experiment.py
--figure-only` re-draws the figure in seconds from the saved predictions. The
script is frozen at its commit (see [07](../07-reproducibility-and-script-policy.md)).

## Next steps

1. Package the model as a streaming `submission.py` (a new `scripts/so009_*`
   script), check it with the local Benchopt replay, and test the scikit-learn
   version question in warm-up.
2. Focus on the last minute: a feature ablation by family and a near-onset
   detector feeding the regressor.
3. Diagnose why smoothing hurts; try a cap-aware smoother or a hazard model.
