# 002 — The task, the data, and the metric

Everything we conclude later depends on understanding how the score is built, so
this page is worth reading slowly.

## The data

Public Muse data (NEMAR `nm000287`): **540 at-home recordings from 203
participants**, four dry electrodes (TP9, AF7, AF8, TP10) at 128 Hz. Each
recording ends exactly 300 s after the person's first N2 epoch and has one
annotation, `n2_onset` (seconds from the start). The supplied split has **500
training and 40 test recordings**; all 40 test participants also appear in
training. (The sealed phase adds unseen participants.)

Useful facts we measured (SO-005):

- Median time to first N2 is about 690 s (5th–95th percentile 270–1368 s).
- 58% of recordings are long enough to contain windows with a true target above
  600 s; 30% of all windows sit at the 600 s cap.
- A few recordings reach N2 very early: 6 of 540 (1.1%) within 3 minutes.

## From recording to windows to targets

A recording is cut into contiguous 5 s windows from the start up to the first N2
epoch. For the window that **ends** at time `t`:

```
target(t) = clip(n2_onset - t, 0, 600)   # seconds still to go
```

So within one recording the target *counts down* by 5 s per window, from up to
600 s to 0. The model sees windows one at a time, in order, and may remember the
past within a recording but nothing from earlier recordings.

**A leakage trap the dataset documents:** because every recording ends 300 s
after N2, the *length* of a recording reveals its onset. The evaluator never
passes the length to the model, and we never use it as an input.

## The metric: W-bMAE (lower is better, in seconds)

1. For each recording, group its windows by their **true** time-to-onset into
   `[0,40)`, `[40,90)`, `[90,300)`, `[300,600]` seconds.
2. Compute the mean absolute error inside each non-empty group.
3. Combine with weights **10, 5, 3, 1** (closest to onset weighs most),
   dividing by the sum of the weights of the non-empty groups.
4. Average over recordings.

Because of the weighting, windows are not equal. We measured how much of the
score each group carries:

| True time to onset | share of windows | share of the score |
|---|---:|---:|
| 0–40 s | 7% (per recording) | **53%** |
| 40–90 s | 9% | 27% |
| 90–300 s | 34% | 16% |
| 300–600 s | 50% | 5% |

**The last 40 seconds decide more than half the score.** The first five minutes,
where most windows are, decide about 5%.

## What a "do nothing" predictor scores

The best single constant is **35 s**, which scores **60.74** on the test set
(the organizers publish 60.7). Compare other constants: 0 s → 77.6; 120 s → 97.5;
300 s → 238; 600 s → 522. A constant of 300 s has a much better plain MAE (194 s
vs 339 s) but a far worse W-bMAE, which shows how strongly the metric rewards
predicting low.

This is why "60" is the number to beat, and why reference models near 60 have
learned almost nothing (see [003](003-baselines-and-lessons.md)).

## The four columns you will see (leaderboard and Benchopt replay)

All are computed from the same predictions, all in seconds, and lower is better. For each
5 s window the error is `|prediction - true countdown|`, where the true countdown is
`first_N2 - t`, clipped to 0-600 s.

| Column | What it is | Why it matters here |
|---|---|---|
| **MAE** | plain mean of the errors over all windows | dominated by the many far-from-onset windows (true countdown 300-600 s, half of all windows); a diagnostic, not the ranking |
| **bMAE** | MAE inside each true-time bin ([0,40), [40,90), [90,300), [300,600] s), then the non-empty bins averaged with **equal** weight | stops the far-from-onset windows from swamping the near-onset ones |
| **W-bMAE** | the same bins combined with weights **10, 5, 3, 1**, per recording, then averaged over recordings | **the ranking metric**; the last 40 s carry 53% of it |
| **Duration** | wall-clock time Codabench took to run the submission on the test set | not a score; the cap is 60 min on one A100 |

The columns differ a lot for the same model because the weights favour the near-onset bins,
where the model is relatively good, while the far bins have errors of hundreds of seconds.
SO-014 example: W-bMAE 55.14, bMAE 129.86, MAE 246.61. A lower MAE does not mean a lower
W-bMAE (a constant 300 s has a better MAE than a constant 35 s but a far worse W-bMAE).

**Duration is an inference, not a documented fact.** It is not defined in our scripts or the
rules we recorded; the reading "evaluation wall-clock time" fits the numbers: SO-014 took
**26.63 s** on Codabench, against about 49 s for our own SO-009 Benchopt replay (startup
included) and about 1.2 ms of model time per window. If the leaderboard page defines it
differently, trust that page.

**Codabench matched our local replay exactly** (SO-014 warm-up upload, 2026-10-30): W-bMAE
55.14, bMAE 129.86, MAE 246.61, identical to the Benchopt replay. The worker's numerics,
the streaming path and the time features therefore behave as offline. The public score is
still the seen-only, 40-recording, noisy test; the sealed macro-average decides.

## Why the public test set is a weak judge

Only 40 recordings, one of which is an early-onset outlier (onset 60 s). Its
standard error is large (about 7 s on a typical difference), and its labels are
public, so it can be over-fit. We therefore use **subject-grouped
cross-validation over all 540 recordings** for decisions, and the public test for
sanity checks only. The sealed phase also scores seen and unseen participants
separately, then averages them.

## Glossary

- **N2:** a light-sleep stage; the target is the earliest epoch scored N2.
- **Causal / streamed:** the model sees only the current and earlier windows.
- **Seen / unseen sleeper:** a participant in / not in the public training data.
- **Subject-grouped CV:** folds are split by person, so no person is in both the
  training and held-out part; it mimics unseen participants.
