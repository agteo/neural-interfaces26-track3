# 02 — Task, data and metric primer

Read this once, then use it as reference. Sources: the Track 3 NeuralBench
guide, `tracks/sleep_onset/README.md`, and `codabench/pages/scientific_faq_sleep.md`.

## The task in one paragraph

A person wears a four-channel Muse headband at home. A recording is chopped into
contiguous, non-overlapping **5 s windows** (`(1, 4, 640)`: channels TP9, AF7,
AF8, TP10 at 128 Hz, in microvolts, unfiltered, unscaled). Windows arrive
**one at a time, in order, from the start of the recording until the first N2
epoch**. For each window the model returns the number of seconds it thinks
remain until the first N2 epoch. The true target for a window ending at `t` is
`clip(first_N2 − t, 0, 600)`.

## What "causal and streamed" means for you

- `predict(X)` gets only the EEG tensor — no subject ID, no recording ID, no
  labels, no seen/unseen flag, no recording length.
- Each recording starts from a fresh `copy.deepcopy` of your model and a call to
  the optional `reset_state()`. The model must support `deepcopy`.
- Inside a recording the model **may keep state**: recurrent state, running
  averages, past windows, and a counter of windows seen (the elapsed time since
  the stream began is explicitly valid causal context). It must never look at
  future windows and must carry nothing to the next recording.
- State size is limited by the worker memory limit; the evaluation has a
  one-hour limit in total.

## The data

Public: NEMAR `nm000287` (Muse, "Interaxon2026Muse"): 540 at-home recordings
from 203 participants, ≈ 157.5 h, one first-N2 annotation per recording and
signal-quality flags; CC BY-NC-SA 4.0. Supplied split: 500 train + 40 test
recordings. In NeuralBench: 170 train / 33 validation subjects (412 / 88
recordings) plus the 40 test recordings; validation subjects have no test
session.

Properties worth keeping in mind:

- Muse recordings are curated to ≤ 30 min before N2, so streams are at most
  ≈ 30 min long; a window's target is capped at 600 s, so the first part of a
  long stream all has target 600.
- The NeuralBench page notes that every N2 onset sits exactly 300 s before the
  end of the recording file. The model never receives the recording length, and
  you must not build features that would use it.
- All warm-up test participants also appear in training. The public data has
  **no unseen sleepers**, so the warm-up score cannot approximate the sealed
  score, which macro-averages seen and unseen.

## The metric: W-bMAE (lower is better, seconds)

1. Per recording, group windows by their **true** time-to-onset into
   [0, 40), [40, 90), [90, 300), [300, 600].
2. Compute MAE inside each non-empty group.
3. Combine: `Σ weight × MAE / Σ weight`, weights 10, 5, 3, 1 (only non-empty
   groups count).
4. Average over recordings equally.

Consequences:

- Errors right before onset cost 10× as much as errors far from it. A model
  that is accurate when sleep is near matters far more than one that is
  accurate overall.
- A constant prediction cannot do well in every bin: the constant minimising
  error is a compromise between bins. NeuralBench's reference constant gets
  60.7 s (selected on validation).
- Unweighted binned MAE and plain MAE over all windows are logged as diagnostics
  only.
- Sealed final: compute W-bMAE separately on seen and unseen sleepers, then
  average the two.

NeuralBench trains with `MSELoss` weighted by 0.0001 (targets are in
[0, 600]), samples with `RegressionBinSampler` over the same four bins, and
selects the checkpoint on `val/wbmae_stream_mean` (patience 7, max 40 epochs).
Headline test metric: `test/wbmae_stream_mean`.

## Streamed vs batch tasks

Always train on **`_sleep_onset_stream`**. The batch `sleep_onset` task scales
and clamps each recording, so a checkpoint trained there would see differently
scaled input on Codabench.

## Glossary

- **N1/N2:** light sleep stages from sleep scoring. N2 is marked by sleep
  spindles and K-complexes; the target is the *earliest epoch labelled N2*, a
  scoring convention rather than a single physical event.
- **Seen / unseen sleeper:** in the sealed phase, a participant represented / not
  represented in public training data.
- **Sealed phase:** final private evaluation; determines ranking.
- **Warm-up:** public Muse test recordings; indicative only. Because test data
  and labels are public, leakage and overfitting to it are possible.
