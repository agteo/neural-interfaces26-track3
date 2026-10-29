# 03 — Research roadmap

Ideas ordered by cost and information value. Nothing below has been run yet:
treat every item as a hypothesis with a decision rule. Update each item's
status in [00](00-progress-and-index.md) as experiments complete.

## The central puzzle

Published NeuralBench numbers on the public Muse split: constant 60.7 s, EEGNet
60.6 s, CTNet 60.1 s. A trained network is statistically indistinguishable from
a constant, and a W-bMAE-aware L1 + sampling experiment reportedly reaches
≈ 56–57. So the signal is hard, **and** the training recipe matters more than
the architecture. The most valuable early work is understanding *why*, not
trying bigger models.

## What SO-005 changed (2026-10-29)

Measured on the public data ([SO-005](../experiments/configs/SO-005.md)):

- The last 40 s before N2 carry 53% of the score (79% for the last 90 s); the
  first five minutes carry about 5%. Learning has to mean **recognising the
  final minute or two**.
- The best constant is 35 s (60.74, matching the published 60.7), and SO-001's
  EEGNet has the same score profile: the reference models are effectively
  constants.
- A per-recording oracle *constant* is no better than one global constant
  (61.96 vs 62.02), so only predictors that **count down** over the stream can
  beat ≈ 60. This promotes the structured-output idea (step 8 below) from
  "optional" to the main line.
- A time-only lookup gives ≈ 4.5 s in subject-grouped CV (57.6 vs 62.0) but
  nothing on the 40-recording test set. The paired bootstrap
  ([SO-007](../experiments/configs/SO-007.md)) shows the gain is real on average
  (95% CI ≈ [+2.3, +6.5], every resample positive, bucket-width independent) but
  fragile: +6.3 s on typical recordings, −163 s on the ~1% whose N2 comes within
  3 minutes (one of them is in the test set and explains the gap). Elapsed time
  is therefore one input to use, not the whole model; the early-onset case needs
  EEG evidence or a more conservative prior. Phase C steps 7–8 are next.

## What the sealed phase rewards

- New nights of seen sleepers **and** unseen sleepers, equally weighted →
  validate on subject-held-out data, never random windows.
- Accuracy near onset (weights 10/5/3/1).
- Strictly causal, one window at a time, state reset per recording.
- Robustness to Muse hardware variation and poor contact (signal-quality flags
  exist in the data).

## Experiment order

### Phase A — calibrate (cheap, mandatory)

1. **SO-000** debug smoke run, **SO-001** full EEGNet seed 33. Goal: reproduce
   ≈ 60.6 and learn the run time, memory, and where results/checkpoints land.
2. **Floor reproduction:** median/constant solver through Benchopt; confirm the
   packaging + upload path with it (SO-002).
3. **Data exploration notebook/script** (no model): distribution of `n2_onset`
   across recordings, stream lengths, fraction of windows per bin, per-subject
   counts, share of recordings flagged poor-quality, channel amplitude ranges.
   Decision rule: if the onset-time distribution is narrow, a time-only prior is
   a serious baseline.

### Phase B — evaluation you can trust

4. **Subject-grouped validation proxy.** The public test has no unseen
   sleepers. Build K-fold splits grouped by participant and report seen and
   unseen scores separately (mirror the sealed macro-average). Fix these splits
   for every later comparison. Run seeds 33/34/35 before believing a difference.
5. **Record per-recording scores**, not just the mean: W-bMAE is a mean over
   recordings, so a few terrible recordings can dominate.

### Phase C — cheap structure before big models

6. **Time-only baseline:** predict from the window index (elapsed time) alone,
   fitted to minimise W-bMAE. This is the floor any EEG model must beat.
7. **Hand-crafted physiology features**, streamed with an exponential moving
   average: band powers (delta, theta, alpha, sigma/spindle band), alpha/theta
   ratio, a spindle-band burst indicator, simple artifact flags, plus the
   elapsed-time feature. Fit ridge / gradient boosting with a W-bMAE-aware loss.
   Hypothesis: alpha attenuation and theta rise precede N2; if features carry no
   signal here, a deeper net is unlikely to find it from 5 s windows alone.
8. **Structured output:** predict an onset time `τ̂` per recording and output
   `max(τ̂ − t, 0)` capped at 600, updating `τ̂` as evidence accumulates. This
   enforces that predictions count down by 5 s per window. The NeuralBench guide
   itself allows a direct-onset or per-window sleep-probability formulation.

### Phase D — learned models

9. **Loss and sampling alignment:** W-bMAE-aware L1, bin-balanced sampling,
   target transformations (e.g. log-time). The organizers' own numbers suggest
   this is where the gain comes from.
10. **Stateful model:** small GRU / causal TCN over per-window embeddings,
    implementing `reset_state()`. Hypothesis: integrating evidence across many
    windows beats single-window regression because onset is a slow process.
11. **Pretrained encoders:** frozen REVE with a fitted head is the organizers'
    own probe; fine-tuned REVE scored worse (72.9) and its per-recording scaler
    makes its streamed test score optimistic. Treat with caution.
12. **Augmentation for robustness:** channel dropout / masking, amplitude
    scaling, additive noise. Targets the unseen-sleeper and hardware shift.
13. **External data (declared!):** NSRR or Sleep-EDF-style corpora may be used
    when their licences permit, but must be declared in the final method
    description. Channel set and sampling rate differ from Muse (four frontal /
    temporal channels at 128 Hz), so it needs a careful adapter; try only after
    Phases A–C show where the signal is.

## Decision rules

- Promote a change only if it beats its control on the subject-grouped proxy
  across ≥ 3 seeds, with per-recording scores not driven by a few outliers.
- Never choose models by repeatedly checking the public warm-up test score:
  the labels are public, so that overfits.
- One change per experiment, except pre-planned paired comparisons.
- Record every run, including rejected ones, in `experiments/configs/`.

## Pitfalls to avoid

- Using total recording length or anything computed from the future.
- Normalising a recording with statistics that need the whole recording
  (causal running statistics only).
- Training on the batch `sleep_onset` task instead of `_sleep_onset_stream`.
- Forgetting `reset_state()` or breaking `copy.deepcopy`.
- Importing a package the worker image does not carry (`submission.py` may only
  use what is in the competition `requirements.txt`).

## Reading list (start here)

- Track 3 guide: facebookresearch.github.io/neuroai → NeuralBench → biosignal
  challenge → Track 3 (sleep onset).
- `2026-competition/tracks/sleep_onset/README.md` and `objective.py` (the
  executable metric) and `benchmark_utils/streaming.py` (the evaluator).
- Muse dataset page: NEMAR `nm000287`.
- The AASM scoring manual for the definitions of N1 and N2.
- EEGNet (Lawhern et al., 2018) for the baseline architecture.
