# 007 — SO-015 in plain language: what the ablation does, and what follows from it

A reading note written while SO-015 was running (2026-10-30). It explains the experiment
without code, what we hope to see, and the two main directions the result could point to:
**long memory** (a sequence model) and **one band or one sensor pair** (targeted features).
The numbers and the decision rule are in [`SO-015`](../../experiments/configs/SO-015.md);
the evaluation vocabulary (folds, protocols U and S, EMA, PCA) is in
[006](006-evaluation-protocols-and-glossary.md).

## What we are doing

Our model looks at 105 numbers computed from the EEG: brain-wave strength in five frequency
bands, from four sensors, at several time scales (now, the last 30 s, the last 2 min, versus
the first minute). We do not know which of them do the work.

SO-015 is an **ablation**: take things away one group at a time, retrain, and see how much
worse (or better) the score gets. The 14 groups are:

- **By time scale:** instantaneous, 30 s average, 2 min average, "versus the first minute",
  and trend.
- **By sensor:** the temporal pair (TP9, TP10), the frontal pair (AF7, AF8), and the
  cross-sensor summaries.
- **By frequency band:** delta, theta, alpha, sigma, beta, and the ratios.

Two stripped-down models are added as well: instantaneous columns only, and instantaneous plus
the 30 s average. Nothing here is a candidate model. It is a diagnostic. It takes about 3 hours
because each variant means retraining the model about 30 times (3 repeats of 5-fold CV, in two
protocols), which keeps the comparison fair and the error bars honest.

## What we hope to observe

A clear ranking of which groups matter:

- **Essential:** removing it makes the score clearly worse.
- **Harmful:** removing it makes the score better, a free win.
- **No clear effect:** redundant with other columns, or too small to see.

The verdict uses stricter error bars than usual (Bonferroni, 14 comparisons), because some
groups would look "significant" by chance otherwise. Expect many groups to land in "no clear
effect". That is a normal outcome: redundant columns cover for each other, so dropping one at a
time hides their value. "No clear effect" does not mean useless.

First check when the run starts: the four parity lines must say OK. They confirm the control
reproduces our earlier 48.916 macro W-bMAE exactly. If they do not, the run is invalid.

## Options right after

Which one we pick depends on the result:

1. **Long memory is essential** (the 2 min average, baseline or trend): temporal context is
   the signal, so the next step is a causal sequence model.
2. **One band or sensor pair is essential** (say sigma, or the frontal pair): build more
   features around it, as SO-016 did for the broad set.
3. **Some groups are harmful:** drop them together in one follow-up with its own control and a
   fresh seed. We cannot claim the gain from this run, because choosing what to drop after
   seeing the results is optimistic.
4. **Nothing clear either way:** the inputs are redundant and the 105 columns are a plateau.
   Put the effort elsewhere: package SO-016 `eeg_time_extra` (+0.98 s, streaming cost still to
   measure), or attack the near-onset bins, where we still lose to a constant.

## Long memory

**What it is now.** The trees do not see the past directly. For each band and sensor they get
a few summaries of it:

- the value in the current 5 s window,
- a 30 s running average (`ema30`),
- a 2 min running average (`ema120`),
- the current value minus the first minute's baseline (`rel_base`),
- the trend, which is the 30 s average minus the 2 min average.

So the model has some memory, but a fixed, hand-picked, blurred one.

**What would make it matter.** Falling asleep is a slow slide: alpha fades and slow waves creep
in. One 5 s window is noisy and says little, but the shape of the last few minutes may say a
lot. It may also matter how the person looks relative to their own start-of-night baseline,
because everyone's EEG has a different scale. If dropping `ema120`, `rel_base` and `trend`
hurts clearly, the information is in the history and not in the present moment.

**What we would do about it.** Build a **causal sequence model**: a small recurrent or
convolutional network that reads the last several minutes of per-window features and learns its
own summary of the trend. "Causal" means it only looks backwards, which the streaming rules
require. It can carry its state from one 5 s window to the next, so inference stays cheap.

**Caveats.**

- It is a bigger build, and sequence models overfit easily on this little data. Most of our
  evidence (SO-010, SO-011, SO-013) says that extra capacity has not helped. A sequence model
  is a bet that the information is there, not a bet on capacity.
- Even if the long-memory columns are essential, the fixed averages may already capture most of
  it. SO-015 says memory matters. It does not say a learned memory beats our hand-picked one.
- It does not obviously fix the [0,40) and [40,90) bins, the last minute and a half before
  onset. Slow averages may be exactly the wrong tool there.

## One band or one sensor pair

**What it is.** The per-window features split by frequency band (delta, theta, alpha, sigma for
spindles, beta) and by where the sensor sits (temporal behind the ears, frontal on the
forehead).

**What would make it matter.** Different groups carry different physical signals:

- **Sigma** (about 12-15 Hz) is the spindle band. Spindles are a marker of N2 itself, and the
  target is the time to the first N2. If sigma is essential, the model is mainly waiting for
  spindle-like activity to appear.
- **Alpha** is the relaxed, eyes-closed rhythm and fades as you drift off. If alpha is the
  essential band, the model mostly reads "how drowsy is the person".
- **Frontal vs temporal.** The forehead sensors pick up eye movements and muscle activity; the
  behind-the-ear ones are cleaner for brain rhythms. If the frontal pair is essential, part of
  the signal could be artifacts such as slow rolling eye movements, which really do happen at
  sleep onset. That is still a legitimate signal, but a different kind of one.

**What we would do about it.** Build more features around whatever matters. This is the work
SO-016 did, but aimed. For sigma, that might be a burst count, burst duration or a spindle
detector. For frontal artifacts, an eye-movement feature. SO-016's block results hint at the
value: spectral shape was the best single block (+0.60 s), and the symmetry (hemi) block hurt.

**Caveats.**

- Redundancy can hide an essential band. If alpha and theta both carry "drowsiness", dropping
  either costs little even though together they matter.
- The groups are physical guesses, not clean experimental factors. Band power also depends on
  the sensor, and removing "sigma" removes it from all sensors at once.

## How to read the result

- **A clear winner in the time-scale view:** go to the sequence model.
- **A clear winner in the band or sensor view:** go to targeted features. It is cheaper, and
  SO-016 shows it can work.
- **Both, or neither:** targeted features first. They are cheaper to try, and a sequence model
  is only worth building once we know which kind of history it should learn.

Whatever the outcome, the SO-015 record is filled in from `experiments/results/SO-015/report.txt`
and nothing is committed without approval. SO-016's hemi block also hurt in its own run;
SO-015 may show whether the same kind of columns hurt in the old set too.
