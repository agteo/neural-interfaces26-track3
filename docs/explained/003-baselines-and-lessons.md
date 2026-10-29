# 003 — The baselines and what they taught us (SO-000 to SO-007)

Each experiment answered a question; the order matters because each result
changed what we did next. Numbers are W-bMAE in seconds on the public test set
unless stated. Full records are in `experiments/configs/`.

## 1. Does the pipeline work? (SO-000, debug run)

A 2-epoch, 10-subject debug run finished in seconds and produced a checkpoint and
metrics, so the machinery works. Its score (62.08) is not a result: the model saw
about 80 windows. But its other numbers (correlation −0.20, R² −2.5, plain MAE
139 s) already showed a near-uninformative network can score about 60 on the
headline metric. That was the first hint that the headline hides a lot.

## 2. The organizers' linear model (SO-003): 155.8

Their `Torch-Linear` solver (mean of each channel → one linear layer) trained in
about 32 minutes and scored **155.8**, far worse than a constant. Likely reasons
(not tested): raw microvolt inputs dominated by offset and drift, plain MSE
against a metric that weights near-onset errors 10×, and almost no capacity. It
is a contract example, not a real baseline, but it proved the Benchopt packaging
route on Windows.

## 3. The organizers' EEGNet (SO-001): 60.20

Our full run reproduced their reference (about 60.6): 17 minutes, 13 epochs,
best epoch 5 (early stopping). But its other measures were poor: correlation with
the truth 0.14, R² −2.5, plain MAE 330 s. Reproduction succeeded; the model did
not learn much.

## 4. Packaging works (SO-004): 60.13

The checkpoint, wrapped with the organizers' EEGNet template, scored 60.13 in a
local Benchopt replay on the real data, within 0.1 s of the training-time score.
So the NeuralBench → Codabench route is verified end to end before spending an
upload.

## 5. Looking at the data instead of training (SO-005)

We rebuilt the windows and targets from the dataset's metadata alone (no EEG)
and reproduced the published constant score (60.74 vs 60.7), which validated
our understanding of the task. Findings:

- The best constant is **35 s**.
- EEGNet's score profile (W-bMAE 60.20, bMAE 167.9, MAE 330.4) is almost
  identical to a constant 35 s (60.74, 171.4, 339.4): **the reference network is
  effectively a constant** (inferred from the scores; we did not inspect its
  outputs).
- An oracle that picks each recording's own best constant scores the same as one
  global constant (61.96 vs 62.02). Since the target counts down inside a
  recording, **no constant can do well; only a prediction that falls over time
  can**.

## 6. The honest floor (SO-006): 60.74, and a correction

I had expected the organizers' `median_baseline.py` to score about 60.7. It does
not: Codabench never trains it, so it returns its default of **0.0 s** (about
77.6). The real floor is a constant 35 s, whose Benchopt replay gives exactly
60.74 / 171.38 / 339.37, identical to our independent calculation. Lesson: check
what a "baseline" does *as shipped* before predicting its score.

## 7. Is elapsed time alone useful? (SO-005 and SO-007)

A lookup of predicted latency by elapsed time since the stream began (no EEG)
beat the constant by about **4.5 s** across all 540 recordings (95% interval
about +2.3 to +6.5, positive in all 5,000 resamples, independent of the bucket
width). But it showed no gain on the 40 test recordings. The reason: one test
recording reaches N2 at 60 s, where the lookup (which guesses about 325 s at the
start) loses roughly 277 s, enough to cancel the typical gain. On the 6
early-onset recordings the lookup loses about 163 s each; it breaks even if they
reach about 3.7% of the cohort (we see 1.1%; the sealed rate is unknown).
Elapsed time is therefore useful but fragile as the *only* input.

## The lessons so far

1. A headline of 60 means almost nothing learned. Judge models by correlation,
   by per-bin error, and by grouped cross-validation, not by one number.
2. The metric is decided in the last 40–90 seconds before N2.
3. The model must produce a countdown, not a constant.
4. Public-test differences of a few seconds are noise (standard error ≈ 7 s on a
   difference); use subject-grouped CV with a subject-level bootstrap.
5. Verify what shipped baselines actually do, and verify your own scoring against
   the organizers' code (done in SO-005 and SO-006).
