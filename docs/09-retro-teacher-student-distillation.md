# 09 — Retro: the teacher-student distillation test (SO-011)

Written 2026-10-30 after the SO-011 full run. Purpose: record what went wrong in the
*setup* of the test, so the next distillation attempt starts from a better design. The
approach itself is not ruled out (see "What is still open").

## What we did

SO-008's EEG model (`base`) is worse than a constant in the last 90 s before N2 onset. We
trained a **teacher** with the same boosting settings on the causal features plus
*non-causal* ones (forward-in-time exponential averages of the band-power features), used
its **out-of-fold** predictions as extra training targets, and trained a **causal student**
on `(1 − λ) · y_true + λ · y_teacher` with λ ∈ {0.5, 1.0}. A gate required the teacher to
beat `base` by at least 5 s in grouped CV, otherwise nothing could be distilled. The rule,
gate and λ values were written before the run ([SO-011](../experiments/configs/SO-011.md)).

## What happened

| | W-bMAE (grouped CV) | Change vs `base` |
|---|---:|---:|
| `base` | 50.43 | |
| teacher (non-causal) | 43.64 | +6.79 [+5.76, +7.84] |
| `student_l050` | 51.43 | −1.00 [−1.39, −0.60] |
| `student_l100` | 52.87 | −2.44 [−3.10, −1.77] |

The gate passed, the teacher is genuinely better, and both students are significantly
*worse* than `base`. The loss grows with λ.

## What went wrong in the setup

1. **The gate measured the size of the teacher's advantage, not where it comes from.**
   Distillation transfers an advantage that comes from capacity, training time or
   ensembling, because the student sees the same inputs. It cannot transfer an advantage
   that comes from extra *information* (here the future). The teacher passed the gate for
   exactly the reason it could not be distilled. A gate that only asks "is the teacher
   better?" is passed by any teacher with more information.
2. **The targets were less learnable than the labels.** For a student to gain, the
   teacher's outputs must be *easier* to predict from the student's inputs than the raw
   labels, or carry less noise the student can exploit. A teacher that reads the future
   produces targets that depend on information the student does not have. Training on
   them adds unlearnable variation. The students' monotone loss with λ is that effect.
3. **I did not test learnability before running the experiment.** A cheap pre-check would
   have been: fit the causal model to the teacher's out-of-fold predictions and compare
   how well it predicts them with how well it predicts `y_true` (for example R² of the
   student on each target, on held-out recordings). If the teacher's targets are not
   more predictable than the labels, distillation cannot help, and that costs one
   fit instead of the whole run.
4. **Privileged information is close to the label in this task.** Windows stop at N2
   onset, so the end of the recording is the label. I raised that as a leakage worry
   ("the teacher may be near-oracle") and wrote it into the record. The test showed the
   opposite: the teacher was *not* near-oracle (its 0–40 s error, 22.7 s, was only a little
   better than `base`'s 25.8 s). The right concern was not a trivial leak but
   non-transferability. I raised a speculative worry and did not ask the question that
   mattered.
5. **The `--test` preview flipped the gate.** At tiny settings (30 trees, every 4th
   window) the teacher gain was +2.53 s (gate failed); the full run gave +6.79 s (gate
   passed). Previews check that code runs; they are not evidence about a gate or an
   effect size.
6. **The direction was chosen on a general argument.** "Privileged-information
   distillation fits training-offline, deployment-causal" is true as a statement, but SO-010
   had just shown the limit sits in the features. A method that adds no information at the
   student's inputs could not reasonably be expected to fix an information limit. I
   recommended it without first asking what, concretely, the student would learn that it
   cannot learn from the labels.

## What worked

- **Out-of-fold teacher labels** (inner subject-grouped CV inside each outer training
  fold, with its own random stream): no leakage, and the outer folds stayed identical to
  SO-008, so the parity check (50.4278) passed.
- **Writing the rule, gate and variants before the run:** the result is a clean rejection,
  not a story built afterwards.
- **Reusing the SO-008 weights, features and folds**, which made the comparison a single
  change.

## A checklist for the next distillation attempt

Write each answer into the record's hypothesis *before* any script:

1. **Why can the student learn something it cannot learn from the labels?** Name the
   mechanism: a larger model (capacity), an ensemble (variance), a longer horizon, denoised
   labels, or a different modality. "More information at the teacher" is not a mechanism
   unless the student can recover that information from its own inputs.
2. **Where does the teacher's advantage come from?** If it comes from inputs the student
   will not have, expect nothing; if from capacity or ensembling, proceed.
3. **Learnability pre-check (one fit):** is the teacher's output more predictable from the
   student's inputs than the raw label, on held-out recordings? If not, stop.
4. **A gate that isolates distillable gain:** a teacher with the *same inputs* as the
   student but more capacity or an ensemble, rather than a teacher with more information.
5. **Out-of-fold teacher labels, with the outer folds unchanged**, and a parity check of
   the control.
6. **Dose-response:** report several mixing weights λ and look at the trend, not one point.
7. **Do not read a `--test` preview as evidence.**
8. **Judge on the sealed-style macro-average** ([SO-012](../experiments/configs/SO-012.md)),
   not the unseen half alone.

## What is still open

The result rejects *this* teacher, not distillation in general. Variants that satisfy the
checklist (to be discussed after SO-013):

- **Same-input teacher:** a larger or ensembled boosting model (or a neural model) on the
  same causal features as the student. The advantage is capacity or variance, which is
  distillable. The gain, if any, is likely small, since SO-010 found that more capacity does
  not help the boosting model directly.
- **Distilling a heavy model into a deployable one:** for example a causal sequence model
  or a REVE-based model into trees, when the heavy model is too slow or awkward to ship.
  That uses distillation for *deployment*, which is the original, well-supported use.
- **Denoised or smoothed labels that remain causal-predictable:** for example the
  teacher's prediction smoothed with *past* information only. This keeps the targets
  inside what the student can see.

The first two depend on having a stronger causal model, which SO-013 and later work may
supply. Until then there is nothing stronger to distil.
