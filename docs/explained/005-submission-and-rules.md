# 005 — Submissions and the rules

What goes into a submission, what the rules allow, and what we have prepared.

## What a submission is

A ZIP with files **at its root** (no extra folder):

```
my_submission.zip
├── submission.py   # class Solver(CompetSolver), the model, all inference code
└── weights.pt      # trained parameters (any name; optional)
```

`Solver.load_model(meta)` builds the model, loads weights from
`meta["submission_dir"]`, and returns an object with `predict(X)`. For this
track `X` is `(1, 4, 640)` (one window at a time, in order) and `predict` returns
the predicted seconds to first N2, shape `(1,)`. The model may keep state inside a
recording (it must be deep-copyable, and may define `reset_state()`); nothing
carries to the next recording. Codabench never trains your model. Nothing is
installed there, so `submission.py` may import only what the worker image has,
and evaluation must finish within 60 minutes on one A100.

## The rules that shape our decisions

| Rule | Detail |
|---|---|
| Warm-up quota | 5 submissions/day and **100 total** per track; **closes Sunday Nov 1, 23:59 CET** |
| Sealed quota | **1/day and 5 total**; runs Nov 5 – Nov 21 |
| Failed uploads | do not count against the quota |
| What ranks | only the best eligible *sealed* score; warm-up never counts |
| Audit | after Nov 21 the top three teams' training pipelines are re-run from the committed configuration and rescored; results must fall within ±2σ |
| Disclosure | declare every external dataset and a compute estimate in the method description |
| Data (Rule 4) | public datasets (NSRR under an active licence, other public sleep data) are allowed if their original terms permit competition use; the sealed test split and non-permitted closed clinical data are not. Training data is "suggested to stay within the track" |
| Compute (Rule 5) | training compute uncapped; the evaluation pass must finish within **60 minutes on one A100**; 15 GB of submission storage per profile |
| Cheating (Rule 6) | using non-permitted clinical data, accessing the sealed split, or modifying the scoring harness: immediate disqualification. Memorising public labels is not named |
| After the audit (Rule 8) | winners that pass the audit also need a method description, training and inference code, and pre-training disclosures (announced at the NeurIPS workshop, Dec 11–12) |

Source: the Codabench pages in the organizer repo (`codabench/pages/terms.md`,
`scientific_faq_sleep.md`, `competition_sleep.md`), read 2026-10-30. The Codabench site
itself could not be fetched (JavaScript page).

## What the sealed score is (and why the warm-up leaderboard does not predict it)

- Sealed W-bMAE is computed **separately for seen sleepers** (new recordings from people
  present in the public training data) **and unseen sleepers**, then **macro-averaged**:
  each group counts equally.
- The warm-up test is **seen only**: every one of its 40 participants is in the 500
  training recordings. The organizers warn that "training overlap, overfitting, or leakage
  is possible" and that "warm-up scores are indicative only". Near-zero warm-up leaderboard
  scores (seen 2026-10-30) are consistent with overfitting the public data; we cannot see
  how they were obtained and do not rely on that.
- Our grouped cross-validation holds out whole *subjects*, so it measures only the unseen
  half. SO-012 adds the seen half.
- The model receives only the EEG tensor: no subject or recording identifiers, no recording
  length. The number of windows received so far (elapsed time) is explicitly valid causal
  context; our time features use only that.
- Sealed logs and prediction files are hidden, so validate packaging locally and in warm-up.

Two consequences: the 100 warm-up uploads are cheap, so use them to debug
packaging; the 5 sealed uploads are scarce, so only use them on models validated
locally. And the training code must be committed and runnable: keep this
repository in a state that could be re-run.

## What we have built and what each would score (local replay on the 40 test recordings)

| ZIP | What it is | Local replay | Upload? |
|---|---|---:|---|
| `SO-006-constant35.zip` | always predict 35 s | **60.74** | **yes (first)**: checks ingestion and that Codabench's score equals ours |
| `SO-004-eegnet.zip` | organizers' EEGNet with our trained checkpoint | **60.13** | **yes (second)**: checks the NeuralBench route and the worker's packages |
| `SO-009-eeg-train.zip` | our EEG model (SO-008), streaming features, trees as numpy arrays | **57.40** (same as offline) | **yes, after the two above**: the first submission that is better than a constant; also checks the worker reproduces our score |
| `SO-002-median.zip` | organizers' `median_baseline.py` | expected ≈ 77.6 (returns 0.0 s as shipped) | no |
| `SO-003-torch-linear.zip` | organizers' linear model | 155.8 | no |

Select **"Warm-up Phase (update 1)"** for new submissions. After uploading, wait
for status **Finished** (the queue is shared across tracks); on an error, read the
**first** error line in the log (later ones, such as a missing `results.parquet`,
are consequences).

## How to package and check a submission on Windows

```powershell
cd path\to\my_submission                       # folder containing submission.py (+ weights)
python -m zipfile -c ..\my_submission.zip submission.py weights.pt
python -m zipfile -l ..\my_submission.zip      # both files must appear at the root
```

Local replay (the competition's own evaluator) from `2026-competition`:

```powershell
. .\scripts\env.ps1
$env:COMPET_SUBMISSION_DIR = "<path to folder with submission.py>"
benchopt run tracks\sleep_onset -d Interaxon2026Muse -s "<path>\submission.py" --no-plot
```

The result row (W-bMAE, bMAE, MAE) is written under `tracks\sleep_onset\outputs\`.

## A checklist before any upload

- ZIP has `submission.py` (and weights) at the root.
- A local replay on the real data gives the score you expect.
- `predict` returns finite floats in seconds, shape `(1,)`.
- Only worker-image packages are imported (the model code may not import anything
  else).
- The experiment record (`experiments/configs/`) states exactly which files and
  checkpoint were packaged.
- For a sealed upload: the model beat the constant under grouped cross-validation
  with a bootstrap interval that excludes zero, not just on the public test. From SO-012
  on, the check is the seen/unseen macro-average, not only the subject-grouped score.
- Any external corpus or pretrained model used for training is declared (with a compute
  estimate) in the method description; keep a running list in the experiment records.
