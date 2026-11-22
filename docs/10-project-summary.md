# 10 — Project summary (Track 3, sleep-onset countdown)

Final write-up of the work, written 2026-11-22 after the last sealed uploads. The experiment-by-experiment detail is in
[00 Progress and index](00-progress-and-index.md) (table and dated log) and in `experiments/configs/SO-NNN.md` (one record per experiment, with the decision rule written before each run).

## 1. Task and result

Predict, from a stream of five-second, four-channel Muse EEG windows (one window at a time, state cleared with `reset_state()`), how many seconds remain until the first N2 epoch, capped at 600 s.
Metric: W-bMAE, the mean absolute error weighted by the bins [0,40), [40,90), [90,300), [300,600] with weights 10 / 5 / 3 / 1, macro-averaged over seen and unseen sleepers (lower is better).

| | W-bMAE macro (s) |
|---|---:|
| Constant 35 s (the floor, published 60.7) | ≈ 60.7 |
| Organizer baselines (sealed) | EEGNet 54.40, Chambon 50.98 |
| **Our best sealed: SO-046** | **38.00** |
| SO-045 (6 GRUs instead of 12) | 38.01 |
| Top of the leaderboard (as seen by the user) | about 32–33 |

We finished outside the top 100 but under 40. The gap to the leaders is roughly 5 s.

## 2. The final model (SO-046, `submissions\SO-046-stack12-all.zip`)

A 50/50 blend, clipped to [0, 600] s:

- **Trees.** A 3-seed bag of boosted-tree regressors (weighted L1, training weights equal to the metric's bin weights) on 237 causal columns: 225 columns of band-power and richer per-window features with running context (EMAs, changes, variability, channel and band families),
  six columns from an "N2-likeness" score (the logit of a classifier trained on pre- and post-onset windows, with running context) and six from a "near/far" score (a classifier for windows within 90 s of onset against earlier ones). Both scores are out-of-fold for the training rows. **No elapsed-time columns.**
- **GRUs.** Twelve causal GRU networks (128 units, 30 epochs) on the 53 instantaneous window features, two heads (countdown, N2), seeds 33 + 0, 1000, …, 11000.
- **Start-cut augmentation, for both.** Each training recording appears uncut plus two copies cut at a random time D (uniform 0–600 s in 5 s steps, only if D < onset − 10 s); the GRUs get a random cut per recording and epoch (D = 0 with probability 1/3).
- **Packaging.** Self-contained `submission.py` (numpy trees exported from scikit-learn, GRU step in float32 torch CPU), `trees.npz`, `gru.pt`, `scaler.npz`, `config.json`. 8.63 ms per window against the 10 ms rule (SO-045: 6.3 ms); a Benchopt replay equals the offline value to 3e-4 s; no look-ahead; `deepcopy` + `reset_state` clean.

It uses no 30 s phase table and no time-from-start column (see section 4 on the audit risk).

## 3. How the score came down (sealed scores)

| Step | Experiments | Sealed macro (s) | What changed |
|---|---|---:|---|
| EEG band-power boosting (+ time) | SO-008 → SO-018 | 46.32 (Nov 10); **58.30 after the Nov 13 rerun** | causal features, bin-weighted boosting, streaming numpy trees |
| N2-likeness score as an input | SO-021 → SO-024 | 43.38 → **45.69** after the rerun | post-onset EEG used as extra training signal (CV +3.5 s) |
| GRU + phase table | SO-029 → SO-032 | **72.16** | worst result; the recurrent state broke when the opening minutes were removed (Nov 16) |
| Near/far scorer + phase table | SO-025/26/28 → SO-033 | 44.64 | boosted fallback |
| **Start-cut augmentation (no time columns)** | SO-034 → SO-035 | **40.48** | trains for the real stream, which starts partway into the recording |
| **Cut-trained GRU blended 50/50** | SO-037 → SO-038 | **38.77** | −1.71 s; CV had predicted about 2.2 s |
| **Near/far-scored trees + 6 GRUs** | SO-044 → SO-045 | **38.01** | −0.76 s; CV had predicted +0.2 to +0.4 s |
| 12 GRUs | SO-046 | **38.00** | +0.01 s over six: diminishing returns |

The two largest steps were not model ideas but **matching training to the evaluation stream**. Early CV gains (SO-016, SO-021, SO-023) were real but small against what the sealed regime change cost or gave back.

## 4. What we learned

1. **The metric rewards low predictions and the near-onset bins.** A constant of 35 s is a hard floor to beat (60.7); EEGNet, CTNet and fine-tuned REVE sit at 60 or worse. The real work is the last 90 s, with weight 10 and 5.
2. **The validation protocol decides the winner.** Our CV streamed from the true recording start. On Nov 16 the organizers stopped delivering the opening minutes of each sealed recording, and elapsed time started from the first delivered window.
   Anything that used elapsed time, first-minute baselines or a long recurrent state degraded (the SO-032 GRU: 72.16; the uncut-trained GRU under a cut: 73.26 at D = 180). We rebuilt validation as **start-cut CV** (held-out streams cut by D in {0, 180, 360} s, features and score state recomputed) and it predicted the sealed ordering and, roughly, the size of the gains.
3. **Sealed scores move for reasons we cannot see.** SO-018 went from 46.32 to 58.30 and SO-024 from 43.38 to 45.69 on the Nov 13 rerun. Treat any sealed number as tied to the regime it was scored under.
4. **Post-onset EEG is useful training signal.** The N2-likeness score (SO-021/SO-023: +3.5 s) is the largest single modelling gain, and its near/far sibling added a smaller one.
5. **Things that did not help** (each with a pre-registered rule, so these are real negatives): capacity or regularisation of the boosting model (SO-010); privileged-information teacher–student distillation (SO-011, see [09](09-retro-teacher-student-distillation.md));
   frozen REVE embeddings (SO-013); a Bayesian latent-onset filter (SO-020); waking-sign columns (SO-022); a lattice (onset-epoch) classifier (SO-028); a GRU blend-weight sweep (SO-039); 256 units or 50 epochs (SO-041);
   more cut copies or a wider cut range (SO-042); score inputs to the GRU (SO-043).
6. **Local optimum.** After SO-038 every tuning idea failed its rule. The stack (SO-044) worked only because it combined two sub-threshold gains; the sealed result was about twice the CV estimate, but the CV rule had marginally failed at D = 360. The CV is conservative for this regime, not a precise forecast.
7. **Packaging discipline paid off.** Every package was checked: numpy trees equal scikit-learn exactly, streamed rows equal batch features, deepcopy and `reset_state` produce identical runs, windows replaced by noise leave earlier predictions unchanged, speed within 10 ms, Benchopt replay equal to offline. No sealed upload failed for a packaging reason.

## 5. Open risks and unproven points

- **Audit risk of the 30 s phase table.** The organizers' FAQ says exploiting annotation or packaging regularities is checked at audit. 86% of onsets sit on the 30 s scoring grid and SO-027 used `(-t) mod 30` with a recalibration table (CV +1.66 s). The final packages (SO-035, SO-038, SO-045, SO-046) contain **no table and no phase column**; SO-032 and SO-033 did, and were uploaded before the rule was read.
- **Real cut D is unknown.** Our CV used D in {0, 180, 360}. The sealed gains (SO-038, SO-045) were at or above the CV's, but that does not identify D, and we did not measure it.
- **One CV repeat** was used for SO-034 onwards (repeat-1 screens, seed 33); sealed results were the confirmation.
- **Speed margin of SO-046** is 14% on this machine; SO-045 is the safer upload. The sealed duration (418 s) was within the budget.
- **Detailed SO-045 breakdown** (bMAE, MAE) was not recorded; only its macro 38.01.

## 6. Ideas not pursued

- Matching the cut range to the real D by learning it from sealed-vs-CV gaps (needs more uploads and risks overfitting to the sealed set).
- A larger or wider-context model trained on the full set with pseudo-onset labels (SO-011's setup failed; see the retro).
- Seed-bagging the tree classifiers (the N2 and near/far scorers) as well as the regressors.
- A proper ablation of the near/far scorer inside the GRU's training (SO-043 only tested score inputs).

## 7. Reproducing the final package

From `2026-competition` with the project venv, `BENCHOPT_DATA_HOME=C:\bch`, features and post-onset caches built by `so016_extract_features.py` and `so021_extract_postonset.py`:

```
.venv\Scripts\python.exe scripts\run.py 46        # builds submissions\SO-046-stack12-all.zip (about 20 min on the RTX 4060 Ti)
. .\scripts\env.ps1
$env:COMPET_SUBMISSION_DIR = "<repo>\submissions\SO-046-stack12-all"
benchopt run tracks\sleep_onset -d Interaxon2026Muse -s "<repo>\submissions\SO-046-stack12-all\submission.py" --no-plot
```

Scripts are numbered `soNNN_*.py`, mirrored into `code/scripts` by `sync-code.ps1`; each result folder in `experiments/results/SO-NNN` carries `provenance.json` with the workspace commit (builds require committed scripts).
SO-046 was built at commit 11ac9f5; SO-045 at 1fcfe67. Expected replay of `all`: 31.017449 (SO-046), 31.062114 (SO-045).

## 8. Process notes

- One experiment at a time, with a pre-registered decision rule in each record, and approval before each commit and push. The rules were reported against honestly, including the narrow miss at SO-044, where building the package was a stated judgement call because uploads were plentiful.
- The machine was shared with other tracks: runs were gated on CPU, memory and GPU load and held back while other tracks' jobs ran. A laptop freeze mid-experiment (SO-040/041) was recovered from per-fold resume caches without rerunning.
- Time was tracked on the machine's clock (UTC+8) against a CET deadline; the user verified the real time left before each upload.
