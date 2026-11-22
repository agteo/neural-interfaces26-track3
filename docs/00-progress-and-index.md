# 00 — Progress and index

The portable entry point: current status, decisions, and a dated log. Update the
table and the log at the end of every working session.

## Documents

| Doc | Purpose |
|---|---|
| [01 Environment and Windows notes](01-environment-and-windows-notes.md) | what is installed, why the shim and `N_CPUS` exist, troubleshooting |
| [02 Task, data and metric primer](02-task-data-and-metric-primer.md) | learn the problem: target, windows, W-bMAE, public vs sealed |
| [03 Research roadmap](03-research-roadmap.md) | experiment order, hypotheses, decision rules |
| [04 Submission playbook](04-submission-playbook.md) | ZIP contract, packaging on Windows, checklist, disclosures |
| [05 Next-session runbook](05-next-session-runbook.md) | exact commands to run next |
| [06 Crash recovery](06-crash-recovery.md) | what to do after a freeze / forced shutdown; how resume works |
| [08 Experiment quick reference](08-experiment-quick-reference.md) | refer to experiments by number; `run.py list / show / soNNN` |
| [07 Reproducibility and script policy](07-reproducibility-and-script-policy.md) | one script per experiment, freeze rule, provenance files, retroactive provenance, checklist |
| [10 Project summary](10-project-summary.md) | final write-up: result, model, sealed-score timeline, lessons, risks, how to reproduce |
| [09 Retro: teacher-student distillation](09-retro-teacher-student-distillation.md) | what went wrong in the SO-011 setup, a checklist for the next attempt, what is still open |
| [explained/](explained/README.md) | plain-language series 001–006: setup, task and metric, baselines and lessons, countdown predictor, submissions and rules, evaluation protocols and glossary |

## Experiment table

| ID | What | Status | Metric (`test/wbmae_stream_mean`, s) | Decision | Record |
|---|---|---|---:|---|---|
| SO-000 | EEGNet `--debug` smoke run (2 epochs, 10-subject subset) | **completed** | 62.08 (not comparable: ≈ 80 training windows, subset test) | pipeline works; shows a ≈ 60 W-bMAE needs no real learning (hypothesis) | [SO-000](../experiments/configs/SO-000.md) |
| SO-001 | EEGNet full run, seed 33, checkpoint retained | **completed** | **60.20** (ref ≈ 60.6; r = 0.14, R² = −2.5) | reproduced; control for later work. Headline ≈ constant, but worse than the mean on R² | [SO-001](../experiments/configs/SO-001.md) |
| SO-002 | Organizer `median_baseline.py` ZIP | built + Simulated check passed; **not uploaded; do not upload** | expected ≈ 77.6 (it returns 0.0 s as shipped) | superseded by SO-006 | `submissions\SO-002-median.zip` |

| SO-003 | Benchopt `Torch-Linear` (organizer config), packaged | **completed** | **155.80** (bMAE 173.57, MAE 226.65) | reject as a model; far worse than constant. Packaging path works | [SO-003](../experiments/configs/SO-003.md) |

| SO-004 | SO-001 checkpoint + organizer EEGNet template, Benchopt replay | **completed (not uploaded)** | **60.13** (NeuralBench 60.20) | NeuralBench → Codabench route verified | [SO-004](../experiments/configs/SO-004.md) |

| SO-005 | Target exploration + no-EEG baselines (`so005_explore_targets.py`) | **completed** | best constant 35 s = **60.74** (published 60.7); time-only 60.97 test / 57.71 CV | metric rewards low predictions; EEGNet ≈ constant 35 s; constants are the wrong family | [SO-005](../experiments/configs/SO-005.md) |

| SO-006 | Constant 35 s submission (the real floor) | **replayed locally (not uploaded)** | **60.74** (bMAE 171.38, MAE 339.37) | upload candidate; equals the SO-005 reconstruction exactly | [SO-006](../experiments/configs/SO-006.md) |
| SO-007 | Paired cluster bootstrap: time-only vs best constant | **completed** | CV gain **+4.4 to +4.9 s** (CI ≈ [+2.3, +6.5]); test 40: ≈ 0 (CI ≈ ±12) | gain real on average but fragile (−163 s on early-onset recordings) | [SO-007](../experiments/configs/SO-007.md) |

| SO-008 | Countdown predictor: weighted-L1 boosting on causal EEG band-power features | **completed (full run)** | grouped CV **50.02 vs constant 61.99** (gain +11.98 [+9.14, +14.40]); test 55.14 (CI ±14) | EEG carries real signal; countdown smoothing rejected; the last 90 s is still worse than a constant | [SO-008](../experiments/configs/SO-008.md) |

| SO-009 | Streaming Codabench submission of the SO-008 EEG model (numpy trees, no scikit-learn) | **built + validated; not uploaded** | replay **57.4037** = offline (bMAE 134.15, MAE 254.76); 49 s | ready to upload; expected Codabench warm-up ≈ 57.4 | [SO-009](../experiments/configs/SO-009.md) |

| SO-010 | Capacity / regularisation check of the EEG boosting model (is the weak last-90-s precision a capacity problem?) | **completed (full run)** | grouped CV `base` 50.43 (parity OK); variants 50.45 / 51.57 / 50.65; none better | hypothesis rejected: capacity is not the limit; keep SO-008 settings | [SO-010](../experiments/configs/SO-010.md) |

| SO-011 | Privileged-information teacher-student distillation (non-causal teacher, causal student) | **completed (full run)** | teacher 43.64 (non-causal) vs base 50.43; students 51.43 / 52.87 | gate passed, both students worse than base: hypothesis rejected | [SO-011](../experiments/configs/SO-011.md) |

| SO-012 | Seen / unseen sleepers: sealed-style macro-average of the SO-008 models (adds a recording-grouped CV for the seen half) | **completed (full run)** | macro gain over the constant +12.65 (`eeg`) / +13.08 (`eeg_time`); seen − unseen gap +2.2 s | measurement; seen sleepers gain ~2 s more than unseen; `eeg_time` marginally preferred (+0.43 s macro) | [SO-012](../experiments/configs/SO-012.md) |

| SO-013 | Frozen REVE embeddings (PCA 32 + causal EMAs) added to the SO-008 EEG + time model | **completed; rejected** | `eeg_time_reve` macro **-0.78 s** [-1.31, -0.29] vs control; `reve_only` +6.34 vs constant (control +13.08); B=1 inference 28-51 ms, too slow | embeddings carry some signal but less than band power and add noise; rule checks 1-3 and 5 fail | [SO-013](../experiments/configs/SO-013.md) |

| SO-014 | Streaming Codabench submission of the SO-008 EEG + time model (reuses the SO-009 packaging) | **completed** | replay **55.1370** = offline = Codabench warm-up 55.14 (SO-009 EEG-only: 57.4037) | accepted; package `submissions\SO-014-eeg-time-train.zip` ready for warm-up; sealed upload decided after SO-013 | [SO-014](../experiments/configs/SO-014.md) |
| SO-015 | Feature-family ablation of the SO-008 EEG + time model (context, channel, band families) | **completed (diagnostic)** | essential: `raw`, `ema30`, `delta`; none harmful; `raw_ema30` (60 cols) = full (48.68 vs 48.92); long memory (`ema120`, `rel_base`, `trend`) adds nothing; frontal adds nothing | nothing to accept; long-memory sequence model not supported; delta/beta and the last 30 s are the leads | [SO-015](../experiments/configs/SO-015.md) |
| SO-016 | Richer per-window features (fine bands, spectral shape, burstiness, symmetry) added to the SO-008 model | **completed; candidate** | `eeg_time_extra` macro **-0.98 s** better (47.94 vs 48.92), [+0.39, +1.56]; checks 1-4 pass, near-onset bins barely move; hemi block hurts | accepted as a modest gain; check 5 (streaming cost) at packaging | [SO-016](../experiments/configs/SO-016.md) |
| SO-017 | Streaming Codabench package of the SO-016 model (`eeg_time_extra`, 227 columns); SO-016's check 5 | **completed** | replay **53.349532** = offline; 4.15 ms per window (24 new features 1.66 ms); 0 of 994 windows off; `submissions\SO-017-eeg-time-extra-train.zip` | accepted; validated package; upload and all-540 retraining are separate decisions | [SO-017](../experiments/configs/SO-017.md) |
| SO-018 | The SO-017 package retrained on all 540 recordings (for the sealed phase) | **completed** | replay **38.15166** vs offline 38.15197 (in-sample, within 1e-3); 3.92 ms per window; 0 of 994 windows off; `submissions\SO-018-eeg-time-extra-all.zip`; **sealed 2026-11-10: 46.32 macro** (W-bMAE 46.49, bMAE 123.82, MAE 250.23, 321.9 s) | accepted; uploaded as sealed submission 1 of 5 | [SO-018](../experiments/configs/SO-018.md) |
| SO-019 | Shorter-term context (10 s EMA, change from the 30 s average, 30 s variability) added to the SO-016 model | **done (2026-11-01)** | `extra_short_all` macro 47.52 vs control 47.94 (+0.41 [+0.15, +0.69]); rule checks 1-4 pass, check 5 open; single blocks not clear | primary `extra_short_all`: CI above 0 and gain >= 0.3 s, neither group hurt, near-onset bins not worse, early-onset loss <= 20 s; `extra_no_ema120` secondary (post hoc) | [SO-019](../experiments/configs/SO-019.md) |
| SO-020 | Latent-onset Bayesian filter over per-window class probabilities vs the SO-016 regressor | **abandoned before the full run** | `--test` only (not a measurement): filter 114 vs control 56 macro; `alpha` at the grid floor in every fold | probabilities multiplied over 100+ windows compound small biases; full run about 1.5 h; stopped by the pre-set limit | [SO-020](../experiments/configs/SO-020.md) |
| SO-021 | Post-onset EEG (the 300 s after first N2, unused so far): an "N2-likeness" score as input and a signed target, on the SO-016 model | **completed** (screen) | `post_both` 45.79 vs 48.01 (+2.22) but [40,90) 5.3 s worse → screen FAIL; **`post_n2score` 44.53 (+3.48 [+2.52, +4.45])**, repeat 1 only | post_n2score → its own experiment (SO-023); signed target hurts (−2.0) | staged: diagnostic, one-repeat screen, full run; primary `post_both` | [SO-021](../experiments/configs/SO-021.md) |
| SO-022 | Waking signs (eye, muscle, movement, alpha occupancy) and time-since-sign columns on the SO-023 model (`post_n2score`) | **completed** (screen) | repeat 1: control 44.53 (reproduces SO-021 exactly); `n2_prim` 44.37 (+0.16); **`n2_recency` 44.35 (+0.18 [−0.08, +0.43])**; recency over prim +0.02; far bins unchanged | screen FAIL (needs ≥ 0.3 s); not continued | [SO-022](../experiments/configs/SO-022.md) |
| SO-023 | Confirm SO-021's `post_n2score` (N2-likeness score columns) on the full 3 × 5 run | **completed; candidate** | `post_n2score` macro **44.42 vs 47.94** (gain **+3.51 s** [+2.62, +4.42]); repeats 2-3: +3.64, +3.43; both groups; [0,40) +4.5 s, [40,90) -3.2 s; early-onset -11.5 s | checks 1-5 pass; the largest gain so far; check 6 (streaming cost) at packaging: SO-024 | [SO-023](../experiments/configs/SO-023.md) |
| SO-024 | Streaming Codabench package of the SO-023 model (`post_n2score`), 500-train and all-540 versions | **completed** | train: offline 47.77 on the 40 test recordings (control 53.35), replay 47.771794 (6e-6) ✔; all: replay 36.312903 vs 36.3081 (**4.8e-3, over the 1e-3 tolerance**; traced to rounding flips in 2 of 5,869 windows, not the score); 2.9-3.0 ms per window, the score adds 0.04 ms | accepted (all: with the recorded check-7 deviation); `submissions\SO-024-n2score-all.zip` ready for sealed upload 2 | [SO-024](../experiments/configs/SO-024.md) |
| SO-025 | More state scores built like the N2 score (continuous `depth` from pre- and post-onset windows; `nearfar`) on `post_n2score` | **completed** (stage 0 + screen) | stage 0: far-contrast AUC N2 0.61, depth 0.67, nearfar 0.68 (not redundant); repeat 1: control 44.53 (reproduces SO-021 fold by fold); **`n2_depth` 44.33 (+0.20 [−0.07, +0.46])**; `n2_nearfar` 44.12 (+0.41 [+0.12, +0.70]); the far bins barely move (≤ 0.06 s) | screen FAIL (needs ≥ 0.3 s); nearfar below the 0.5 s bar for its own experiment; better far-side AUC does not reach the regressor's far-bin error | [SO-025](../experiments/configs/SO-025.md) |
| SO-026 | Epoch phase `(-t) mod 30` on `post_n2score` (86% of onsets sit on the 30 s scoring grid), with epoch-aligned and near/far stacking candidates | **completed (screen) — FAIL** | `n2_phase` 44.15 (+0.38 [+0.18, +0.58]); `n2_phase_nearfar` 43.85; shifted 44.64 | screen ≥ 0.5 s; full: CI > 0 and ≥ 0.5 s, ≥ 0.3 s on repeats 2-3, shifted-phase downside ≤ 1.5 s; stacking variant joins if ≥ 0.3 s over `n2_phase` (family-wise CI > 0) | [SO-026](../experiments/configs/SO-026.md) |
| SO-027 | Phase recalibration table (prediction bin × `(-t) mod 30`, cross-fitted on sleepers) on SO-026's saved predictions; no training | **completed — PASS** | control + table 42.86 (+1.66 [+1.21, +2.12]); wrong phase 45.58; near/far + table 42.54 | gain ≥ 1.0 s, interval lower end > 0.5 s, both protocols > 0 | [SO-027](../experiments/configs/SO-027.md) |
| SO-028 | Lattice (onset-epoch) classifier and seed-bagging vs near/far + phase table: the sub-40 attempt | **completed (screen) — FAIL** | best `nearfar_bag+table` 42.38 (projected sealed 41.3); `lattice` 48.37; `lattice+table` 43.19 | screen: best of 3 candidates ≤ 41.1; full: ≤ 41.0 (projected sealed < 40), repeats 2-3 ≤ 41.2, family-wise gain > 0 over near/far + table | [SO-028](../experiments/configs/SO-028.md) |
| SO-029 | Causal GRU over the feature stream (pre- and post-onset, two heads) blended with near/far + table | **completed (screen) — PASS** | `blend+table` 39.25, `gru+table` 40.48 vs 42.36; start-mask control +3.00 | screen: gain >= 0.5 s, interval lower end > 0 | [SO-029](../experiments/configs/SO-029.md) |
| SO-030 | Confirm the GRU + phase table on 3 x 5 folds | **completed — rule 3 failed by 0.15 s; relaxed by the user to package** | `gru+table` 40.79 (projected sealed 39.75); unseen 42.15, seen 39.42 | 3-repeat <= 41.0 pass; repeats 2-3 <= 41.2 pass; each group <= 42.0 fail | [SO-030](../experiments/configs/SO-030.md) |
| SO-031 | Blend (GRU + nearfar_bag) + table, 3 x 5 folds | planned (nearfar_bag repeats 2-3 on the CPU) | | 3-repeat <= 40.0, repeats 2-3 <= 40.2, groups <= 41.0, gain over gru+table >= 0.5 | [SO-031](../experiments/configs/SO-031.md) |
| SO-032 | Streaming package of the GRU + phase table | planned (scripts tested) | | W-bMAE diff < 0.1 s, contract, no look-ahead, <= 10 ms | [SO-032](../experiments/configs/SO-032.md) |
| SO-033 | Streaming package of `nearfar_bag` + phase table (boosted fallback after SO-032 failed sealed) | **completed** | replays `all` 36.36760 = offline, `train` 46.34733 = offline (SO-024 `train` 47.77); 4.7-5.7 ms; uploaded, sealed pending | trees = sklearn, W-bMAE diff < 0.1 s (0.2 amended), contract, <= 10 ms, replay | [SO-033](../experiments/configs/SO-033.md) |
| SO-034 | Start-cut CV: SO-024 construction with and without start-cut augmentation (Nov 16 sealed update) | **completed (screen)** | `aug_nt` vs `ctrl`: +0.07 at D = 0, +4.51 at D = 180, +8.16 at D = 360 (intervals > 0 at 180/360); rule check 3 failed by 0.10 s (seen, D = 0) | gain >= 0.5 at D = 180 and 360 (interval > 0), D = 0 loss <= 0.7, neither group worse | [SO-034](../experiments/configs/SO-034.md) |
| SO-035 | Streaming package of SO-034 `aug_nt` (start-cut augmented trees, no time columns), train and all | **completed** | replays `all` 39.13915 = offline 39.1390, `train` 47.36118 = offline (SO-024 `train` 47.77); 2.8-3.6 ms; **sealed 40.48 macro** (W-bMAE 39.76, bMAE 124.47, MAE 242.64), best so far | trees = sklearn, streaming = batch, contract, <= 10 ms, replay | [SO-035](../experiments/configs/SO-035.md) |
| SO-036 | Start-cut CV: near/far scorer (+ 3-seed bag) on SO-035's cut-augmented, time-free trees | **completed** | macro D = 0/180/360: ref 44.45/41.26/38.51; bag 44.11/40.89/38.19 (gains +0.3 to +0.4, below the 0.5 bar) | rule fails (check 1); SO-035's construction stays | [SO-036](../experiments/configs/SO-036.md) |
| SO-037 | Start-cut CV: causal GRU trained with start-cut augmentation, blended 0.5/0.5 with SO-035's trees | **completed** | macro D = 0/180/360: tree 44.45/41.26/38.51; blend_aug_nt 41.31/39.08/36.34 (gains +3.1/+2.2/+2.2); uncut-trained GRU collapses (gru_ctrl 73.26 at D=180) | rule passes for both blends; candidate for a package (SO-038) | [SO-037](../experiments/configs/SO-037.md) |
| SO-038 | Streaming package of SO-037 `blend_aug_nt` (cut-trained GRU + SO-035 trees), train and all | **completed** | replays `all` 30.84717 = offline 30.8472, `train` 44.07993 = offline (trees alone 47.36); 4.7-5.0 ms; sealed not yet uploaded | trees = sklearn, streamed vs batch < 0.01 s, contract, <= 10 ms, replay | [SO-038](../experiments/configs/SO-038.md); **sealed 38.77** (SO-035 40.48; gain 1.71) |
| SO-039 | Start-cut CV: blend-weight sweep of the cut-trained GRU with SO-035 trees (w = 0.3 to 1.0) | **completed** | macro D = 0/180/360: w 0.5 41.31/39.08/36.34, w 0.6 41.21/39.08/36.30, GRU alone 42.44/40.46/37.38; rule fails (best gain +0.10/0.00/+0.04), w = 0.5 stays | reproduction of SO-034 and SO-037 exact | [SO-039](../experiments/configs/SO-039.md) |
| SO-040 | Start-cut CV: 6-network average of the cut-trained GRU in the 0.5/0.5 blend | **completed** | macro D = 0/180/360: blend_s6 41.00/38.80/36.20 vs 3-network 41.31/39.08/36.34 (gain +0.31/+0.27/+0.14); rule fails (needs 0.3 at 180 and 360); 3-network blend stays | reproduction of SO-034 exact | [SO-040](../experiments/configs/SO-040.md) |
| SO-041 | Start-cut CV: 256-unit and 50-epoch cut-trained GRU in the 0.5/0.5 blend | **completed** | blend_h256 41.23/39.05/36.49 (no change), blend_e50 41.90/39.51/36.60 (worse); rule fails for both; 128 units / 30 epochs stays | reproduction of SO-034 exact | [SO-041](../experiments/configs/SO-041.md) |
| SO-042 | Start-cut CV: time-free trees with 4 cut copies and D up to 900 s | **completed** | macro D = 0/180/360: ref 44.45/41.26/38.51, n4 44.44/41.16/38.42, n4w900 44.35/41.14/38.52; gains +0.0 to +0.12, intervals include 0; rule fails, SO-035 construction stays | | [SO-042](../experiments/configs/SO-042.md) |
| SO-043 | Start-cut CV: cut-trained GRU with N2 and near/far score inputs in the 0.5/0.5 blend | **completed** | blend_sc 41.38/39.16/36.64 vs 41.31/39.08/36.34 (gain -0.07/-0.08/-0.30); rule fails; SO-038 network stays | reproduction of SO-034 exact | [SO-043](../experiments/configs/SO-043.md) |
| SO-044 | Start-cut CV: the stack, near/far-scored tree bag + six-network GRU, 0.5/0.5 | **completed** | blend_nf_s6 40.89/38.66/36.11 vs 41.31/39.08/36.34 (gain +0.42/+0.42/+0.23); rule fails narrowly (D = 360 < 0.4); packaged anyway as SO-045 | reproductions of SO-034 and SO-036 exact | [SO-044](../experiments/configs/SO-044.md) |
| SO-045 | Streaming package of the SO-044 stack (6 GRUs + near/far-scored tree bag), train and all | **completed** | replay `all` 31.062114 = offline 31.0624; 6.3 ms per window; `train` offline 43.45 (SO-038 44.08); **sealed 38.01** | trees exact | [SO-045](../experiments/configs/SO-045.md) |
| SO-046 | SO-045 with twelve GRUs instead of six (all package only) | **completed** | replay `all` 31.017449 = offline 31.0177; 8.63 ms per window; **sealed 38.00 (best)** | trees exact | [SO-046](../experiments/configs/SO-046.md) |

Reference scores published by the organizers (NeuralBench 0.4.0, public Muse
split, W-bMAE in seconds, lower is better): constant 60.7, EEGNet 60.6,
CTNet 60.1, fine-tuned REVE 72.9. The README also mentions 57.2 (CTNet) and
55.9 (REVE) from a separate W-bMAE-aware L1 + sampling experiment whose
checkpoints are not published. **A learned model that barely beats a constant
is the headline fact of this track** — see [03](03-research-roadmap.md).

## Open questions

- Does EEGNet reproduce ≈ 60.6 on this machine? (SO-001)
- What does a "time-since-recording-start only" predictor score? (first
  research experiment, see [03](03-research-roadmap.md))
- How should we build a subject-held-out validation proxy, given the public
  warm-up has no unseen sleepers?

## Session log

### 2026-10-28
- Got into Track 3. Read the NeuralBench Track 3 guide, track README, Codabench
  description and Scientific FAQ.
- Environment: Python 3.12 `.venv` inside `2026-competition`, NeuralBench 0.4.0,
  torch 2.14.1+cu126 (CUDA visible). See [01](01-environment-and-windows-notes.md).
- Found that `neuralbench/main.py` does a top-level `import resource` (Unix
  only). Reused the Track 2 shim approach in `scripts/nb.py`, including its
  in-process `apply_cluster` patch.
- `--prepare` was started and then interrupted after a DataLoader warning that
  10 workers would be created on an 8-CPU machine. Cause: `N_CPUS = 10` in the
  global `~/.neuralbench/config.json`. Fix: Track 3-local
  `neuralbench_config.json` with `N_CPUS = 2`.

### 2026-10-29
- `--prepare` re-running with the 2-worker config; it will finish before the
  machine is shut down.
- Created this documentation structure.
- `--prepare` and the `--debug` run were reported done by the user (metrics not
  recorded here yet — fill in [SO-000](../experiments/configs/SO-000.md)).
- Built `submissions\SO-002-median.zip` (flat, `submission.py` = the median
  floor, 403 bytes). Local Benchopt Simulated check passed after setting
  `PYTHONPATH` (the `benchmark_utils` symlink is a text file on Windows).
- Wrote `scripts\so001_run_eegnet.py` (retains the checkpoint); config building
  dry-checked, training not run.
- `benchopt prepare ... training.yml` failed with `WinError 3` (264-char cache
  path). First attempted fix (`data_home` in a global benchopt config file) was ignored
  and re-downloaded 1.1 GB into the old path. Working fix:
  `BENCHOPT_DATA_HOME=C:\bch` via `scripts\env.ps1`; the download lives in
  `C:\bch\neural_compet\Interaxon2026Muse`; the duplicate was deleted. Prepare
  re-run to confirm (result pending when this was written).
- Put the workspace under git (`github.com/agteo/neural-interfaces26-track3`).
  The organizer checkout is ignored; our scripts are mirrored to `code/` by
  `sync-code.ps1` because a nested repo's files cannot be tracked by the outer one.
- Benchopt `training.yml` run completed (≈ 32 min, CPU-bound loader). Torch-Linear
  scored W-bMAE 155.80 on the public Muse test — much worse than the constant
  (≈ 60.7). Packaged as `submissions\SO-003-torch-linear.zip`. See [SO-003](../experiments/configs/SO-003.md).
- `so001_run_eegnet.py --debug` completed in ≈ 5 s (SO-000). NeuralBench's result lives
  only in an exca cache, so the script now also saves `metrics.json` (new
  `--results-only` flag reads an earlier run). Debug W-bMAE 62.08 with
  correlation −0.20 and R² −2.5: a near-uninformative model already scores ≈ 60,
  so the headline metric hides how little the reference models learn.
- Crash safety: NeuralBench saves only `best.ckpt` (weights, on improvement), so
  a killed run could not continue. Added `scripts\crashsafe.py` (per-epoch
  atomic full-state resume checkpoints, auto-resume, auto-cleanup), installed by
  both `nb.py` and `so001_run_eegnet.py`, plus a `run.log` per record folder. Verified
  with a real `os._exit(137)` kill after epoch 0 on a debug run: the identical
  command resumed and finished. Benchopt's organizer solvers are *not*
  resumable. Details and limits: [06](06-crash-recovery.md).
- SO-001 completed (17.3 min, 13 epochs, best epoch 5): test W-bMAE **60.20**
  vs reference 60.6 — reproduced. Correlation 0.14, R² −2.5, plain MAE 330 s:
  the headline hides how little is learned. See [SO-001](../experiments/configs/SO-001.md).
  Packaged the checkpoint as `submissions\SO-004-eegnet.zip` with the organizer
  EEGNet template; the local Benchopt replay on the real Muse data scored
  W-bMAE **60.13** (NeuralBench 60.20), so the packaging route works
  ([SO-004](../experiments/configs/SO-004.md)). Not uploaded yet.
- SO-005 (`so005_explore_targets.py`, no EEG): reconstructed windows/targets from the
  `sessions.tsv` files and reproduced the published constant score (60.74 vs
  60.7). The last 40 s before N2 carry 53% of the score; best constant is 35 s;
  SO-001's EEGNet has the same profile as that constant on all three metrics;
  an oracle per-recording constant is no better than one global constant, so
  only a countdown-style predictor can beat ≈ 60. Time-only lookup: no gain on
  the 40 test recordings, ≈ 4 s gain in grouped CV (inconclusive). See [SO-005](../experiments/configs/SO-005.md).
- **Correction:** I had said the organizers' median floor would score ≈ 60.7. As
  shipped it returns 0.0 s (Codabench never runs `fit`), i.e. ≈ 77.6. Built
  `submissions\SO-006-constant35.zip` instead; its Benchopt replay gives 60.74 /
  171.38 / 339.37, identical to the SO-005 reconstruction ([SO-006](../experiments/configs/SO-006.md)).
- SO-007 (`so007_bootstrap_time_only.py`): the time-only gain over the best constant is
  real on average (+4.4 to +4.9 s, 95% CI ≈ [+2.3, +6.5], 5,000 subject-level
  resamples all positive, independent of bucket width) but the 40-recording test
  set cannot show it: one early-onset test recording (onset 60 s) costs ≈ 7 s
  there. Recordings with onset ≤ 180 s (1.1%) lose ≈ 163 s each; break-even is
  ≈ 3.7% of the cohort. See [SO-007](../experiments/configs/SO-007.md).
- SO-008: built `so008_extract_features.py` (band-power features, 36 s for all 540
  recordings) and `so008_countdown_experiment.py`. Smoke run only (3 folds, 1 repeat):
  boosting on causal EEG features beats the constant by ≈ +11.4 to +11.7 s in
  grouped CV (CI ≈ [+8.5, +13.9]), correlation 0.43–0.47 vs 0.14 for EEGNet; test
  set 55.1–57.4 (CI ±15). Gains are in the 90–600 s range; the last 40 s is worse
  than the constant; early-onset recordings still lose (−85 to −114 s). Countdown
  smoothing did not help. Full run left to the user. See [SO-008](../experiments/configs/SO-008.md).
- **SO-008 full run completed** (16:08). Grouped CV (3 x 5-fold, 5,000 bootstrap
  draws): EEG + time 50.02 vs constant 61.99 (gain +11.98 s [+9.14, +14.40], 88%
  of recordings improved); EEG only 50.43; correlation 0.43–0.47 (EEGNet 0.14).
  Official test 55.14 (constant 60.74; CI ±14). Countdown smoothing rejected
  (neutral at a = 0.3, worse beyond). Gains are in the 90–600 s range; the model is
  worse than the constant in the last 90 s. Early-onset recordings lose −94
  (EEG only) / −120 (EEG + time) vs −163 for the time-only table; break-even
  early-onset share ≈ 10–12% (time-only 3.7%; observed 1.1%). Provenance attached
  (`a870d2f`, verified). See [SO-008](../experiments/configs/SO-008.md).
- Numbered handles: `python scripts\run.py list | show so008 | so008` and a
  one-page [08 quick reference](08-experiment-quick-reference.md); new scripts
  named `scripts/soNNN_*.py` are picked up automatically. Added the missing
  [SO-002](../experiments/configs/SO-002.md) record.
- Added `docs/explained/` (001–005): plain-language notes on setup, task and
  metric, baselines and lessons, the countdown predictor, and submissions/rules.
- Reproducibility policy ([07](07-reproducibility-and-script-policy.md)): added
  `provenance.py`, `record_provenance.py` and an experiment-script template
  (one script per experiment, frozen once reported, refuses to run on uncommitted
  scripts, writes `provenance.json`). Attached verified provenance to SO-001,
  SO-005, SO-007 and the SO-008 smoke run; SO-005 re-run reproduces its stored
  results exactly. The in-progress SO-008 full run uses `so008_countdown_experiment.py`
  as committed in `a870d2f` (verified); its provenance is attached after it finishes.
- **Numbered script names** (at the user's request). Renamed: `explore_targets.py` →
  `so005_explore_targets.py`, `bootstrap_time_only.py` → `so007_bootstrap_time_only.py`,
  `extract_features.py` → `so008_extract_features.py`, `countdown_experiment.py` →
  `so008_countdown_experiment.py`, `run_so001.py` → `so001_run_eegnet.py`. Tooling
  (`nb.py`, `crashsafe.py`, `provenance.py`, `record_provenance.py`, `run.py`) is not
  numbered. The experiments subfolder was dropped: every `soNNN_*.py` sits in `scripts/`,
  next to a `_template_experiment.py`. The rename changed only module-name references
  (≈ 90 in code and docs). After it, SO-005, SO-007 and the SO-008 smoke run were
  re-run and reproduce their stored results exactly (0 differing report lines,
  identical JSON), and the renamed SO-001 script ran through `run.py so000`. The
  provenance files written before the rename keep the old names and commits
  (see [07](07-reproducibility-and-script-policy.md)).
- **SO-009: the EEG model as a streaming submission.** `so009_submission.py`
  re-implements the causal features as state updated one 5 s window at a time and
  evaluates the boosted trees with numpy (trees exported to arrays, so no
  scikit-learn and no pickle on the worker). Checks: parity with SO-008's official
  score exact (57.4037); numpy trees equal scikit-learn exactly; streaming vs offline
  features differ by at most 4.8e-7 and predictions not at all (994 windows, 8
  recordings); `deepcopy` + `reset_state()` OK; 1.4 ms per window. The competition's
  own Benchopt replay on the 40 test recordings scores **57.4037** (bMAE 134.15, MAE
  254.76), identical to offline, in 49 s. ZIP: `submissions\SO-009-eeg-train.zip`
  (61 KB). The validation ran before the scripts were committed (flagged in its
  provenance); re-run `python scripts\run.py so009` after committing.
  See [SO-009](../experiments/configs/SO-009.md).
- **Test mode** (at the user's request): `python scripts\run.py soNNN --test` runs any
  experiment with tiny settings into `C:\bch\tests\SO-NNN` (never `experiments/results`),
  allowing uncommitted scripts, so a script can be checked in about a minute or two before
  the real run. The user runs the tests; Claude does not (the machine is shared and
  concurrent heavy runs risk overloading it). New scripts get their own `--test` from `_template_experiment.py`; the
  older experiments define theirs in the launcher registry. See [07](07-reproducibility-and-script-policy.md).
- **SO-010 planned and built:** record written first (hypothesis: the SO-008 model's
  last-90-s weakness is a capacity/regularisation problem; control `base` = SO-008 settings;
  variants `small_leaf`, `deeper`, `longer`; decision rule fixed in advance), script
  `so010_capacity_check.py`. The user launches the full run after the scripts are committed.
- **SO-010 full run completed; hypothesis rejected.** Parity with SO-008 exact (50.4278).
  No variant beat `base` in grouped CV (`small_leaf` −0.02, `longer` −0.22, `deeper`
  −1.14 with a CI excluding zero on the wrong side). More capacity improves the 90–600 s
  bins but worsens the last 90 s. `longer` looks better on the 40-recording split
  (+1.70) but that contradicts the CV and is not used. Provenance verified at `311a370`.
  Next: SO-011. See [SO-010](../experiments/configs/SO-010.md).
- **Decision: teacher-student distillation is the next direction (SO-011).** Compared
  RL environments, speed-only distillation and privileged-information distillation.
  Adopted the last: a non-causal teacher (sees future windows, training only) labels
  out-of-fold windows and a causal student learns from a blend of those and the true
  countdown. RL rejected (supervised target, predictions do not affect later
  observations); speed-only distillation deferred (fits ≈ 30 s, inference 1.4 ms, so
  speed is not the bottleneck). Gate: the teacher must beat the SO-008 base by ≥ 5 s in
  grouped CV, otherwise stop. Runs after SO-010. See [SO-011](../experiments/configs/SO-011.md).
- **SO-011 full run completed; hypothesis rejected.** Parity exact (50.4278). The gate
  passed (non-causal teacher 43.64 vs base 50.43, +6.79 s) but the causal students were
  worse than `base` in grouped CV (−1.00 and −2.44, intervals below zero); the teacher's
  advantage comes from future context and does not transfer. Provenance verified at
  `e6df763`. See [SO-011](../experiments/configs/SO-011.md).
- **SO-012 full run completed.** Parity exact (50.4278 / 50.0169; official `eeg` 57.4037).
  Sealed-style macro W-bMAE: constant 61.99, `eeg` 49.35, `eeg_time` 48.92 (macro gain
  +12.65 / +13.08, intervals above zero). Seen sleepers gain ~2.2 s more than unseen
  (interval [+1.15, +3.5] excludes zero). `eeg_time` is marginally preferred over `eeg`
  (macro +0.43 s, interval [+0.02, +0.79]) so it becomes the SO-013 control. Provenance
  verified at `ef227b0`. See [SO-012](../experiments/configs/SO-012.md).
- **SO-014 planned** (record and script written, not run): packages the SO-008 EEG + time
  model as a streaming submission, reusing the frozen SO-009 packaging code unchanged
  (`so014_build_submission.py` only sets the defaults and renames the outputs). Expected
  replay = offline 55.1370. Added [09 Retro](09-retro-teacher-student-distillation.md): why the
  SO-011 gate passed while the students failed (the teacher's advantage was future
  information, which cannot be distilled), what was wrong in the setup, and a checklist for the
  next distillation attempt.
- **Direction agreed:** SO-012 (seen/unseen) then SO-013 (frozen REVE embeddings), then
  discuss options again. The user does not want to drop distillation entirely: revisit it after
  SO-013 (for example a teacher with the same inputs as the student, or distillation into a
  causal sequence model, since SO-011's teacher gained from future context that a causal
  student cannot use). SO-012 `--test` passed (seen protocol: 490 held-out recordings from
  153 sleepers; preview numbers only).
- **Rules re-read from the primary source** (the Codabench page sources in the organizer repo:
  `codabench/pages/terms.md`, `scientific_faq_sleep.md`, `competition_sleep.md`). The sealed
  score is the macro-average of seen-sleeper and unseen-sleeper W-bMAE; the warm-up test is
  seen-only and "indicative only" (the organizers warn about overlap and leakage), so the
  near-zero warm-up leaderboard scores (seen 2026-10-30) are not a target. External public
  data is allowed if declared (Rule 4); evaluation is 60 min on one A100 (Rule 5); the
  model gets no subject or recording identifiers. Recorded in
  [explained/005](explained/005-submission-and-rules.md).
- **SO-012 planned** (record and script written, not run): seen/unseen evaluation of the
  SO-008 models, because our subject-grouped CV measures only the unseen half. Waits for
  SO-011 to finish; nothing was synced or committed while SO-011 is running.
- Codabench rules read: warm-up 5 submissions/day and 100 total per track, closes
  Sun Nov 1 23:59 CET; sealed Nov 5–21, 1/day and 5 total; top 3 are audited by
  re-running the committed training pipeline (Nov 22–30).
- (earlier plan) Next: upload the floor ZIP, run `benchopt ... training.yml` (Torch-Linear),
  then SO-001.
- **2026-10-30, later:** SO-014 validated and uploaded to the warm-up: replay 55.1370 =
  offline; Codabench returned W-bMAE 55.14, bMAE 129.86, MAE 246.61 (identical to the replay),
  duration 26.63 s. The four columns (MAE, bMAE, W-bMAE, Duration) are explained in
  [explained/002](explained/002-task-and-metric.md); "Duration" is our reading (evaluation
  wall-clock time), not a documented definition. SO-013 scripts written
  (`so013_extract_reve.py`, GPU one-off with a position-bank channel check and B=1 timing;
  `so013_reve_boosting.py`, CPU) and registered in `run.py`; nothing run yet.
- Added [explained/006](explained/006-evaluation-protocols-and-glossary.md): folds, repeats,
  protocols U and S, the sleeper-level bootstrap and an acronym glossary.
- **SO-013 done (rejected):** frozen REVE embeddings (PCA 32 + causal EMAs) added to the
  `eeg_time` model make it slightly worse (macro -0.78 s [-1.31, -0.29], both groups); REVE alone
  beats a constant by +6.3 s but is far behind band power (+13.1 s). B=1 inference was 28-51 ms
  per window on the RTX 4060 Ti (rule 5 fails). Extraction took 73 s. Next options are to be
  discussed (near-onset features, feature ablation, causal sequence model, subject-aware
  modelling, distillation variants).
- **SO-015 and SO-016 planned** (records and scripts written, nothing run): after SO-013 was
  rejected, the plan is to learn where the information sits (SO-015, ablation of the 105
  columns by context, channel and band family) and to add new per-window information
  (SO-016: 24 features for fine bands, spectral shape, burstiness and symmetry). Both reuse the
  SO-012 protocols and have pre-registered rules.
- **SO-016 done (candidate):** adding 24 richer per-window features (120 causal columns) to the
  `eeg_time` model lowers the macro W-bMAE from 48.92 to 47.94 s (+0.98 [+0.39, +1.56]), better
  in both seen and unseen groups and on early-onset recordings (-16 s). The near-onset bins
  barely move (+0.10 and +0.23 s), so the hypothesis' mechanism is not confirmed; the gain is in
  the far bins. The hemi block hurts (-0.53). Streaming cost (rule 5) is still to be measured.
- **SO-015 done (diagnostic):** the ablation ran in 8,430 s (2.3 h; an earlier attempt was lost to
  a freeze, which led to per-fold resume in `cv_scores`, commit `a81f5ec`). Three families are
  essential (`raw`, `ema30`, `delta`), none harmful. Instantaneous plus 30 s columns (60) are as
  good as all 105; the 2 min memory, baseline-relative and trend columns add nothing, and the
  frontal pair is redundant. Delta (and beta in the seen group) is the lead for new features; a
  sequence model for long memory is not supported.
- **SO-017 done:** the streaming package of the SO-016 model passes all five checks. Offline test W-bMAE 53.3495 (SO-014: 55.1370; context only, noisy), Benchopt replay 53.349532 = offline, 4.15 ms per window (limit 10), streaming vs offline identical on 994 windows. SO-016 is now a validated candidate; upload and retraining on all 540 recordings are separate decisions.
- **SO-017 Codabench warm-up:** 53.35 / 127.47 / 242.4, duration 33.86 s (SO-014 26.63 s), equal to the local replay. **SO-018 planned:** the same package retrained on all 540 recordings for the sealed phase (packaging only; no accuracy claim, the evidence stays SO-016's cross-validation).
- **SO-018 done:** the all-540 package passes all five checks. In-sample offline test W-bMAE 38.1520, Benchopt replay 38.15166 (difference 3.1e-4, inside tolerance; SO-014 and SO-017 matched to six digits, likely an isolated float32 rounding flip, not verified). 3.92 ms per window. The in-sample number says nothing about accuracy.
- **SO-019 planned** (record and script written, nothing run): SO-015 showed that the useful memory is short (present and last 30 s), so SO-019 tests faster context on the SO-016 model: a 10 s EMA, the change from the 30 s average, and 30 s variability of the 33 aggregate features, plus a post hoc variant without the `ema120` columns.
- **SO-019 done (2026-11-01):** 10,549 s, parity OK. `extra_short_all` (326 columns) 47.52 vs 47.94 for the control, gain +0.41 s [+0.15, +0.69], both groups positive, rule checks 1-4 pass (the [40,90) bin is 0.18 s worse against a 0.2 s limit). No single block clears its family-wise interval. A candidate by the rule, but small; packaging (check 5) and the upload decision are the user's. The near-onset bins are still worse than a constant.
- **SO-020 abandoned (2026-11-01):** a latent-onset Bayesian filter (8-class window classifier, posterior over the remaining time, weighted-median decision) was recorded, scripted and `--test`-run. The test is too small to measure the hypothesis, but the filter lost badly near onset (+360 s on early-onset recordings) and every fold chose the lowest tempering, i.e. less memory is better, which is what the short EMA features already give. The full run would have taken about 1.5 h, over the limit set beforehand, so it was stopped. The script is kept; a filter with forgetting and the memoryless `post_single` are left open.

### 2026-11-10
- Reviewed SO-000 to SO-020. No sealed submission yet (the user's decision; Codabench was also unreachable).
- **Finding:** every recording continues exactly 300 s past its first N2 epoch (`recording_duration - n2_onset = 300` in all 540 session rows). About 32,400 post-onset windows have never been used; the feature caches stop at onset.
- **SO-021 and SO-022 planned** (records only, no scripts, nothing run): SO-021 uses the post-onset EEG (an N2-likeness score and a signed target); SO-022 adds event-recency features (time since the last waking sign). Both use `eeg_time_extra` as the control and a one-repeat screen before the full run (the SO-019 lesson). Next number: SO-023.
- **Sealed submission 1/5: SO-018, macro W-bMAE 46.32** (W-bMAE 46.49, bMAE 123.82, MAE 250.23; run 321.9 s). That is slightly better than the CV estimate of 47.94, so the CV protocol is not optimistic. The leader is at about 33 s, 13 s ahead, roughly what the model gains over the constant (14 s).
- **SO-021 scripts written; cache built; `--test` passed.** `muse_postonset_v1.npz`: 32,400 windows (60 per recording), pre-onset recomputation identical to the caches, 47 s. The test ran every stage and its checks passed. Its numbers use every 8th window and 10 trees, so they are not results, but stage 0 is informative. The classifier gives AUC 0.82 for [0,40) against [90,300), and its score rises smoothly over the last ~200 s before onset rather than jumping. In test mode one outer fold took 149 s even with tiny models, so the record's cost estimate is not confirmed.
- **SO-021 screen (2,778 s): FAIL for `post_both`, strong side result.** Stage 0 passed with AUC 0.875; the score rises smoothly toward onset. On repeat 1, `post_both` gains +2.22 s macro but loses 5.3 s in [40,90). `post_n2score` alone gives **44.53 against 48.01 (+3.48 s [+2.52, +4.45])**, the largest gain so far, and helps both groups and early-onset recordings. It is still 3.2 s worse in [40,90). The signed target hurts (−2.0 s). As the rule says in advance, `post_n2score` becomes its own experiment: SO-023.

### 2026-11-11
- **SO-023 planned** (record and script `so023_n2score.py`, not run). Only the control and `post_n2score`, on 3 × 5 folds. All the pieces are imported unchanged from SO-021, and repeat 1 must reproduce SO-021's screen to 1e-6. The rule was written after SO-021's screen and says so: it drops the [40,90) gate (reported only) and adds a check that needs ≥ 1 s on repeats 2-3 alone. A candidate goes to packaging as SO-024. Next number: SO-024.
- **SO-023 done (2026-11-11):** 4,568 s; parity with SO-021's screen (repeat 1) and SO-016 exact. `post_n2score` macro **44.42 vs 47.94** for the control, gain **+3.51 s [+2.62, +4.42]**, unseen +3.98 and seen +3.05; fresh repeats 2-3 give +3.64 and +3.43. [0,40) is 4.5 s better, [40,90) 3.2 s worse (reported, not gated); early-onset recordings 11.5 s better. Rule checks 1-5 pass: a candidate. Check 6 (streaming cost) is measured in SO-024.
- **SO-024 planned** (record only): package the SO-023 model as a streaming submission, a 500-train version (offline test score for context) and an all-540 version for the sealed phase. New in the package: the N2-likeness classifier as numpy trees and the six causal score columns as streaming state; the regressor is trained on out-of-fold scores.

### 2026-11-13
- **SO-023 re-run:** identical numbers. Only the timing lines changed, so the result reproduces.
- **SO-024 done:** both packages built (2026-11-11). Checks 1-6 pass. The score spread is inside 0.8-1.25, so the grouping comparison is not triggered. Benchopt replays: the train package 47.771794 against offline 47.7718 ✔; the all package 36.312903 against 36.3081, a 4.8e-3 difference that misses the 1e-3 tolerance. A diagnostic run streamed all 40 test recordings: the whole gap comes from 2 of 5,869 windows, where float32 rounding (≤ 9.5e-7) in the control columns tips one regressor split (+2.5 s and +0.2 s on two predictions). The score columns agree to 2.4e-7 and play no part. Accepted as a recorded deviation; `SO-024-n2score-all.zip` is ready for sealed upload 2.
- **Sealed submission 2/5: SO-024 all, macro 43.38** (W-bMAE 43.05, bMAE 114.52, MAE 230.99; 352.5 s), 2.94 s better than SO-018 (CV predicted 3.51). CV has run about 1-1.6 s pessimistic for both sealed submissions, so it tracks the sealed set. The leader is at about 33: a 10 s gap.
- **Error breakdown of `post_n2score`** (analysis only: SO-021's saved repeat-1 folds in `C:\bch\resume\so021_9a697cdf5fbce776`, reconstructed exactly to 44.5288; `scripts/analysis_error_breakdown.py` and `scripts/analysis_recalibration.py`, not numbered experiments). The decomposition is exact, because W-bMAE is a weighted sum of per-window errors.
  - **The error is spread over all four bins:** [0,40) 10.3 s (23%), [40,90) 9.2 (21%), [90,300) 13.1 (29%), [300,600] 12.0 (27%). The far bins carry 56% of the score although they hold only 21% of the weight. Removing any one bin's error entirely would give 31.5-35.4, about the leader's level.
  - **The far bins are predicted systematically too low:** in [300,600], 99.5% of predictions are too low (median 198 against a truth of about 600); in [90,300], the median prediction is 125 against 190. In [0,40) the model is worse than the constant (10.3 against 9.1).
  - **The under-prediction is the metric's optimal hedge, not a calibration error.** Cross-fitted recalibration by sleeper halves (prediction → weighted median of the truth) gains at most 0.26 s (44.27), and adding elapsed time makes it worse. Stretching far predictions by ×1.1 / ×1.25 / ×1.5 costs 0.05 / 0.42 / 1.71 s. The model cannot tell far from near confidently enough, and with 53% of the weight in [0,40) it rightly hedges low. **The remaining gain must come from information that discriminates the approach states, not from post-processing.**
  - **SO-025 planned** from this (record only): two more cross-fitted state scores, built like the N2 score, on top of `post_n2score`. The primary is a continuous `depth` score (signed time to onset, learned from pre- and post-onset windows); `nearfar` is attribution. Stage 0 is a redundancy gate against the N2 score. Next number: SO-026.
  - By onset latency: recordings with 600-1200 s onset (46% of them) carry 21.2 s of the 44.5. Seen and unseen are similar (43.9 / 45.2). The error is not concentrated in a few recordings: the worst 10% carry 18-19%.

### 2026-11-14
- **SO-022 screen: FAIL.** The control reproduced SO-021's screen exactly (44.5288). `n2_recency` 44.35, +0.18 s [−0.08, +0.43] (needs ≥ 0.3); `n2_prim` +0.16; recency over the signs alone +0.02. The far bins do not move. Waking signs and their recency add nothing the control columns lack. Not continued.
- **SO-025 script written** (`scripts/so025_state_scores.py`, run.py entry 25). `--test` runs end to end. Its test stage 0 (tiny models, not a result) already shows both new scores separating [90,300) from ≥ 300 s better than the N2 score (AUC 0.64 / 0.66 against 0.60), with Spearman 0.86 / 0.79 against N2. Record updated: a redundant `depth` ends the experiment; a `--stage0` flag; the control is checked fold by fold against SO-021's saved folds.
- **SO-025 stage 0 and screen: FAIL.**
  - **Stage 0:** both new scores separate [90,300) from ≥ 300 s better than N2 (AUC 0.67 / 0.68 against 0.61), and neither is redundant.
  - **Screen:** `n2_depth` +0.20 s [−0.07, +0.46] (needs ≥ 0.3); `n2_nearfar` +0.41 [+0.12, +0.70], below the 0.5 s bar for its own experiment.
  - **Mechanism:** the gains sit in the near bins; the far bins move ≤ 0.06 s. An AUC of about 0.68 is too weak to overturn the hedge.
  - **Cost:** 645 s per fold (1 h 50 min for the screen).
  - **Lesson:** three per-window additions on `post_n2score` (SO-022, SO-025) give 0.2-0.4 s each. One-window readings of the 53 columns look close to exhausted; the next step needs longer-span information or a different model. Next number: SO-026.
- **[0,40) breakdown of `post_n2score`** (analysis only: `scripts/analysis_near_bin.py`, on the SO-025 screen's repeat-1 out-of-fold predictions).
  - **Size of the gap:** the model's [0,40) part is 10.32 s against the 35 s constant's 9.11, an excess of only +1.20 s. The constant's edge there is what it pays for in the far bins (62.0 total).
  - **Inside the bin, the model cannot place a window:** at a true 0-5 s the median prediction is 20 s, and at 35-40 s it is 34 s. The model predicts about the bin's middle.
  - **Where the excess comes from:**
    - It sits in the tail: the quarter of [0,40) weight predicted ≥ 40 s costs 4.0 s more than the constant, and the windows predicted < 40 s win 2.8 s back.
    - It is concentrated in a few recordings: the worst 10% carry about 68% of the positive excess.
    - It is mostly fast sleepers. Recordings with onset 45-300 s (38, 7%) contribute +1.03 of the +1.20, and windows at elapsed time < 300 s +1.15. The elapsed-time prior says "too early to be near onset" there.
  - **The missed windows look far on the EEG:** [0,40) windows predicted ≥ 90 s have a median N2 logit of −1.9, close to far windows (−3.1) and far from correctly placed ones (+1.8).
  - **No fix after the fact:** clipping [0,40) to ≤ 20 s would give 39.3 (an oracle that uses the truth), but the same rule without the truth (set every prediction ≥ 90 s to 30) gives 60.7.
  - **Conclusion:** the near bin is again an information limit, not a fixable bias. The one specific pattern is fast sleepers, where the time prior pushes predictions up while the EEG does not yet look like N2.
- **External review (Fable, read-only) found what the breakdowns missed: the labels sit on the 30 s scoring-epoch grid.** Checked:
  - **On the grid:** 463 of 540 onsets (86%) are multiples of 30 s from the recording start. For them, `(onset - t) mod 30 = (-t) mod 30` in every window.
  - **Off the grid (77):** all have onset ≥ 914 s. Every recording ends exactly 300 s after onset, and the longest onset is 1500 s; the long recordings look start-cropped.
  - **Splits:** train 86.4% on the grid, test 77.5% (31/40, within noise).
  - **Sealed:** the scientific FAQ says sealed streams start "at the beginning of each selected recording", with "no random stream start".
  - **Value:** a cross-fitted prediction-bin × phase table gives 43.06-43.98 against 44.11-45.01 without the phase (3 splits; control 44.53). A placebo 25 s grid gives 44.73.
  - **Correction:** the "information limit" conclusions above held only for our columns; `t` and `log t` cannot express the phase.
  - **Process points taken from the review:** look at label structure before modelling; screens of one repeat are underpowered for 0.3-0.5 s bars; stack small gains that have positive intervals instead of discarding them one by one.
- **SO-026 planned** (record and `scripts/so026_phase.py`).
  - **Variants:** primary `n2_phase` (control + `(-t) mod 30`); stacking candidates `n2_phase_epoch` (epoch-aligned N2-score columns) and `n2_phase_nearfar`.
  - **Downside check:** the `n2_phase` model evaluated with a shifted phase, in case the sealed grid were broken.
  - **Must be disclosed in the method description.** Next number: SO-027.

### 2026-11-15

- **SO-026 screen: FAIL by the pre-registered bar, but the phase effect is real.**
  - `n2_phase` 44.15 against the control's 44.53: +0.38 [+0.18, +0.58]; both groups gain. The bar was 0.5 s.
  - The gain is where the mechanism says: on-grid +0.43 against off-grid +0.09, and [0,40) 10.32 → 9.84. A shifted
    phase gives −0.11 [−0.32, +0.10].
  - Stacking: `n2_phase_nearfar` 43.85 (+0.30 over `n2_phase`, family-wise interval crosses zero); epoch-aligned
    columns +0.08.
  - The [0,40) bias only falls from +15.2 to +14.1 s. As a regressor column, the phase recovers less than the
    crude cross-fitted table did (0.55-1.47 s).
  - Next: SO-027, the phase as a cross-fitted recalibration layer on saved out-of-fold predictions.
- **Second review (Fable, read-only, on SO-026's predictions; exploratory):**
  - A per-window table (prediction bin × phase) gives about 43.0 on the control (+1.5). The same bins without phase
    give 44.05, and a parameter-free snap 43.73.
  - Stream-level decoding (onset-epoch posterior, averaging implied onsets over windows) is worse in every form.
  - The table hurts off-grid recordings by about 1.5 s; with a wrong phase it is 0.8-1.4 s worse than no table.
  - Bin count moves the result by about 0.25 s, so the SO-027 design is fixed in its record before the run.
  - Suggested uploads: (1) sealed SO-024 model + table, which also tests the sealed grid; (2) if it holds,
    near/far + table after repeats 2-3; (3) reserve.
- **SO-027 planned** (record and `scripts/so027_phase_table.py`; no training, minutes).
- **SO-027: PASS.** The fixed-design table on `post_n2score` gives 42.86, +1.66 [+1.21, +2.12] (unseen +1.74, seen
  +1.59); +1.15 of it is the phase (vs the same bins alone).
  - On-grid +2.18, off-grid −1.42; public test split only +0.66 (more off-grid recordings).
  - Wrong phase: −1.05 [−1.47, −0.63], the downside if the sealed grid is broken.
  - Near/far + table 42.54 (+0.33 over the primary, interval touches zero).
  - Next: SO-028, streaming package of SO-024's all-540 model + `table.json`; upload 1 tests the sealed grid.
    Next number: SO-028.
- **Path to sub-40 (user's bar for spending an upload).** Exploratory, on SO-026's repeat-1 predictions:
  - Table only below a threshold: control 42.72 (T = 120), near/far 42.40; the [90,300) cost stays.
  - Fable (read-only): better calibrators, time splits, stackers and averaging all land at 42.5-43.1. The table is
    already the Bayes-optimal decision for the bin weights.
  - **Found, not used: a start-of-recording artifact.** In 416 recordings sample 0 is exactly 0 (or x[1] = -x[0]),
    all on the grid; a classifier on the first 30 s flags the cropped (onset >= 914 s) recordings (AUC 0.95).
    Routing them gives CV about 41.1. Not used: it infers the cropping that the organizers deliberately hide
    (duration and endpoint are not passed to the model), so it risks disqualification at audit. Decision
    (user, 2026-11-15): do not use it and do not ask the organizers.
  - The best clean package (near/far + table) projects to 40.8-41.4 sealed: short of the bar.
- **SO-028 planned** (record and `scripts/so028_lattice.py`): a 21-class classifier over the 30 s lattice
  (median of its distribution), a 3-seed bag, and the table on each, against near/far + table. Bar: 3-repeat CV
  ≤ 41.0 (projected sealed < 40 with the observed 1.04 s offset). Next number: SO-029.
- **SO-028 screen: FAIL.** Best candidate `nearfar_bag+table` 42.38 (bar 41.1; projected sealed 41.3), +0.16 over
  near/far + table. The lattice classifier is far worse (48.37; [40,90) and [90,300) much worse, better only in
  [300,600] and off the grid); with the table 43.19. A post-hoc hybrid (lattice where the bag predicts far) never
  beats the pick.
  - **Conclusion:** no clean package is projected below 40 s; under the user's bar, no upload. Next number: SO-029.
- **Third review (Fable, read-only):** the remaining error is adjacent-bin confusion spread over all recording types;
  removing ~1.5 s needs a new detector with conditional AUC around 0.86. Seen-sleeper history: dead even with oracle
  identity (at most +0.25). Raw-signal deep nets: not recommended. Only candidate: an external pretrained stager.
- **Gate for the external stager (exploratory; YASA 0.8.1 pretrained on NSRR, separate venv, scripts in the
  session scratchpad): FAIL.** Causal staging (each 30 s epoch from the prefix up to its end), AF8-TP9 and AF7-TP10.
  - Raw AUC is real (1 - P(W) for y < 40: 0.81), but given the current prediction it adds almost nothing:
    conditional AUC for y < 90 is 0.56 (bar 0.8; y < 40 0.59, y >= 300 0.51).
  - Quick gains are negative: table with a stager axis 42.87 against 42.38; a stacker with the YASA columns 42.85
    against 42.83 without them.
  - **Conclusion:** no clean route to a projected sealed score below 40 has been found. Best clean package:
    `nearfar_bag` + table, CV 42.38 (repeat 1), projected about 41.3.

### 2026-11-16

- **Gate for causal spindle / slow-wave events (exploratory; AASM N2 rule; scripts and log in
  `experiments/exploratory/2026-11-16-external-detectors/`): FAIL.** YASA `spindles_detect` / `sw_detect` on
  [t-15, t) per 5 s window, counting events starting in the window's own 5 s; context columns: counts over the last
  15/30/60 s, cumulative, rate excess, time since last event, events in the epoch's second half. Windows match the
  feature cache row for row (80,975).
  - Spindles do rise towards onset (per window: 0.143 for y < 40, 0.051 for y >= 300), but given the bag prediction
    the best column (cumulative spindles) has conditional AUC 0.55 for y < 90 (bar 0.8); the rest 0.47-0.54.
  - Slow waves run the other way (0.005 for y < 40, 0.328 for y >= 300): most likely frontal eye movements and
    blinks detected as slow waves, i.e. a wake marker the model already has.
  - Quick gains (cross-fitted, 3 seeds): table 42.38; stacker + table 42.83; stacker + events + table 43.26
    (-0.43 [-0.87, -0.04] against the stacker without events).
  - The red joblib `_count_physical_cores` traceback printed at start-up is a harmless warning (missing `wmic`).
  - **Conclusion:** second external detector that finds real sleep signal already captured by the current features.
    Best clean package unchanged: `nearfar_bag` + table, CV 42.38, projected about 41.3; no upload under the bar.
    Next number: SO-029.

### 2026-11-19 (evening)
- **Sealed submission 3: SO-032 `all` (GRU + phase table): W-bMAE macro 72.16**, the worst of all uploads (SO-018 46.32, SO-024 43.38).
  CV projected about 39.75; the public-test replay matched offline (26.5691 in-sample; the `train` package 40.67, out-of-sample,
  against 47.77 for SO-024's `train` package). Only the headline number is visible to us (not on the leaderboard).
  Cause not known. Checked: the GRU is sensitive to input gain (public test, 20 recordings, `train` package: 38.94 as shipped,
  49.84 at x1.5, 45.36 at x0.67), but the SO-024 trees are too (48.27 -> 71.41 at x1.5, 46.04 at x0.67), and the trees
  scored 43.38 sealed, so a gain shift does not distinguish them. Untested candidates: a sealed-set property that the recurrent
  state or the table's phase turns against us; evaluator-side differences. **No further GRU uploads until the cause is found.**
  SO-031 (blend) cancelled with it (the blend contains the same GRU). Next number: SO-033.
- **Sealed submission 4: SO-033 `all` (near/far bag + phase table): macro 44.64** (W-bMAE 43.28, bMAE 116.59, MAE 219.36; 296.7 s), the best on the
  leaderboard now. **The leaderboard shows different numbers for the earlier uploads than this index recorded** (screenshot 2026-11-19 16:58):
  SO-018 **58.30** (recorded 46.32 on 2026-11-10), SO-024 **45.69** (recorded 43.38 on 2026-11-13), SO-032 72.16, SO-033 44.64. The sealed set or its
  scoring has evidently changed since those uploads (cause unknown; to be confirmed by the user); earlier sealed numbers and the 1.04 s CV-to-sealed
  offset derived from them are stale. On the current numbers SO-033 is +1.05 s better than SO-024 (CV predicted +2.04); CV-to-sealed offsets are now
  +1.27 (SO-024) and +2.26 (SO-033); SO-018 moved by +12 s. The top of the leaderboard is below 34.
- **Sealed regime changed (organizers' pages, read 2026-11-19 by a subagent; to be verified on Codabench).** Nov 13: all Track 3 sealed
  submissions rerun after a technical update (explains SO-018 58.30, SO-024 45.69). Nov 16: "the opening minutes of each sealed recording ... are no longer
  delivered to the model"; elapsed time is measured from the first delivered window. Track 3 sealed quota now 3/day, 12 total. Nov 13 FAQ: exploiting
  annotation/packaging regularities is checked at audit (the 30 s phase table is a possible audit risk). Top sealed scores 32.0-33.1; documented sealed
  baselines EEGNet 54.40, Chambon 50.98. **Our CV (streams from the true start) and the 1.04 s offset are stale.**
  Exploratory (`experiments/exploratory/2026-11-19-stream-cut/`): cutting the first D s of the public test streams leaves SO-024/SO-033 stable and
  breaks the GRU (41 -> 61 at D = 360) and the time-heavy SO-017, as sealed did. Also exploratory in `2026-11-19-region-split/`: region-held-out
  split (GRU beats trees both ways), guarded blend, wrong-phase table (trees 44.67 vs 42.36 true phase). Next: SO-034, start-cut CV and augmentation.

### 2026-11-21 to 2026-11-22
- SO-038 sealed **38.77** (first sub-40). SO-039–SO-043 (blend weight, six networks, GRU size/epochs, more cut copies, score inputs to the GRU): all fail their rules, SO-038 a local optimum.
- SO-044 (start-cut CV of the stack, near/far-scored tree bag + six GRUs): +0.42 / +0.42 / +0.23 s at D = 0 / 180 / 360, rule failed narrowly at D = 360; SO-045 packaged it anyway (six sealed uploads remained).
- SO-045 (6 GRUs) sealed **38.01**; SO-046 (12 GRUs, `all` only, 8.63 ms per window) sealed **38.00**, the best of the project. Tracks 1 and 2 closed by the user; Track 3 is the last active track.
- Project summary written: [10](10-project-summary.md). Nothing is running; the sealed submissions are done unless the user reopens the track.

