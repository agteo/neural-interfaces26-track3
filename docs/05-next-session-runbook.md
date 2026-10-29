# 05 — Next-session runbook

Follow top to bottom. Tick boxes as you go and copy anything surprising into
the session log in [00](00-progress-and-index.md).

## Tonight — before shutting down

- [ ] Let `--prepare` run to completion. Do not interrupt it again. (If you must
      stop it, re-running is expected to be safe — see
      [01](01-environment-and-windows-notes.md).)
- [ ] When it returns to the prompt with no error, note the time it took and
      the size of what it wrote:
      ```powershell
      Get-ChildItem C:\Users\alext\Documents\BCI\cache -Recurse -Depth 2 | Select-Object -First 20 FullName
      ```
- [ ] If it printed an error instead, copy the **first** error line into the log
      and stop; do not retry blindly.
- [ ] Shut down.

## Tomorrow — 1. Start clean

Open a **new** PowerShell window (so no other track's venv is active):

```powershell
cd C:\Users\alext\Documents\BCI\neural-interfaces26-track3\2026-competition
.\.venv\Scripts\Activate.ps1
python scripts\check_environment.py --require-cuda
```

Expect: Python 3.12.x, torch 2.14.1+cu126, `cuda True`, the RTX 4060 Ti, package
versions printed, and `neuralbench.main imports OK`. If not, go to the
troubleshooting table in [01](01-environment-and-windows-notes.md).

## 2. Check the machine is free

```powershell
nvidia-smi
Get-CimInstance Win32_OperatingSystem | Select-Object @{n='FreeRAM_GB';e={[math]::Round($_.FreePhysicalMemory/1MB,1)}}
```

If a Track 1 experiment is using most of the GPU or RAM, wait for it or run
Track 3 jobs later. Note which Track 1 job (if any) was running in the log.

## 3. Confirm prepare is complete (cheap re-run)

```powershell
python scripts\nb.py eeg _sleep_onset_stream --prepare
```

If it finished last night this should be quick (cached). Warning to watch for:
the DataLoader line must now say **2** workers, not 10.

## 4. SO-000 — the debug smoke run (this is the pending step)

```powershell
python scripts\nb.py eeg _sleep_onset_stream -m eegnet --debug
```

What it is: 2 epochs on a subset, one seed. It checks that data → model →
metric → results all work on this machine. **The score is meaningless**; you
only want it to finish.

Watch for and write down:

- total time, and any warnings or errors (first error line wins);
- peak GPU memory (`nvidia-smi` in another window) and RAM;
- whether `test/wbmae_stream_mean` is printed;
- where results were saved (under `C:\Users\alext\Documents\BCI\results`).

Then fill in [`experiments/configs/SO-000.md`](../experiments/configs/SO-000.md)
and change its status in [00](00-progress-and-index.md).

If it fails or is very slow to start, do **not** edit NeuralBench. Paste the
traceback to Claude: the likely fix is a small run script that sets
`data.num_workers = 0` (as Track 1's `run_nb001.py` does).

## 5. Learn the data before training anything (≈ 30 min, no GPU)

Look at `2026-competition\tracks\sleep_onset\README.md`, `objective.py`, and
`datasets\interaxon2026muse.py`. Then ask Claude to write a short exploration
script that reports the distribution of `n2_onset`, stream lengths, and window
counts per bin. This is Phase A, step 3 of [03](03-research-roadmap.md).

## 6. Contract check with Benchopt (no data, quick)

```powershell
benchopt run tracks\sleep_onset --config tracks\sleep_onset\starter.yml --no-plot
python tools\debug_submission.py --track sleep_onset --skip-install
```

Expect an uploadable synthetic ZIP. Scores have no meaning. If `benchopt` or
`debug_submission.py` complains about Conda or installs, tell Claude the exact
message.

## 7. Prove the upload path with the floor (SO-006)

Only if your Codabench registration for Track 3 is approved. Follow route A in
[04](04-submission-playbook.md): upload `submissions\SO-006-constant35.zip`
(select **Warm-up Phase (update 1)**) and wait for **Finished**. Expected score
60.74 (the local replay). Do not use `median_baseline.py` as shipped: it returns
0.0 s and scores ≈ 77.6. Record the
score and the date in the log. This catches platform problems before you have
anything valuable to upload.

## 8. SO-001 — full EEGNet run (after SO-000 works)

The plain CLI cannot retain the checkpoint, so use `scripts\so001_run_eegnet.py`
(modelled on Track 1's `run_nb001.py`). It builds the `eegnet` config for
`_sleep_onset_stream` and keeps only seed 33 (the full preset expands 33/34/35),
sets `delete_checkpoints_on_exit = False`, `wandb_config = None`,
`data.num_workers = 0`, runs in-process, writes `resolved-config.yaml` to
`results\SO-001\<timestamp>\`, and copies the newest checkpoint of the run there
as `best.ckpt`.

```powershell
python scripts\so001_run_eegnet.py --debug     # first: 2 epochs, checks the script itself
python scripts\so001_run_eegnet.py             # then the full seed-33 run
```

Config building was dry-checked (1 config in debug, 3 seeds in full → seed 33
selected); the training run itself has **not** been executed yet. If the
checkpoint is not found at the end, the script says so — look for `*.ckpt` under
`BCI\results` by modification time.

Before launching make sure no heavy Track 1 job is running, and expect up to
40 epochs (early stopping patience 7). Record time, memory, and
`test/wbmae_stream_mean` in [SO-001](../experiments/configs/SO-001.md). The
organizer's reference is ≈ 60.6 s: within a few seconds is a successful
reproduction.

## 9. SO-008 — the countdown predictor (done 2026-10-29; kept for re-running)

Completed: see [SO-008](../experiments/configs/SO-008.md). Re-run by number
(`python scripts\run.py so008`) or directly. From `2026-competition` with
`(.venv)` active:

```powershell
python scripts\so008_extract_features.py        # only if C:\bch\features\muse_bandpower_v1.npz is missing (36 s)
python scripts\so008_countdown_experiment.py    # 5 folds x 3 repeats, 5000 bootstrap draws; roughly 15-25 min
```

It uses the CPU only (no GPU), so it competes with a Track 1 job for CPU time:
check Task Manager first. It is **not** covered by crash-safe resume (it is not a
NeuralBench run), but it is short and restarts cleanly. Outputs:
`experiments\results\SO-008\{report.txt, summary.json, countdown.png}`.
Then read `report.txt`, replace the preliminary table in
[SO-008](../experiments/configs/SO-008.md) and
[explained/004](explained/004-countdown-predictor.md), and tell me. Re-draw the
figure alone with `python scripts\so008_countdown_experiment.py --figure-only`.

## If the computer freezes or you have to force a shutdown

Re-run the **identical command**; training continues from the last completed
epoch (at most one epoch is lost). Details, checklist and limits:
[06 — Crash recovery](06-crash-recovery.md). Exception: the organizer's
`benchopt run ... training.yml` (Torch-Linear) is not resumable and starts over.

## Rules of thumb

- Always run from `2026-competition` with `(.venv)` showing in the prompt.
- Always use `python scripts\nb.py ...`, never bare `neuralbench`.
- One change per experiment; write the record **before** launching it.
- If something fails, copy the first error line, not the last.
- Do not tune against the public warm-up test score.
