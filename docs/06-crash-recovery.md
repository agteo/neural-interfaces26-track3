# 06 — Crash recovery: continuing after a freeze or forced shutdown

If the computer freezes and you have to power it off (or a run dies for any
other reason), **run the exact same command again**. This page explains what
survives, what does not, and how to check.

## Quick rules

1. Re-run the **identical command** (same flags, same seed, same `--debug`).
   The experiment folder is keyed by a hash of the full configuration; a
   different configuration starts a new run and cannot pick up stale files.
2. Use `python scripts\nb.py ...` or `python scripts\so001_run_eegnet.py ...`. Both
   install the resume layer (`scripts\crashsafe.py`). Bare `neuralbench` does
   not (and does not work on Windows anyway).
3. Look at `run.log` in the record folder (`BCI\results\SO-001\<timestamp>\`)
   to see how far the previous attempt got. Each re-run appends to the same
   record folder and the same log.
4. After a reboot, open a new terminal and redo the usual start: `cd
   2026-competition`, `.\.venv\Scripts\Activate.ps1`, and `. .\scripts\env.ps1`
   if you will use `benchopt`.

## What is saved, and when

| Stage | Crash-safe? | What happens on re-run |
|---|---|---|
| `--download` | yes | re-running is documented as safe |
| `--prepare` / `benchopt prepare` | yes (verified by interrupting it once) | cached items are skipped; the rest are recomputed |
| NeuralBench training (`nb.py`, `so001_run_eegnet.py`) | **yes, via `crashsafe.py`** | continues from the last **completed epoch** |
| NeuralBench test phase | partly | if the run died after the last epoch, resume skips training and re-tests (**not tested**) |
| `benchopt run` with the organizer's solvers (e.g. `Torch-Linear`) | **no** | starts over; the organizer's solver has no checkpointing (30 epochs ≈ 30 min) |
| Our own future solvers | must be built to be | see "Rule for our own solvers" below |
| Our cross-validation scripts (SO-015 onward, via `cv_scores` in `so015_feature_ablation.py`) | **yes, per fold** | re-run the identical command; folds already saved in `C:\bch\resume\<fingerprint>\` are skipped, at most one fold (all variants, about 10 min for SO-015) is lost. The folder is deleted when the report is written |
| SO-008 to SO-014, SO-016 to SO-018 | no | these ran without a resume cache (SO-016 took 6,379 s); a re-run starts over |

### How the NeuralBench resume works

Stock NeuralBench saves only `best.ckpt` (weights only, written when the
validation metric improves): no optimizer, epoch counter or early-stopping
state, so a killed run could not truly continue. `crashsafe.py` patches the
running process (the installed package is untouched):

- after every training epoch it writes the **full** Lightning state to
  `<experiment folder>\resume\slot-0.ckpt` / `slot-1.ckpt` (alternating), via a
  temp file and an atomic rename, so a kill during the write cannot corrupt the
  previous good slot;
- on start, `fit` loads the newest slot that `torch` can open and continues
  (epoch counter, optimizer, early-stopping patience and best-checkpoint
  pointer are restored);
- when a run completes normally the `resume` folder is deleted, so a later
  `--force` run cannot resume a finished state;
- status: a killed run has **no** `job.pkl`, so NeuralBench sees it as "not
  submitted" and simply runs again (it is not stuck as "running").

At most one epoch of work is lost (the one in progress).

### Verified (2026-10-29, debug runs with `os._exit(137)` after epoch 0)

- the process died with exit code 137, leaving `config.yaml` and
  `resume\slot-0.ckpt` and no `job.pkl`;
- the identical command resumed (`RESUMING training ... Restored all states
  from the checkpoint`), trained only the remaining epoch, ran the test phase,
  wrote `metrics.json` and `best.ckpt`, reused the same record folder and
  cleared `resume\`;
- test hook: `$env:SO_CRASH_AFTER_EPOCH = "1"` makes a run die like that. Use
  it with `--debug` only, and unset it afterwards (`Remove-Item Env:SO_CRASH_AFTER_EPOCH`).

### Not verified

- A kill in the middle of an epoch or a checkpoint write (designed for; not
  exercised). An unreadable newest slot is skipped in favour of the older one.
- A kill during the test phase, and any resume of a long full-size run.
- Bit-for-bit reproducibility: random-number and shuffle state are not
  restored, so a resumed run is statistically equivalent, not identical to an
  uninterrupted one. Record that a run was resumed (the `run.log` shows it).

## After a freeze: checklist

1. Reboot, open a fresh terminal, activate `.venv`.
2. `nvidia-smi` — confirm the GPU is free and no zombie `python` processes
   hold it (`Get-Process python`). Stop leftovers from this track only.
3. Optional look at the last log lines:
   `Get-Content BCI\results\SO-001\<newest>\run.log -Tail 20`.
4. Re-run the same command. Look for `Resuming an interrupted run` and
   `RESUMING training from ...resume\slot-N.ckpt`.
5. If the log says `Starting a fresh run` although you expected a resume, the
   configuration changed (different seed/flag) or no epoch had completed yet.

## If it will not resume

- Unreadable/corrupt slots are ignored with a warning. If both are bad the run
  starts fresh; nothing is lost beyond the lost progress.
- To discard a stuck state on purpose, delete only that experiment's
  `resume` folder inside `BCI\results\neuralbench.main.Experiment.run,1\<...>`.
- Never delete the Track 1/2 folders that share `BCI\results`.

## Rule for our own solvers (Benchopt route)

The organizer's `Torch-Linear` loop has no checkpointing. When we write our own
solver (copied from a baseline and renamed), its `fit` should:

1. write `state.pt` (model, optimizer, epoch, RNG) to a temp file and
   `os.replace` it every epoch, into a folder derived from the run's
   configuration;
2. at the start of `fit`, load that file if present and continue from the next
   epoch;
3. log one line per epoch (with `tqdm` and to a file), and delete the state when
   training completes.

Do not edit the organizer's solver files.
