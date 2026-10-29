# 04 — Submission playbook

Source: `2026-competition/codabench/pages/participate.md` and `tracks/README.md`.
Windows-specific adaptations (no `zip`, no Conda) are marked **[Windows]**.
Nothing here has been run yet.

## What Codabench does

It unzips your upload read-only, loads the model, streams recordings through
`predict`, and scores. It never runs your training code. Nothing is installed at
evaluation time: `submission.py` may import only `torch` and the packages in the
organizer's `requirements.txt`. No downloading data, no writing to the
submission directory.

## ZIP contents (all at the ZIP root)

```text
my_submission.zip
├── submission.py   required: class Solver(CompetSolver), model, preprocessing
├── weights.pt      trained parameters (any name; read via meta["submission_dir"])
└── ...             optional non-Python files such as config.json
```

No extra folder level; no additional Python modules.

## Contract for Track 3

- `Solver.load_model(meta)` rebuilds the model, loads weights, moves it to
  `meta["device"]`, returns it in eval mode.
- `predict(X)`: `X` is `(B, C, T)` on the device (`B = 1`, `C = 4`, `T = 640`);
  return a float tensor `(B,)` of seconds. `meta["n_outputs"] = 1`.
- Optional `reset_state()`; model must survive `copy.deepcopy`.
- Output must be finite and in seconds; clip to [0, 600].

## Three ways to produce the ZIP

| Route | When | Notes |
|---|---|---|
| **A. Floor** — `submissions\SO-006-constant35\submission.py` (constant 35 s; replay 60.74) | first upload, to prove the platform works | no weights needed. **Do not use the organizers' `median_baseline.py` as shipped:** Codabench never runs `fit`, so it returns its default 0.0 s and scores ≈ 77.6 |
| **B. NeuralBench checkpoint** — wrap with `tracks/sleep_onset/submission_templates/neuralbench_eegnet_submission.py` | to submit the EEGNet start-kit model | needs the best checkpoint retained; accepts Lightning `best.ckpt`, exported state dict, or plain state dict |
| **C. Benchopt solver / own code** | custom models | the solver's `fit` + `save_model` write `tracks/sleep_onset/outputs/<name>/` for you |

**Retaining the checkpoint (route B).** NeuralBench deletes its temporary best
checkpoint on exit unless `delete_checkpoints_on_exit=False` is set in the run
configuration. The plain CLI does not expose this, so full training runs go
through a small Python run script (see [05](05-next-session-runbook.md), step 8).
Copy the checkpoint, resolved config, metrics, and environment report into the
experiment record before relying on it.

If you change the architecture or preprocessing, the template wrapper no longer
matches: adapt `submission.py` so inference reproduces training exactly.

## Packaging **[Windows]**

`zip -j` is not available. Python's own zipfile module stores files flat:

```powershell
cd path\to\my_submission          # folder containing submission.py + weights.pt
python -m zipfile -c ..\my_submission.zip submission.py weights.pt
python -m zipfile -l ..\my_submission.zip    # confirm both are at the root
```

If you build the ZIP from a Benchopt output folder, zip the *contents* of
`tracks\sleep_onset\outputs\<name>\`, not the folder itself.

## Local checks before uploading

From `2026-competition`, with `.venv` active. **[Windows]** First run
`. .\scripts\env.ps1`, which sets two variables:

- `PYTHONPATH` = the repo root — `tracks\sleep_onset\benchmark_utils` is a
  symlink that Windows Git checked out as a plain text file, so without this
  `objective.py` fails with `No module named 'benchmark_utils'`. (Verified on the
  floor submission: the Simulated check then passes and writes a parquet under
  `tracks\sleep_onset\outputs\`.)
- `BENCHOPT_DATA_HOME` = `C:\bch` — needed for
  anything touching real data, because the default cache path exceeds Windows'
  260-character limit and `benchopt prepare` fails with `WinError 3`.

```powershell
# 1. zero-download contract check on simulated data
benchopt run tracks\sleep_onset --config tracks\sleep_onset\starter.yml --no-plot

# 2. full train -> export -> reload -> ZIP path on synthetic data
python tools\debug_submission.py --track sleep_onset --skip-install

# 3. check one specific submission folder against the contract
$env:COMPET_SUBMISSION_DIR = "$PWD\my_submission"
benchopt run tracks\sleep_onset -d Simulated -s "$PWD\my_submission\submission.py"
```

`--skip-install` is intentional **[Windows]**: Track 1 found that Benchopt 1.10's
`install` command requires an active Conda environment, while this project uses
uv; the packages are already in `.venv`. (Inherited from Track 1; verify on
first use.)

`Simulated` uses small dimensions, so a fixed-size trained model will not fit
it. For a real checkpoint use the optional local replay with the real data:

```powershell
benchopt prepare tracks\sleep_onset -d Interaxon2026Muse
$env:COMPET_SUBMISSION_DIR = "$PWD\my_submission"
benchopt run tracks\sleep_onset -d Interaxon2026Muse -s "$PWD\my_submission\submission.py"
```

## Common errors

- `submission.py` / weights inside an extra directory in the ZIP.
- `class Solver` missing or renamed; weights filename mismatch.
- Importing a package not in the worker image.
- Wrong device, wrong output shape/unit, non-finite outputs.
- Downloading data or writing into the read-only folder during inference.
- Hidden state not cleared in `reset_state()` / not deep-copyable.

In warm-up, read the **first** error in the Codabench log; later messages (for
example a missing `results.parquet`) are consequences. Sealed logs are hidden —
reproduce locally.

## Upload checklist

- [ ] Registered and approved for Track 3 on Codabench.
- [ ] `submission.py` + weights at the ZIP root (`python -m zipfile -l`).
- [ ] Local contract check passes; real-data replay score looks sane.
- [ ] Model on `meta["device"]`, eval mode, finite outputs, `reset_state()` works.
- [ ] Submission size well under the 15 GB profile storage (shared across tracks).
- [ ] Experiment record updated with the checkpoint used.
- [ ] After upload: wait for **Finished** (queue is shared across tracks).

## Reproducibility audit and disclosures

The final method description must declare: all external corpora used (NSRR,
Sleep-EDF, others), pretrained models and where their weights came from
(Hugging Face models not in `tools/staged_hf_models.txt` download during
evaluation and count against the one-hour limit — prefer shipping weights),
compute used, and code. Check the competition `terms.md` and the prizes page
for eligibility and audit requirements before the sealed phase; I have not read
them yet.

## Phases and limits

Dates and per-phase submission quotas are on the Codabench **Phases** tab and in
`codabench/pages/timeline.md` / `terms.md` — not yet recorded here. Fill them in
when read.
