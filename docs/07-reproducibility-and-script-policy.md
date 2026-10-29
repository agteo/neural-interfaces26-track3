# 07 — Reproducibility and the script policy

How we make sure that a number in a record can be traced to the exact code that
produced it, and how new experiments are added without disturbing old ones.

## The problem this solves

Our scripts live in `2026-competition/scripts` (so commands work from that
folder), but git tracks them through the mirror `code/scripts` (see
`sync-code.ps1`). Before this policy a result named its command and the
organizer's commit, but not which version of *our* scripts produced it, and some
scripts were edited after experiments had used them. Git history kept every
version, but nothing connected a result to one.

## The rules

1. **One script per experiment.** A new experiment gets its own file in
   `scripts/experiments/`, named by its id (`so009_feature_ablation.py`). Copy
   `scripts/experiments/_template.py`.
2. **Frozen once reported.** A script that has produced a result in a record is
   not edited in place. A variant is a new script (or a new flag whose default
   leaves the old behaviour unchanged).
3. **Shared modules are libraries.** `explore_targets.py`, `extract_features.py`,
   `bootstrap_time_only.py`, `crashsafe.py`, `provenance.py` live in `scripts/`
   and are imported. A change to one must not alter any earlier reported number:
   re-run its quick check before and after (for example,
   `python scripts\explore_targets.py --out <scratch>` and compare the report with
   `experiments/results/SO-005/report.txt`; SO-005 reproduces exactly today).
4. **Commit before a real run.** Run `.\sync-code.ps1`, then
   `git add -A; git commit`, then the experiment. Scripts built from the
   template call `require_committed()` and **refuse to run** if any script they
   use differs from the committed copy; `--allow-uncommitted` is for test runs
   only and the warning is recorded.
5. **Provenance beside the results.** Every real run writes `provenance.json`
   into its results folder: workspace commit, a hash of every script that was
   loaded and whether it equals the committed copy, the command line, package
   versions, the organizer commit, and hashes of named input files (for example
   the feature cache). Records name that commit.

## The tools

| File | Purpose |
|---|---|
| `scripts/provenance.py` | `require_committed()` before a run, `write_provenance(out_dir, extra=...)` after |
| `scripts/record_provenance.py` | writes `provenance.json` for results that already exist, **after verifying each named script against the commit you claim** |
| `scripts/experiments/_template.py` | the starting point for a new experiment script |

Line endings are normalised before hashing (Windows git converts CRLF/LF), so a
hash match means the content is identical.

## Retroactive provenance (what is and is not proven)

`record_provenance.py` checks that the script on disk **now** equals the copy in
the commit you name. That shows the code version, not that a run happened before
a later edit, so the file says `retroactive: true` and carries a caveat. The
strongest evidence is a re-run that reproduces the stored result, which we did
for SO-005 (0 differing report lines, identical constant sweep).

| Experiment | Provenance file | Commit | Evidence |
|---|---|---|---|
| SO-001 | `experiments/results/SO-001/provenance.json` | `aa9c2f7` | scripts verified; launched after this commit, unchanged since |
| SO-005 | `experiments/results/SO-005/provenance.json` | `879062e` | re-run reproduces the stored results exactly; the original run used the `3556fe1` version, which differs only by a `bucket_s` argument |
| SO-007 | `experiments/results/SO-007/provenance.json` | `879062e` | scripts verified; not re-run |
| SO-008 smoke | `experiments/results/SO-008/smoke/provenance.json` | `a870d2f` | scripts verified |
| SO-008 full | after the run | `a870d2f` | see below |
| SO-000 | none | `b4ada7a` (training), `f5c3c92` (metrics read) | the debug run used the first version of `run_so001.py`; approximate |
| SO-002/003/004/006 | none | n/a | built from the organizers' files and commands, not our scripts |

## SO-008 (full run) provenance

`countdown_experiment.py` is frozen at commit `a870d2f` (the run in progress uses
that version: it was last modified before that commit and before the run started).
When it finishes, attach provenance:

```powershell
cd C:\Users\alext\Documents\BCI\neural-interfaces26-track3\2026-competition
python scripts\record_provenance.py --out ..\experiments\results\SO-008 --commit a870d2f `
  --script countdown_experiment.py --script explore_targets.py `
  --script bootstrap_time_only.py --script extract_features.py `
  --note "Full run (5 folds x 3 repeats, 5000 bootstrap draws) launched by the user"
```

## Adding a new experiment: the checklist

1. Write `experiments/configs/SO-NNN.md` from the template (hypothesis, the single
   change, decision rule).
2. Copy `_template.py` to `scripts/experiments/soNNN_name.py`; edit it.
3. Test with `--allow-uncommitted --out <scratch folder>`.
4. `.\sync-code.ps1`, `git add -A`, `git commit`.
5. Run for real (no flag). Check that `provenance.json` says all scripts match.
6. Copy small results to `experiments/results/SO-NNN/`, fill in the record, commit.
