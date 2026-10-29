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

1. **One numbered script per experiment.** A new experiment gets its own file in
   `scripts/`, named by its number: `so009_feature_ablation.py`. Copy
   `scripts/_template_experiment.py`. Run it by number with
   `python scripts\run.py so009`. Tooling that is not an experiment (`nb.py`,
   `crashsafe.py`, `provenance.py`, `record_provenance.py`, `run.py`) is not numbered.
2. **Frozen once reported.** A script that has produced a result in a record is
   not edited in place. A variant is a new numbered script (or a new flag whose
   default leaves the old behaviour unchanged).
3. **Numbered modules other scripts import are libraries.**
   `so005_explore_targets.py` (windows, targets, scoring), `so007_bootstrap_time_only.py`
   (`cluster_bootstrap`) and `so008_extract_features.py` (features) are imported by
   later experiments, as are `crashsafe.py` and `provenance.py`. A change to one
   must not alter any earlier reported number: re-run its quick check before and
   after (for example `python scripts\run.py so005 --out <scratch>` and compare the
   report with `experiments/results/SO-005/report.txt`).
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
| `scripts/_template_experiment.py` | the starting point for a new experiment script |
| `scripts/run.py` | `list`, `show soNNN`, and run an experiment by number |

Line endings are normalised before hashing (Windows git converts CRLF/LF), so a
hash match means the content is identical.

## Test mode: check a script before the real run

`python scripts\run.py soNNN --test` runs the experiment with tiny settings (meant
to take about a minute or two; if a test takes much longer, its test settings are too
big and the script should be changed), writes **only** to `C:\bch\tests\SO-NNN` (never to
`experiments/results`), and allows uncommitted scripts. It shows that the script runs
end to end on this machine; its numbers are not results. Use it:

- after pulling a new script onto another computer or after any change to a shared module;
- before launching a long run, so a crash does not cost 25 minutes.

How it is defined: new scripts built from `_template_experiment.py` carry their own
`--test` flag (the experiment decides what "tiny" means); for the older experiments the
launcher holds the tiny options in its registry (`test_args` in `run.py`). SO-000 and
SO-001 have no test mode (SO-000 is already a debug run).

**Who runs it:** the user runs the test (and the real run) manually, because the machine
is shared with other jobs and a second heavy process can overload it. Claude does not run
test or smoke runs: it checks scripts statically (compile, reading the code) and says what
to run and what to expect. A test-mode run is a check that the script works, never a result.

## The rename (2026-10-29)

At the user's request every experiment script now carries its number.

| Old name | New name |
|---|---|
| `explore_targets.py` | `so005_explore_targets.py` |
| `bootstrap_time_only.py` | `so007_bootstrap_time_only.py` |
| `extract_features.py` | `so008_extract_features.py` |
| `countdown_experiment.py` | `so008_countdown_experiment.py` |
| `run_so001.py` | `so001_run_eegnet.py` |
| `scripts/experiments/_template.py` | `scripts/_template_experiment.py` |

The rename touched only module-name references (about 90, in code and docs); no
logic changed. To confirm, SO-005, SO-007 and the SO-008 smoke run were re-run
under the new names and each reproduces its stored results exactly (0 differing
report lines, identical JSON), and the renamed SO-001 script ran through
`run.py so000` against its cached result.

**Consequence for old provenance.** The `provenance.json` files written before the
rename name the scripts as they were called at the commit they cite. They stay
valid as a record (they carry the hashes), but `record_provenance.py` finds a script
by its current name, so it can no longer re-verify those old claims; use
`git log --follow -- code/scripts/<new name>` to follow a file across the rename.

## Retroactive provenance (what is and is not proven)

`record_provenance.py` checks that the script on disk **now** equals the copy in
the commit you name. That shows the code version, not that a run happened before
a later edit, so the file says `retroactive: true` and carries a caveat. The
strongest evidence is a re-run that reproduces the stored result, which we did
for SO-005, SO-007 and the SO-008 smoke run.

| Experiment | Provenance file | Commit | Script name at that commit | Evidence |
|---|---|---|---|---|
| SO-001 | `experiments/results/SO-001/provenance.json` | `aa9c2f7` | `run_so001.py`, `nb.py`, `crashsafe.py` | scripts verified; launched after this commit, unchanged since |
| SO-005 | `experiments/results/SO-005/provenance.json` | `879062e` | `explore_targets.py` | re-run reproduces the stored results exactly (also after the rename); the original run used the `3556fe1` version, which differs only by a `bucket_s` argument |
| SO-007 | `experiments/results/SO-007/provenance.json` | `879062e` | `bootstrap_time_only.py`, `explore_targets.py` | scripts verified; re-run after the rename reproduces the stored report and JSON exactly |
| SO-008 smoke | `experiments/results/SO-008/smoke/provenance.json` | `a870d2f` | `countdown_experiment.py` + 3 modules | scripts verified; re-run after the rename reproduces the stored smoke results exactly |
| SO-008 full | `experiments/results/SO-008/provenance.json` | `a870d2f` | `countdown_experiment.py` + 3 modules | scripts verified against the commit; run launched by the user after the commit; not re-run (the smoke run is) |
| SO-000 | none | `b4ada7a` (training), `f5c3c92` (metrics read) | `run_so001.py` | the debug run used the first version of the script; approximate |
| SO-002/003/004/006 | none | n/a | n/a | built from the organizers' files and commands, not our scripts |

## Adding a new experiment: the checklist

1. Write `experiments/configs/SO-NNN.md` from the template (hypothesis, the single
   change, decision rule).
2. Copy `scripts/_template_experiment.py` to `scripts/soNNN_name.py`; edit it.
3. Check it with `python scripts\run.py soNNN --test` (see "Test mode" below).
4. `.\sync-code.ps1`, `git add -A`, `git commit`.
5. Run for real: `python scripts\run.py soNNN` (no flag). Check that `provenance.json`
   says all scripts match.
6. Copy small results to `experiments/results/SO-NNN/`, fill in the record, commit.
