"""SO-014: package the SO-008 EEG + time model as a streaming Codabench submission.

SO-009 already contains the whole packaging pipeline (train, parity with SO-008, numpy
tree export, streaming-vs-batch equivalence, ZIP) and supports the time features
(``--feature-set eeg_time``). That code is frozen, so this script reuses it unchanged
and only sets the SO-014 defaults:

    --feature-set eeg_time
    --out      submissions/SO-014-eeg-time-train      (ZIP: submissions/SO-014-eeg-time-train.zip)
    --results  experiments/results/SO-014

The files SO-009's code writes into the results folder (named ``SO-009-eeg-time-<set>*``)
are renamed to ``SO-014-eeg-time-<set>*``. Their text still says "SO-009" and the
``SO-009-eeg-time-<set>`` tag, which is the frozen script's own label. Any other argument is
passed through, so the usual options (``--train-on all``, ``--check-recordings``, ``--out``,
``--results``, ``--allow-uncommitted``) work as in SO-009.

Usage (from 2026-competition, .venv active):
    python scripts/run.py so014 --test    # a few minutes; scratch output, never a result
    python scripts/run.py so014           # trained on the 500 train recordings; parity must be 55.1370
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so009_build_submission as so009  # noqa: E402

WORKSPACE = so009.WORKSPACE


def option(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


def main() -> None:
    argv = sys.argv[1:]
    train_on = option(argv, "--train-on") or "train"
    if "--feature-set" not in argv:
        argv += ["--feature-set", "eeg_time"]
    if option(argv, "--feature-set") != "eeg_time":
        raise SystemExit("SO-014 is the EEG + time package; use SO-009 for the EEG-only one")
    if "--results" not in argv:
        argv += ["--results", str(WORKSPACE / "experiments" / "results" / "SO-014")]
    if "--out" not in argv:
        argv += ["--out", str(WORKSPACE / "submissions" / f"SO-014-eeg-time-{train_on}")]
    results_arg = option(argv, "--results")
    assert results_arg is not None  # set above when it was not given
    results = Path(results_arg)
    sys.argv = [sys.argv[0]] + argv
    so009.main()

    old, new = f"SO-009-eeg-time-{train_on}", f"SO-014-eeg-time-{train_on}"
    for path in sorted(results.glob(f"{old}*")):
        target = path.with_name(path.name.replace(old, new, 1))
        path.replace(target)
        print(f"renamed {path.name} -> {target.name}", flush=True)


if __name__ == "__main__":
    main()
