"""SO-018: the SO-017 streaming package, retrained on all 540 recordings.

SO-017 already contains the whole packaging pipeline (train, numpy tree export, streaming
equivalence, speed, ZIP) and supports ``--train-on all``. That code is frozen, so this script
reuses it unchanged and only sets the SO-018 defaults:

    --train-on all
    --out      submissions/SO-018-eeg-time-extra-all      (ZIP: submissions/SO-018-eeg-time-extra-all.zip)
    --results  experiments/results/SO-018

The files SO-017's code writes into the results folder (named ``SO-017-eeg-time-extra-all*``) are
renamed to ``SO-018-eeg-time-extra-all*``. Their text still says "SO-017" and the
``SO-017-eeg-time-extra-all`` tag, which is the frozen script's own label. With all 540
recordings in training, the "offline W-bMAE on the test recordings" printed in step 2 is
in-sample (the 40 public test recordings are inside the training data) and its comparison with
SO-014 is meaningless; it is only the number the Benchopt replay must equal. Other arguments are
passed through (``--check-recordings``, ``--seed``, ``--allow-uncommitted``, ``--test``).

Usage (from 2026-competition, .venv active):
    python scripts/run.py so018 --test    # a few minutes; scratch output (C:\\bch\\tests\\SO-017), never a result
    python scripts/run.py so018           # trained on all 540 recordings
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so017_build_submission as so017  # noqa: E402

WORKSPACE = so017.WORKSPACE


def option(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


def main() -> None:
    argv = sys.argv[1:]
    if "--train-on" not in argv:
        argv += ["--train-on", "all"]
    if option(argv, "--train-on") != "all":
        raise SystemExit("SO-018 is the all-recordings package; use SO-017 for the train-only one")
    if "--results" not in argv:
        argv += ["--results", str(WORKSPACE / "experiments" / "results" / "SO-018")]
    if "--out" not in argv:
        argv += ["--out", str(WORKSPACE / "submissions" / "SO-018-eeg-time-extra-all")]
    results_arg = option(argv, "--results")
    assert results_arg is not None  # set above when it was not given
    results = Path(results_arg)
    sys.argv = [sys.argv[0]] + argv
    so017.main()

    if "--test" in argv:  # SO-017's test mode writes to its own scratch folder; nothing to rename
        return
    old, new = "SO-017-eeg-time-extra-all", "SO-018-eeg-time-extra-all"
    for path in sorted(results.glob(f"{old}*")):
        target = path.with_name(path.name.replace(old, new, 1))
        path.replace(target)
        print(f"renamed {path.name} -> {target.name}", flush=True)


if __name__ == "__main__":
    main()
