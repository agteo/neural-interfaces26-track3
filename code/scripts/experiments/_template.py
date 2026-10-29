"""SO-NNN: <one-line question this experiment answers>.

Copy this file to ``soNNN_short_name.py`` (NNN = the experiment id, e.g.
``so009_feature_ablation.py``) and edit the copy. Never edit a script that has
already produced a reported result: make a new one. Shared code (data loading,
the metric, features, bootstrap) lives in the parent folder as ordinary modules
and is imported, not copied.

Write the experiment record (``experiments/configs/SO-NNN.md``) BEFORE the real
run: question, hypothesis, the single change, and the decision rule.

Workflow
  1. edit this file, run a quick check with ``--allow-uncommitted --out <scratch>``;
  2. ``.\\sync-code.ps1`` then ``git add -A; git commit`` so the scripts are saved;
  3. run for real (no flag): the script refuses to run if any script it uses
     differs from the committed copy, and writes ``provenance.json`` with the
     commit, script hashes, arguments and package versions next to the results.

Usage (from 2026-competition, .venv active):
    python scripts/experiments/_template.py --allow-uncommitted --out <scratch folder>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Shared modules live one folder up (scripts/).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from explore_targets import Scorer, build_windows, default_data_dir, load_sessions  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402

EXPERIMENT_ID = "SO-NNN"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[3] / "experiments" / "results"
                        / EXPERIMENT_ID)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true",
                        help="run even if scripts differ from the committed copy (test runs only)")
    args = parser.parse_args()

    # 1. Refuse to produce reportable results from unsaved code.
    require_committed(args.allow_uncommitted)

    # 2. The experiment itself.
    sessions = load_sessions(args.data)
    win = build_windows(sessions)
    scorer = Scorer(win, len(sessions))
    print(f"{EXPERIMENT_ID}: {len(sessions)} recordings, {len(win['y'])} windows, "
          f"{len(scorer.coef)} window weights")

    # 3. Results (report.txt, summary.json, figures ...) go to args.out ...
    args.out.mkdir(parents=True, exist_ok=True)

    # 4. ... and so does the provenance, written last.
    write_provenance(args.out, extra={"seed": args.seed})


if __name__ == "__main__":
    main()
