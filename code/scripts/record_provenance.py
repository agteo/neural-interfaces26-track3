"""Attach provenance to results that already exist (retroactively).

For experiments run before ``provenance.py`` existed, or by a script that does
not call it. You state which commit of the workspace repository the scripts came
from; the tool CHECKS each named script against that commit and records the
outcome, so the claim is verified rather than trusted. What it can and cannot
show is written into the file:

  * ``verified`` per script: the script on disk right now equals the copy in
    ``--commit``. This does not prove the run happened before any later edit;
    that is why ``retroactive`` is true and a ``note`` is stored.

Example (the SO-008 results, produced by the script as committed in a870d2f):

    python scripts/record_provenance.py --out ../experiments/results/SO-008 \\
        --commit a870d2f --script so008_countdown_experiment.py --script so005_explore_targets.py \\
        --script so007_bootstrap_time_only.py --script so008_extract_features.py \\
        --note "full run launched by the user"

It writes ``<out>/provenance.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from provenance import (ORGANIZER_DIR, SCRIPTS_DIR, WORKSPACE_DIR, _git, committed_sha256,
                        file_sha256, package_versions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    parser.add_argument("--commit", required=True, help="workspace commit the scripts came from")
    parser.add_argument("--script", action="append", required=True,
                        help="script path relative to the scripts folder (repeatable)")
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    commit_full = _git(["rev-parse", args.commit], WORKSPACE_DIR)
    if commit_full is None:
        raise SystemExit(f"unknown commit {args.commit}")
    rows = []
    for rel in args.script:
        path = (SCRIPTS_DIR / rel).resolve()
        if not path.is_file():
            raise SystemExit(f"{rel}: not found under {SCRIPTS_DIR}")
        here, there = file_sha256(path), committed_sha256(path, commit_full)
        rows.append(dict(path=rel, sha256_on_disk_now=here, sha256_at_commit=there,
                         verified=there is not None and here == there))
    record = dict(
        schema=1, retroactive=True,
        recorded_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        claimed_workspace_commit=commit_full,
        organizer_commit_now=_git(["rev-parse", "HEAD"], ORGANIZER_DIR),
        packages_now=package_versions(),
        scripts=rows,
        all_verified=all(r["verified"] for r in rows),
        note=args.note,
        caveat="verified = the script on disk now equals the copy in the claimed commit; "
               "this shows the code version, not when the run happened.",
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    for row in rows:
        print(f"  {'OK ' if row['verified'] else 'MISMATCH'} {row['path']}")
    print(f"wrote {args.out / 'provenance.json'} (commit {commit_full[:7]}, "
          f"all verified: {record['all_verified']})")
    if not record["all_verified"]:
        raise SystemExit("some scripts do not match the claimed commit; see provenance.json")


if __name__ == "__main__":
    main()
