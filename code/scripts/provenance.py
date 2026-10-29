"""Run provenance: which code and environment produced these results?

Why this exists. Our scripts live in ``2026-competition/scripts`` (so commands
work from that folder), but git tracks them through the mirror ``code/scripts``
(see ``sync-code.ps1``). A result is only reproducible if you can tell which
committed version of every script produced it. ``write_provenance`` records that
next to the results, and flags any script whose content differs from the copy
committed in the workspace repository (i.e. you forgot to sync or commit before
a real run).

Use it from an experiment script:

    from provenance import write_provenance, require_committed
    ...
    require_committed(args.allow_uncommitted)      # refuse a real run on unsaved code
    ...
    write_provenance(out_dir, extra={"features": features_path})

Hashes ignore line endings (CRLF vs LF), because Windows git converts them.

For results that already exist, ``record_provenance.py`` writes the same file
retroactively, after checking each script against the commit you claim.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent            # .../2026-competition/scripts
ORGANIZER_DIR = SCRIPTS_DIR.parent                       # .../2026-competition
WORKSPACE_DIR = ORGANIZER_DIR.parent                     # our git repository
MIRROR_PREFIX = "code/scripts/"                          # where git tracks SCRIPTS_DIR
PACKAGES = ("numpy", "scipy", "pandas", "scikit-learn", "torch", "lightning", "neuralbench",
            "benchopt", "exca", "mne", "braindecode")


def _git(args: list[str], cwd: Path, binary: bool = False):
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return out if binary else out.decode("utf-8", "replace").strip()


def normalized_sha256(data: bytes) -> str:
    """SHA-256 of ``data`` with CRLF line endings turned into LF."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def file_sha256(path: Path) -> str:
    return normalized_sha256(Path(path).read_bytes())


def committed_sha256(script: Path, commit: str = "HEAD") -> str | None:
    """Hash of the committed mirror copy of ``script`` at ``commit`` (None if absent)."""
    rel = Path(script).resolve().relative_to(SCRIPTS_DIR).as_posix()
    blob = _git(["show", f"{commit}:{MIRROR_PREFIX}{rel}"], WORKSPACE_DIR, binary=True)
    return normalized_sha256(blob) if isinstance(blob, bytes) else None


def project_modules() -> list[Path]:
    """Python files from the scripts folder that are loaded in this process."""
    found: dict[str, Path] = {}
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file:
            continue
        path = Path(file).resolve()
        if path.suffix == ".py" and SCRIPTS_DIR in path.parents:
            found[str(path)] = path
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if main_file and SCRIPTS_DIR in Path(main_file).resolve().parents:
        found[str(Path(main_file).resolve())] = Path(main_file).resolve()
    return sorted(found.values())


def script_report(scripts: list[Path], commit: str = "HEAD") -> list[dict]:
    rows = []
    for path in scripts:
        here = file_sha256(path)
        there = committed_sha256(path, commit)
        rows.append(dict(path=path.relative_to(SCRIPTS_DIR).as_posix(), sha256=here,
                         committed_sha256=there,
                         matches_commit=None if there is None else here == there))
    return rows


def require_committed(allow_uncommitted: bool = False) -> bool:
    """True if every loaded project script equals its committed copy.

    Prints a warning if not; raises SystemExit unless ``allow_uncommitted``.
    Call it before a real run so the results point at a clean commit.
    """
    bad = [r for r in script_report(project_modules()) if r["matches_commit"] is not True]
    if not bad:
        return True
    names = ", ".join(r["path"] for r in bad)
    message = (f"scripts differ from the committed copy (or are not committed): {names}. "
               "Run .\\sync-code.ps1 and commit before a real run, so results are reproducible.")
    if allow_uncommitted:
        print(f"WARNING: {message}", file=sys.stderr, flush=True)
        return False
    raise SystemExit(f"REFUSING TO RUN: {message}  (pass --allow-uncommitted to override)")


def package_versions() -> dict[str, str]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


def build_provenance(extra: dict | None = None, scripts: list[Path] | None = None) -> dict:
    report = script_report(scripts if scripts is not None else project_modules())
    dirty = _git(["status", "--porcelain", "--", "code"], WORKSPACE_DIR)
    extra_out = {}
    for key, value in (extra or {}).items():
        path = Path(str(value))
        if path.is_file():
            extra_out[key] = dict(path=str(path), sha256=file_sha256(path),
                                  bytes=path.stat().st_size)
        else:
            extra_out[key] = value
    return dict(
        schema=1,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        retroactive=False,
        command=[sys.executable, *sys.argv],
        cwd=str(Path.cwd()),
        python=platform.python_version(),
        platform=platform.platform(),
        packages=package_versions(),
        workspace_commit=_git(["rev-parse", "HEAD"], WORKSPACE_DIR),
        # Only the mirror folder code/ is checked here; the per-script flags below
        # are authoritative (they catch scripts that were never synced).
        mirror_has_uncommitted_changes=bool(dirty) if dirty is not None else None,
        organizer_commit=_git(["rev-parse", "HEAD"], ORGANIZER_DIR),
        scripts=report,
        all_scripts_match_commit=all(r["matches_commit"] is True for r in report),
        extra=extra_out,
    )


def write_provenance(out_dir: Path, extra: dict | None = None,
                     scripts: list[Path] | None = None, name: str = "provenance.json") -> dict:
    """Write ``provenance.json`` into ``out_dir`` and return its content."""
    record = build_provenance(extra, scripts)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text(json.dumps(record, indent=2), encoding="utf-8")
    state = "clean" if record["all_scripts_match_commit"] else "NOT matching the committed scripts"
    print(f"provenance: {out_dir / name} (workspace commit "
          f"{(record['workspace_commit'] or 'unknown')[:7]}, scripts {state})", flush=True)
    return record
