"""Run or inspect experiments by number.

    python scripts/run.py list                    # every experiment: number, status, script
    python scripts/run.py show so008              # what it is, command, record, results
    python scripts/run.py so008 [script options]  # run it (extra options go to the script)

Accepted forms of a number: ``so008``, ``SO-008``, ``008``, ``8``.

Every experiment script is named by its number: ``scripts/soNNN_name.py``
(for example ``so008_countdown_experiment.py``). The registry below only adds
titles, default options (SO-000 is SO-001's script with ``--debug``) and
prerequisites; any other ``soNNN_*.py`` in ``scripts/`` is discovered
automatically. Each experiment's record is ``experiments/configs/SO-NNN.md``.
Tooling that is not an experiment (``nb.py``, ``crashsafe.py``, ``provenance.py``,
``record_provenance.py``, ``run.py``, ``check_environment.py``) is not numbered.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
WORKSPACE = SCRIPTS.parents[1]
CONFIGS = WORKSPACE / "experiments" / "configs"
RESULTS = WORKSPACE / "experiments" / "results"

# Titles, default options and prerequisites for the experiments so far.
REGISTRY: dict[int, dict] = {
    0: dict(title="EEGNet --debug smoke run", script="so001_run_eegnet.py", args=["--debug"]),
    1: dict(title="EEGNet full run, seed 33 (keeps checkpoint)", script="so001_run_eegnet.py", args=[]),
    5: dict(title="Targets, metric weights, constant baselines (no EEG)", script="so005_explore_targets.py"),
    7: dict(title="Paired bootstrap: time-only vs best constant", script="so007_bootstrap_time_only.py"),
    8: dict(title="Countdown predictor on causal EEG band-power features",
            script="so008_countdown_experiment.py", prereq="so008_extract_features.py"),
}
# Experiments that are not our scripts (organizer commands / packaging).
MANUAL = {
    2: "organizer median_baseline.py ZIP (returns 0.0 s as shipped; do not upload)",
    3: "Benchopt Torch-Linear: benchopt run tracks\\sleep_onset --config tracks\\sleep_onset\\training.yml",
    4: "SO-001 checkpoint packaged with the organizer EEGNet template + Benchopt replay",
    6: "constant 35 s submission: submissions\\SO-006-constant35.zip + Benchopt replay",
}


def parse_id(text: str) -> int | None:
    match = re.fullmatch(r"(?i)(?:so)?-?0*(\d+)", text.strip())
    return int(match.group(1)) if match else None


def discovered() -> dict[int, dict]:
    found = {}
    for path in sorted(SCRIPTS.glob("so[0-9]*_*.py")):
        match = re.match(r"so0*(\d+)_", path.name)
        if match:
            found.setdefault(int(match.group(1)), dict(
                title=path.stem.split("_", 1)[1].replace("_", " "),
                script=path.name, args=[]))
    return found


def registry() -> dict[int, dict]:
    return {**discovered(), **REGISTRY}  # the registry's titles/options win


def status_of(number: int) -> str:
    record = CONFIGS / f"SO-{number:03d}.md"
    if not record.exists():
        return "no record"
    for line in record.read_text(encoding="utf-8").splitlines():
        if line.startswith("**Status:**"):
            return line.removeprefix("**Status:**").strip()[:60]
    return "?"


def describe(number: int) -> str:
    reg = registry()
    label = f"SO-{number:03d}"
    lines = [label]
    if number in reg:
        item = reg[number]
        cmd = " ".join(["python", f"scripts\\{item['script'].replace('/', chr(92))}", *item.get("args", [])])
        lines.append(f"  what    : {item['title']}")
        lines.append(f"  run     : python scripts\\run.py so{number:03d}   (= {cmd})")
        if item.get("prereq"):
            lines.append(f"  first   : python scripts\\{item['prereq']}   (once; builds the feature cache)")
    elif number in MANUAL:
        lines.append(f"  what    : {MANUAL[number]}")
        lines.append("  run     : not a script (see the record)")
    else:
        lines.append("  unknown experiment number")
    lines.append(f"  status  : {status_of(number)}")
    lines.append(f"  record  : experiments\\configs\\{label}.md")
    lines.append(f"  results : experiments\\results\\{label}\\" + ("" if (RESULTS / label).exists() else "   (none yet)"))
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if argv[0] == "list":
        reg = registry()
        numbers = sorted(set(reg) | set(MANUAL) | {int(p.stem.split("-")[1])
                                                   for p in CONFIGS.glob("SO-[0-9]*.md")})
        print(f"{'id':7s} {'script':36s} status")
        for n in numbers:
            script = reg[n]["script"] if n in reg else "(not a script)"
            print(f"SO-{n:03d}  {script:36s} {status_of(n)}")
        return 0
    if argv[0] == "show" and len(argv) == 2:
        shown = parse_id(argv[1])
        if shown is not None:
            print(describe(shown))
            return 0
    number = parse_id(argv[0])
    if number is None:
        print(f"Unknown command or experiment number: {argv[0]!r}. Try: list, show so008, so008")
        return 2
    reg = registry()
    if number not in reg:
        print(describe(number))
        return 2
    item = reg[number]
    command = [sys.executable, str(SCRIPTS / item["script"]), *item.get("args", []), *argv[1:]]
    print(f"SO-{number:03d}: {' '.join(command)}", flush=True)
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
