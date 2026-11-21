"""Run or inspect experiments by number.

    python scripts/run.py list                    # every experiment: number, status, script
    python scripts/run.py show so008              # what it is, command, record, results
    python scripts/run.py so008 [script options]  # run it (extra options go to the script)
    python scripts/run.py so008 --test            # quick check first: tiny settings, scratch output

``--test`` runs the experiment with small settings (a minute or a few) and writes
only to ``<BENCHOPT_DATA_HOME or C:\\bch>\\tests\\SO-NNN``, never to
``experiments/results``; it also allows uncommitted scripts. It shows that the
script runs end to end on this machine before you start the real run.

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

import os
import re
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
WORKSPACE = SCRIPTS.parents[1]
CONFIGS = WORKSPACE / "experiments" / "configs"
RESULTS = WORKSPACE / "experiments" / "results"
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"

# Titles, default options, prerequisites and the `--test` options ({scratch} is
# replaced by TEST_ROOT/SO-NNN) for the experiments so far. No `test_args` means
# the experiment has no quick test mode.
REGISTRY: dict[int, dict] = {
    0: dict(title="EEGNet --debug smoke run", script="so001_run_eegnet.py", args=["--debug"]),
    1: dict(title="EEGNet full run, seed 33 (keeps checkpoint)", script="so001_run_eegnet.py", args=[]),
    5: dict(title="Targets, metric weights, constant baselines (no EEG)", script="so005_explore_targets.py",
            test_args=["--out", "{scratch}"]),
    7: dict(title="Paired bootstrap: time-only vs best constant", script="so007_bootstrap_time_only.py",
            test_args=["--out", "{scratch}", "--repeats", "2", "--boot", "300"]),
    8: dict(title="Countdown predictor on causal EEG band-power features",
            script="so008_countdown_experiment.py", prereq="so008_extract_features.py",
            test_args=["--repeats", "1", "--folds", "3", "--boot", "300", "--out", "{scratch}"]),
    9: dict(title="Streaming Codabench submission of the SO-008 EEG model",
            script="so009_build_submission.py",
            test_args=["--allow-uncommitted", "--check-recordings", "3",
                       "--out", "{scratch}\\package", "--results", "{scratch}"]),
    10: dict(title="Capacity / regularisation check of the EEG boosting model",
             script="so010_capacity_check.py", test_args=["--test"]),
    11: dict(title="Teacher-student distillation of the countdown predictor",
             script="so011_teacher_student.py", prereq="so008_extract_features.py",
             test_args=["--test"]),
    12: dict(title="Seen / unseen sleepers: sealed-style macro-average of the SO-008 models",
             script="so012_seen_unseen.py", prereq="so008_extract_features.py",
             test_args=["--test"]),
    13: dict(title="Frozen REVE embeddings added to the SO-008 EEG + time model",
             script="so013_reve_boosting.py", prereq="so013_extract_reve.py",
             test_args=["--test"]),
    14: dict(title="Streaming Codabench submission of the SO-008 EEG + time model",
             script="so014_build_submission.py",
             test_args=["--allow-uncommitted", "--check-recordings", "3",
                        "--out", "{scratch}\\package", "--results", "{scratch}"]),
    15: dict(title="Feature-family ablation of the SO-008 EEG + time model",
             script="so015_feature_ablation.py", prereq="so008_extract_features.py",
             test_args=["--test"]),
    16: dict(title="Richer per-window features (spectral shape, fine bands, burstiness, symmetry)",
             script="so016_near_onset_features.py", prereq="so016_extract_features.py",
             test_args=["--test"]),
    17: dict(title="Streaming Codabench submission of the SO-016 model (eeg_time_extra)",
             script="so017_build_submission.py", prereq="so016_extract_features.py",
             test_args=["--test"]),
    18: dict(title="SO-017 streaming package retrained on all 540 recordings",
             script="so018_build_submission.py", prereq="so016_extract_features.py",
             test_args=["--test"]),
    19: dict(title="Shorter-term context (10 s EMA, change from the 30 s average, 30 s variability) on the SO-016 model",
             script="so019_short_context.py", prereq="so016_extract_features.py",
             test_args=["--test"]),
    20: dict(title="Latent-onset Bayesian filter over per-window class probabilities vs the SO-016 regressor",
             script="so020_latent_onset_filter.py", prereq="so016_extract_features.py",
             test_args=["--test"]),
    21: dict(title="Post-onset EEG as training information (N2-likeness score, signed target) on the SO-016 model",
             script="so021_post_onset.py", prereq="so021_extract_postonset.py",
             test_args=["--test"]),
    22: dict(title="Waking signs (eye, muscle, movement, alpha occupancy) and time-since-sign columns on the SO-023 model",
             script="so022_event_recency.py", prereq="so022_extract_events.py",
             test_args=["--test"]),
    23: dict(title="N2-likeness score (SO-021 post_n2score) on the SO-016 model: full 3 x 5 confirmation",
             script="so023_n2score.py", prereq="so021_extract_postonset.py",
             test_args=["--test"]),
    24: dict(title="Streaming package of the SO-023 model (post_n2score): 500-train and all-540 versions",
             script="so024_build_submission.py", prereq="so021_extract_postonset.py",
             test_args=["--test"]),
    25: dict(title="Depth and near/far state scores (learned like the N2 score) on the SO-023 model",
             script="so025_state_scores.py", prereq="so021_extract_postonset.py",
             test_args=["--test"]),
    26: dict(title="Epoch phase (-t mod 30) on the SO-023 model, with epoch-aligned and near/far stacking candidates",
             script="so026_phase.py", prereq="so021_extract_postonset.py",
             test_args=["--test"]),
    27: dict(title="Phase recalibration table (prediction bin x (-t) mod 30) on SO-026's saved out-of-fold predictions",
             script="so027_phase_table.py", test_args=["--test"]),
    28: dict(title="Lattice (onset-epoch) classifier and seed-bagging vs near/far + phase table: the sub-40 attempt",
             script="so028_lattice.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    29: dict(title="Causal GRU over the feature stream (pre- and post-onset, two heads) blended with near/far + table",
             script="so029_gru_stream.py", prereq="so021_extract_postonset.py",
             test_args=["--test"]),
    30: dict(title="Confirm the GRU + phase table on 3 x 5 folds (the GRU-only package candidate)",
             script="so030_gru_confirm.py", prereq="so021_extract_postonset.py",
             test_args=["--test"]),
    31: dict(title="Confirm the blend (GRU + nearfar_bag) + phase table on 3 x 5 folds (nearfar_bag repeats 2-3 on the CPU)",
             script="so031_blend_confirm.py", prereq="so021_extract_postonset.py",
             test_args=["--test"]),
    32: dict(title="Streaming package of the GRU + phase table (train and all), speed and equivalence checks",
             script="so032_build_submission.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    33: dict(title="Streaming package of nearfar_bag + phase table (SO-028 / SO-027), train and all",
             script="so033_build_submission.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    34: dict(title="Start-cut CV: SO-024 construction with and without start-cut augmentation (Nov 16 sealed update)",
             script="so034_startcut.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    35: dict(title="Streaming package of SO-034 aug_nt (start-cut augmented, no time columns), train and all",
             script="so035_build_submission.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    36: dict(title="Start-cut CV: near/far scorer + 3-seed bag on cut-augmented time-free trees",
             script="so036_nearfar_cut.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    37: dict(title="Start-cut CV: causal GRU (cut-augmented) blended with SO-035 trees",
             script="so037_gru_cut.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    38: dict(title="Streaming package of SO-037 blend_aug_nt (cut-trained GRU + SO-035 trees), train and all",
             script="so038_build_submission.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    39: dict(title="Start-cut CV: blend-weight sweep of the cut-trained GRU with SO-035 trees",
             script="so039_blend_weight.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    40: dict(title="Start-cut CV: 6-network average of the cut-trained GRU blended with SO-035 trees",
             script="so040_gru_seeds.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    41: dict(title="Start-cut CV: larger (256 units) and longer-trained (50 epochs) cut-trained GRU blended with SO-035 trees",
             script="so041_gru_capacity.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    42: dict(title="Start-cut CV: time-free trees with 4 cut copies and a wider cut range (D up to 900 s)",
             script="so042_cutaug_tune.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    43: dict(title="Start-cut CV: cut-trained GRU with N2 and near/far score inputs, blended with SO-035 trees",
             script="so043_gru_scores.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    44: dict(title="Start-cut CV: the stack - near/far-scored tree bag + six-network cut-trained GRU, 0.5/0.5",
             script="so044_stack_cv.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    45: dict(title="Streaming package of the SO-044 stack (six cut-trained GRUs + near/far-scored tree bag), train and all",
             script="so045_build_submission.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
    46: dict(title="Streaming package of SO-045 with twelve cut-trained GRUs instead of six (all package only)",
             script="so046_build_submission.py", prereq="so021_extract_postonset.py", test_args=["--test"]),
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
    extra = [a for a in argv[1:] if a != "--test"]
    test_args: list[str] = []
    if "--test" in argv[1:]:
        if "test_args" not in item:
            print(f"SO-{number:03d} has no quick test mode.")
            return 2
        scratch = TEST_ROOT / f"SO-{number:03d}"
        test_args = [a.replace("{scratch}", str(scratch)) for a in item["test_args"]]
        print(f"TEST MODE: tiny settings; output goes to {scratch} (nothing is written to "
              "experiments/results). This is a check that the script runs, not a result.", flush=True)
    command = [sys.executable, str(SCRIPTS / item["script"]), *item.get("args", []),
               *test_args, *extra]
    print(f"SO-{number:03d}: {' '.join(command)}", flush=True)
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
