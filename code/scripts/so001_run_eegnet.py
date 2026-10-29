"""Launch the reproducible SO-001 NeuralBench EEGNet baseline on Windows.

Same task and model as

    python scripts/nb.py eeg _sleep_onset_stream -m eegnet

but through the Python API so the best checkpoint is retained (the CLI always
deletes it), the resolved configuration and metrics are saved next to it, and
the run survives an abrupt kill (see ``crashsafe.py``).

Usage (from the 2026-competition folder, .venv active):
    python scripts/so001_run_eegnet.py --debug    # 2 epochs, subset: check the script
    python scripts/so001_run_eegnet.py            # full seed-33 run

If the process dies (freeze, power loss, Ctrl+C), run THE SAME COMMAND again:
it continues from the last completed epoch. Every invocation appends to
``run.log`` in the record folder.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from nb import configure_track_environment


def _find_record_dir(name_dir: Path, uid_folder: Path, results_only: bool) -> Path:
    """Record folder for this experiment: reuse the unfinished one when resuming."""
    existing = sorted(p for p in name_dir.glob("*") if p.is_dir())
    if results_only:
        if not existing:
            raise SystemExit(f"No earlier record folder under {name_dir}")
        return existing[-1]
    for path in reversed(existing):
        marker = path / "run-folder.txt"
        if (
            marker.exists()
            and marker.read_text().strip() == str(uid_folder)
            and not (path / "metrics.json").exists()
        ):
            return path  # an earlier, unfinished attempt of this exact config
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record_dir = name_dir / stamp
    record_dir.mkdir(parents=True, exist_ok=True)
    return record_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument(
        "--results-only",
        action="store_true",
        help="do not train: read the cached result of an earlier identical run "
        "(same flags!) and write metrics.json into its latest record folder",
    )
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--name", default="SO-001", help="record folder name under SAVE_DIR")
    args = parser.parse_args()

    configure_track_environment()

    import crashsafe
    from neuralbench.config_manager import get_config
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import BenchmarkAggregator
    from neuralbench.plots._constants import DEFAULT_EVAL_MODE

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("matplotlib.font_manager").setLevel(logging.WARNING)
    crashsafe.install()

    configs = build_experiment_configs(
        "eeg",
        "_sleep_onset_stream",
        model="eegnet",
        debug=args.debug,
        retry=args.retry,
    )
    # The full EEGNet preset may expand several seeds; keep exactly one.
    seeded = [config for config in configs if config.get("seed") == args.seed]
    if seeded:
        configs = seeded
    if len(configs) != 1:
        raise RuntimeError(
            f"Expected one seed-{args.seed} configuration, got {len(configs)}"
        )

    config = configs[0]
    config["seed"] = args.seed
    config["data.seed"] = args.seed
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    if sys.platform == "win32":
        # Spawned Windows workers each re-import the full NeuralBench stack.
        # Single-process loading avoids minutes of startup per loader/epoch.
        config["data.num_workers"] = 0
    apply_cluster(config, None)

    aggregator = BenchmarkAggregator(
        experiments=configs,
        debug=args.debug,
        device="eeg",
        eval_mode=DEFAULT_EVAL_MODE,
    )
    experiment = aggregator.experiments[0]
    uid_folder = Path(experiment.infra.uid_folder())

    name_dir = Path(get_config()["SAVE_DIR"]) / args.name
    record_dir = _find_record_dir(name_dir, uid_folder, args.results_only)

    # Log to a file as well: after a freeze it shows how far the run got.
    file_handler = logging.FileHandler(record_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logging.getLogger().addHandler(file_handler)
    log = logging.getLogger("so001_run_eegnet")

    if not args.results_only:
        (record_dir / "run-folder.txt").write_text(str(uid_folder))
        resolved_path = record_dir / "resolved-config.yaml"
        config.to_yaml(resolved_path)
        log.info("Record folder: %s", record_dir)
        log.info("Experiment folder: %s", uid_folder)
        log.info("Resolved configuration: %s", resolved_path)
        resuming = crashsafe.find_resume_checkpoint(experiment) is not None
        log.info("Resuming an interrupted run" if resuming else "Starting a fresh run")
        print(config.to_yaml(), flush=True)

    started = time.time()
    if not args.results_only:
        aggregator.prepare()
        log.info("Run finished in %.1f min (this invocation)", (time.time() - started) / 60)

    # The experiment result (test metrics, timing, memory) is cached by exca and
    # not otherwise written anywhere readable: save it next to the checkpoint.
    results = aggregator.collect(cached_only=True)
    if not results:
        log.warning("No cached result found for this configuration.")
        return

    metrics_path = record_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results[0], indent=2, default=str))
    log.info("Metrics: %s", metrics_path)
    for key, value in sorted(results[0].items()):
        if key.startswith("test/") or key in (
            "training_time_s", "peak_gpu_memory_mb", "peak_cpu_memory_mb",
            "n_total_params",
        ):
            print(f"  {key}: {value}", flush=True)
    if args.results_only:
        return

    # The run completed: drop the resume slots (a later --force run in this
    # folder must not resume a finished state) and keep the best checkpoint.
    crashsafe.clear_resume(experiment)
    best = uid_folder / "best.ckpt"
    if best.exists():
        shutil.copy2(best, record_dir / "best.ckpt")
        log.info("Checkpoint: %s -> %s", best, record_dir / "best.ckpt")
    else:
        log.warning("No best.ckpt in %s", uid_folder)
    log.info("Record folder: %s", record_dir)


if __name__ == "__main__":
    main()
