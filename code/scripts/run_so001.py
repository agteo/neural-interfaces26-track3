"""Launch the reproducible SO-001 NeuralBench EEGNet baseline on Windows.

Same task and model as

    python scripts/nb.py eeg _sleep_onset_stream -m eegnet

but through the Python API so the best checkpoint is retained (the CLI always
deletes it) and the resolved configuration is saved next to it.

Usage (from the 2026-competition folder, .venv active):
    python scripts/run_so001.py --debug    # 2 epochs, subset: check the script
    python scripts/run_so001.py            # full seed-33 run
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from nb import configure_track_environment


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

    from neuralbench.config_manager import get_config
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import BenchmarkAggregator
    from neuralbench.plots._constants import DEFAULT_EVAL_MODE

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

    name_dir = Path(get_config()["SAVE_DIR"]) / args.name
    if args.results_only:
        earlier = sorted(p for p in name_dir.glob("*") if p.is_dir())
        if not earlier:
            raise SystemExit(f"No earlier record folder under {name_dir}")
        record_dir = earlier[-1]
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        record_dir = name_dir / stamp
        record_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = record_dir / "resolved-config.yaml"
        config.to_yaml(resolved_path)
        print(f"Resolved configuration: {resolved_path}", flush=True)
        print(config.to_yaml(), flush=True)

    started = time.time()
    aggregator = BenchmarkAggregator(
        experiments=configs,
        debug=args.debug,
        device="eeg",
        eval_mode=DEFAULT_EVAL_MODE,
    )
    if not args.results_only:
        aggregator.prepare()
        minutes = (time.time() - started) / 60
        print(f"Run finished in {minutes:.1f} min", flush=True)

    # The experiment result (test metrics, timing, memory) is cached by exca and
    # not otherwise written anywhere readable: save it next to the checkpoint.
    results = aggregator.collect(cached_only=True)
    if results:
        metrics_path = record_dir / "metrics.json"
        metrics_path.write_text(json.dumps(results[0], indent=2, default=str))
        print(f"Metrics: {metrics_path}", flush=True)
        for key, value in sorted(results[0].items()):
            if key.startswith("test/") or key in (
                "training_time_s", "peak_gpu_memory_mb", "peak_cpu_memory_mb",
                "n_total_params",
            ):
                print(f"  {key}: {value}", flush=True)
    else:
        print("No cached result found for this configuration.", flush=True)
    if args.results_only:
        return

    # NeuralBench writes the best checkpoint into the experiment's run folder
    # under SAVE_DIR. Copy the newest checkpoint created by this run next to
    # the resolved config.
    save_dir = Path(get_config()["SAVE_DIR"])
    fresh = [
        path
        for path in save_dir.rglob("*.ckpt")
        if path.stat().st_mtime >= started and record_dir not in path.parents
    ]
    if fresh:
        newest = max(fresh, key=lambda path: path.stat().st_mtime)
        shutil.copy2(newest, record_dir / "best.ckpt")
        print(f"Checkpoint: {newest}\nCopied to:  {record_dir / 'best.ckpt'}", flush=True)
    else:
        print(
            "No checkpoint found under SAVE_DIR for this run. If it finished "
            "normally, check delete_checkpoints_on_exit in the resolved config.",
            flush=True,
        )
    print(f"Record folder: {record_dir}", flush=True)


if __name__ == "__main__":
    main()
