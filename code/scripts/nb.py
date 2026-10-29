"""Run NeuralBench on Windows with its Unix ``resource`` API shimmed.

NeuralBench currently imports ``resource`` solely to record peak CPU memory.
That standard-library module is unavailable on native Windows, so install the
small compatible surface before importing any NeuralBench modules.

Usage:
    python scripts/nb.py eeg _sleep_onset_stream --download
    python scripts/nb.py eeg _sleep_onset_stream --prepare
    python scripts/nb.py eeg _sleep_onset_stream -m eegnet --debug
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path


def install_windows_resource_shim() -> None:
    """Provide the portion of the Unix resource API NeuralBench uses."""
    if sys.platform != "win32":
        return

    import psutil

    resource = types.ModuleType("resource")
    resource.RUSAGE_SELF = 0

    def getrusage(_who: int) -> types.SimpleNamespace:
        memory = psutil.Process().memory_info()
        # Windows exposes peak working-set bytes; NeuralBench expects KiB on
        # every non-macOS platform.
        peak_bytes = getattr(memory, "peak_wset", memory.rss)
        return types.SimpleNamespace(ru_maxrss=peak_bytes / 1024)

    resource.getrusage = getrusage  # type: ignore[attr-defined]
    sys.modules["resource"] = resource


def configure_track_environment() -> None:
    """Install the shim and select the Track 3 NeuralBench config."""
    install_windows_resource_shim()

    # Track-local config (N_CPUS caps DataLoader workers) so the global
    # ~/.neuralbench/config.json used by other tracks is left alone.
    os.environ.setdefault(
        "NEURALBENCH_CONFIG",
        str(Path(__file__).resolve().parents[1] / "neuralbench_config.json"),
    )


def main() -> None:
    configure_track_environment()

    # The normal ``--prepare`` path selects Exca's ``local`` backend.  On
    # Windows this starts a fresh Python worker, which cannot inherit the
    # in-memory shim above.  Run these jobs in-process instead.  This changes
    # scheduling only; the data pipeline and model configuration are unchanged.
    import neuralbench.experiment_config as experiment_config
    from neuralbench.cli import run_benchmark_cli

    apply_cluster = experiment_config.apply_cluster

    def apply_cluster_in_process(config: object, _cluster: object) -> None:
        apply_cluster(config, None)  # type: ignore[arg-type]

    experiment_config.apply_cluster = apply_cluster_in_process

    # Per-epoch resume checkpoints: re-running the same command after a crash
    # continues from the last completed epoch (see crashsafe.py).
    import crashsafe

    crashsafe.install()

    run_benchmark_cli()


if __name__ == "__main__":
    main()
