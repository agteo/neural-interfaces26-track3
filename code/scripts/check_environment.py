"""Sanity-check the Track 3 environment (Python, torch/CUDA, NeuralBench import)."""

from __future__ import annotations

import argparse
import importlib.metadata as md
import sys
import types


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    if sys.version_info < (3, 12):
        raise SystemExit(f"Python >= 3.12 required, got {sys.version.split()[0]}")
    print("python", sys.version.split()[0])

    import torch

    print("torch", torch.__version__, "cuda", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
    elif args.require_cuda:
        raise SystemExit("CUDA is not available; reinstall a CUDA torch wheel.")

    for pkg in ("neuralbench", "benchopt", "exca", "nemar-py", "psutil"):
        print(pkg, md.version(pkg))

    # Importing neuralbench.main needs the shim on Windows (see scripts/nb.py).
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from nb import install_windows_resource_shim

    install_windows_resource_shim()
    import neuralbench.main  # noqa: F401

    print("neuralbench.main imports OK")


if __name__ == "__main__":
    main()
