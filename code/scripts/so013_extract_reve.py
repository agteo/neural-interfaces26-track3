"""SO-013 step 1: frozen REVE embeddings for every 5 s window (GPU, one-off).

Embeds the same windows, in the same order, as ``so005_explore_targets.build_windows``
(contiguous, from the start of a recording to its first N2 epoch; nothing after N2 is read)
with the frozen ``brain-bzh/reve-base`` encoder, handled exactly as the organizers' template
``tracks/sleep_onset/solvers/reve_probe.py``:

  * 640 samples at 128 Hz are linearly interpolated to 1000 samples (200 Hz);
  * per window and channel: subtract the mean, divide by the std (floor 1e-6), clip to +-15;
  * channel positions from REVE's position bank by name (TP9, AF7, AF8, TP10);
  * output features (B, C, T', D) are averaged over channels, then over time -> one
    512-vector per window.

Before anything is embedded the script checks that all four Muse channel names exist in the
position bank (the bank silently drops unknown names, so the check is explicit). If one is
missing it stops and lists nearby bank names; the mapping must then be written into the
SO-013 record before a full run.

It also times the encoder one window at a time (B = 1, the way the worker streams) and
projects the inference time for ten times the 40 warm-up test recordings (decision rule 5).

Output: <BENCHOPT_DATA_HOME or C:\\bch>/features/reve_base_v1.npz with ``rec``, ``t``,
``emb`` (float32, N x 512). Re-running is a no-op unless --force is given.

GPU use: this is the only step of SO-013 that needs CUDA. The first run downloads the REVE
weights and position bank from Hugging Face (cached afterwards).

Usage (from 2026-competition, .venv active):
    python scripts/so013_extract_reve.py --test   # 400 windows: channel check + timing, scratch output
    python scripts/so013_extract_reve.py          # all windows (time is measured by --test first)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from provenance import require_committed, write_provenance
from so005_explore_targets import REPO, WIN_S, build_windows, default_data_dir, load_sessions
from so008_extract_features import CHANNELS, FS, WIN_N

REVE_SFREQ = 200
PATCH = 200
N_TIMES = int(round(WIN_N * REVE_SFREQ / FS))  # 1000
MODEL_ID = "brain-bzh/reve-base"
CLIP = 15.0
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"


def default_reve_path() -> Path:
    home = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch"))
    return home / "features" / "reve_base_v1.npz"


def load_encoder(device: str):
    """Frozen REVE-base with the four Muse channel positions; checks the names first."""
    import torch
    from braindecode.models import REVE

    model = REVE.from_pretrained(MODEL_ID, n_outputs=1, n_chans=len(CHANNELS), n_times=N_TIMES,
                                 sfreq=REVE_SFREQ, chs_info=None).to(device)
    known = model._position_bank.mapping
    missing = [name for name in CHANNELS if name not in known]
    if missing:
        near = sorted(n for n in known if any(n.upper().startswith(m[:2].upper()) for m in missing))
        raise SystemExit(f"REVE position bank has no entry for {missing}. Names starting with the "
                         f"same letters: {near[:40]}. Write the chosen mapping into the SO-013 "
                         "record before any full run.")
    model.default_pos = model.get_positions(list(CHANNELS))
    model.eval()
    model.requires_grad_(False)
    torch.set_grad_enabled(False)
    return model


def embed(model, windows: np.ndarray, device: str) -> np.ndarray:
    """(B, 4, 640) microvolt windows -> (B, 512) float32."""
    import torch
    import torch.nn.functional as F

    x = torch.as_tensor(windows, dtype=torch.float32, device=device)
    x = F.interpolate(x, size=N_TIMES, mode="linear", align_corners=False)
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    x = ((x - mean) / std).clamp(-CLIP, CLIP)
    with torch.inference_mode():
        out = model(x, return_features=True)
    feats = out["features"] if isinstance(out, dict) else out  # (B, C, T', D)
    if feats.ndim == 4:
        feats = feats.mean(dim=1)
    return feats.mean(dim=1).float().cpu().numpy()


def recording_windows(data_dir: Path, row, n: int) -> np.ndarray:
    import mne

    vhdr = (data_dir / row["subject"] / row["session_id"] / "eeg" /
            f"{row['subject']}_{row['session_id']}_task-sleeponset_eeg.vhdr")
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
    if tuple(raw.ch_names) != CHANNELS or int(raw.info["sfreq"]) != FS:
        raise RuntimeError(f"{vhdr.name}: unexpected channels/rate {raw.ch_names} {raw.info['sfreq']}")
    data = raw.get_data() * 1e6  # volts -> microvolts
    if data.shape[1] < n * WIN_N:
        raise RuntimeError(f"{vhdr.name}: {data.shape[1]} samples, need {n * WIN_N}")
    return data[:, : n * WIN_N].reshape(len(CHANNELS), n, WIN_N).transpose(1, 0, 2)  # only pre-N2 samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--out", type=Path, default=default_reve_path())
    parser.add_argument("--results", type=Path, default=REPO.parent / "experiments" / "results" / "SO-013")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="channel check + timing on a few hundred windows; output in "
                        "C:\\bch\\tests\\SO-013 (never in experiments/results), uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.out = TEST_ROOT / "SO-013" / "reve_test.npz"
        args.results = TEST_ROOT / "SO-013"
        args.allow_uncommitted, args.force = True, True
        print(f"TEST MODE: output goes to {args.out.parent}; this checks the channel names and "
              "timing, it is not a result.", flush=True)
    elif args.out.exists() and not args.force:
        print(f"{args.out} exists; nothing to do (use --force to rebuild).")
        return
    require_committed(args.allow_uncommitted)

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; pass --device cpu to run on the CPU (slow).")
    sessions = load_sessions(args.data)
    win = build_windows(sessions)
    counts = np.bincount(win["rec"], minlength=len(sessions))
    is_test = (sessions["split"] == "test").to_numpy()
    test_windows = int(counts[is_test].sum())

    model = load_encoder(args.device)
    print(f"REVE position bank has {list(CHANNELS)}; model on {args.device} "
          f"({torch.cuda.get_device_name(0) if args.device.startswith('cuda') else 'cpu'})", flush=True)

    # --- timing, B = 1 (the worker streams one window per call) and batched
    rec0 = int(np.flatnonzero(counts > 40)[0])
    probe = recording_windows(args.data, sessions.iloc[rec0], int(counts[rec0]))[:64]
    embed(model, probe[:2], args.device)  # warm-up
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.time()
    single = np.concatenate([embed(model, probe[i:i + 1], args.device) for i in range(len(probe))])
    sec_single = (time.time() - t0) / len(probe)
    t0 = time.time()
    batched = embed(model, probe, args.device)
    sec_batch = (time.time() - t0) / len(probe)
    drift = float(np.abs(single - batched).max())
    proj_min = 10 * test_windows * sec_single / 60
    print(f"timing: {1000 * sec_single:.1f} ms per window at B=1, {1000 * sec_batch:.1f} ms per window "
          f"batched; B=1 vs batched max |difference| = {drift:.2e}", flush=True)
    print(f"projected streaming inference, 10 x the 40 test recordings ({10 * test_windows} windows): "
          f"{proj_min:.1f} min (decision rule 5: under 20 min)", flush=True)

    # --- embed
    max_rec = len(sessions)
    if args.test:
        max_rec = 4
    emb_parts, rec_parts, t_parts = [], [], []
    started = time.time()
    for rec in range(max_rec):
        n = int(counts[rec])
        if n == 0:
            continue
        windows = recording_windows(args.data, sessions.iloc[rec], n)
        if args.test:
            windows = windows[:100]
            n = len(windows)
        out = np.concatenate([embed(model, windows[i:i + args.batch], args.device)
                              for i in range(0, n, args.batch)])
        emb_parts.append(out)
        rec_parts.append(np.full(n, rec))
        t_parts.append(WIN_S * np.arange(1, n + 1))
        if (rec + 1) % 20 == 0 or rec + 1 == max_rec:
            print(f"  {rec + 1}/{max_rec} recordings, {time.time() - started:.0f} s", flush=True)
    emb = np.concatenate(emb_parts).astype(np.float32)
    rec_out, t_out = np.concatenate(rec_parts), np.concatenate(t_parts)
    if not args.test:
        assert np.array_equal(rec_out, win["rec"]) and np.allclose(t_out, win["t"])
    finite = float(np.isfinite(emb).mean())
    print(f"embeddings {emb.shape}, finite share {100 * finite:.3f}%, std over windows "
          f"{float(emb.std(0).mean()):.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rec=rec_out, t=t_out, emb=emb)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}", flush=True)
    write_provenance(args.results, name="provenance-extract.json",
                     extra={"model": MODEL_ID, "ms_per_window_b1": 1000 * sec_single,
                            "ms_per_window_batched": 1000 * sec_batch, "device": args.device,
                            "projected_min_10x_test": proj_min, "extract_seconds": time.time() - started})


if __name__ == "__main__":
    main()
