"""SO-016 step 1: richer per-window EEG features (spectral shape, fine bands, burstiness, symmetry).

For every 5 s window (the same windows, in the same order, as
``so005_explore_targets.build_windows``; nothing after the first N2 epoch is read) compute 24
features that the SO-008 set (29 band-power features) does not contain. Per window, causal-safe:

  fine bands (9)   log10 power in 0.5-2, 2-4, 4-6, 6-8, 8-10.5, 10.5-13, 13-16, 16-20, 20-30 Hz
                   (``mean_fb_*``), mean over valid channels
  shape (6)        spectral edge frequencies SEF50 / SEF95 (0.5-30 Hz), spectral slope (log-log
                   fit over 2-30 Hz), spectral entropy (0.5-30 Hz), Hjorth mobility and complexity
                   (``mean_*``)
  burst (3)        std over the five 1 s sub-windows of log10 power in delta, alpha and sigma:
                   how bursty the window is (spindles and slow waves are bursts) (``mean_burst_*``)
  hemi (6)         left-right log-power differences in alpha and delta, frontal (AF7 - AF8) and
                   temporal (TP9 - TP10), and the AF7-AF8 / TP9-TP10 correlation of the raw
                   signals (``lr_asym_*``, ``lr_corr_*``)

Names start with ``mean_`` or ``lr_`` so that ``causal_features`` gives them the same causal
context as the SO-008 aggregates (EMAs at 30 s and 120 s, minus first-minute baseline, trend).
Flat or non-finite channels give NaN. The script also prints the compute time per window,
which matters for a streaming submission.

Output: <BENCHOPT_DATA_HOME or C:\\bch>/features/muse_extra_v1.npz (``rec``, ``t``, ``feat``,
``names``). Re-running is a no-op unless --force is given.

Usage (from 2026-competition, .venv active):
    python scripts/so016_extract_features.py --test      # 3 recordings, timing, scratch output
    python scripts/so016_extract_features.py
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import welch

from so005_explore_targets import build_windows, default_data_dir, load_sessions
from so008_extract_features import CHANNELS, FS, WIN_N

FINE = [(0.5, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 10.5), (10.5, 13.0),
        (13.0, 16.0), (16.0, 20.0), (20.0, 30.0)]
FINE_NAMES = ["slow", "delta2", "theta1", "theta2", "alpha1", "alpha2", "sigma", "beta1", "beta2"]
SHAPE_NAMES = ["mean_sef50", "mean_sef95", "mean_slope", "mean_entropy", "mean_hjorth_mob",
               "mean_hjorth_cmp"]
BURST = {"delta": (0.5, 4.0), "alpha": (8.0, 13.0), "sigma": (13.0, 16.0)}
HEMI_NAMES = ["lr_asym_alpha_front", "lr_asym_alpha_temp", "lr_asym_delta_front",
              "lr_asym_delta_temp", "lr_corr_front", "lr_corr_temp"]
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"


def feature_names() -> list[str]:
    return ([f"mean_fb_{n}" for n in FINE_NAMES] + SHAPE_NAMES
            + [f"mean_burst_{n}" for n in BURST] + HEMI_NAMES)


def family_of(name: str) -> str:
    if name.startswith("mean_fb_"):
        return "finebands"
    if name.startswith("mean_burst_"):
        return "burst"
    if name.startswith("lr_"):
        return "hemi"
    return "shape"


def _logband(psd, freqs, lo, hi):
    df = freqs[1] - freqs[0]
    return np.log10(np.maximum(psd[..., (freqs >= lo) & (freqs < hi)].sum(-1) * df, 1e-6))


def window_extra(windows: np.ndarray) -> np.ndarray:
    """(n, 4, 640) microvolt windows -> (n, 24) float features."""
    n = len(windows)
    freqs, psd = welch(windows, fs=FS, nperseg=256, noverlap=128, detrend="constant", axis=-1)
    std = windows.std(axis=2)
    bad = (std == 0) | ~np.isfinite(windows).all(axis=2)  # (n, 4)

    def over_channels(a):  # (n, 4) -> (n,), NaN-aware, NaN if every channel is bad
        a = np.where(bad, np.nan, a)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmean(a, axis=1)

    fine = [over_channels(_logband(psd, freqs, lo, hi)) for lo, hi in FINE]

    with np.errstate(invalid="ignore", divide="ignore"):
        sel = (freqs >= 0.5) & (freqs <= 30.0)
        p = psd[..., sel]
        cum = np.cumsum(p, axis=-1)
        cum = cum / cum[..., -1:]
        fsel = freqs[sel]
        sef50 = fsel[np.minimum((cum < 0.5).sum(-1), len(fsel) - 1)]
        sef95 = fsel[np.minimum((cum < 0.95).sum(-1), len(fsel) - 1)]
        sl = (freqs >= 2.0) & (freqs <= 30.0)
        lf = np.log10(freqs[sl])
        lfc = lf - lf.mean()
        slope = (np.log10(np.maximum(psd[..., sl], 1e-12)) * lfc).sum(-1) / (lfc ** 2).sum()
        q = p / p.sum(-1, keepdims=True)
        entropy = -(q * np.log(np.maximum(q, 1e-12))).sum(-1) / np.log(p.shape[-1])
        x = windows - windows.mean(axis=2, keepdims=True)
        dx = np.diff(x, axis=2)
        ddx = np.diff(dx, axis=2)
        mob = np.sqrt(dx.var(axis=2) / x.var(axis=2))
        cmp_ = np.sqrt(ddx.var(axis=2) / dx.var(axis=2)) / mob
    shape = [over_channels(a) for a in (sef50, sef95, slope, entropy, mob, cmp_)]

    sub = windows[:, :, : 5 * 128].reshape(n, len(CHANNELS), 5, 128)
    f2, p2 = welch(sub, fs=FS, nperseg=128, noverlap=0, detrend="constant", axis=-1)
    burst = [over_channels(_logband(p2, f2, lo, hi).std(axis=2)) for lo, hi in BURST.values()]

    delta = _logband(psd, freqs, 0.5, 4.0)  # (n, 4): TP9, AF7, AF8, TP10
    alpha = _logband(psd, freqs, 8.0, 13.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        xz = (windows - windows.mean(axis=2, keepdims=True)) / std[..., None]
        corr_front = (xz[:, 1] * xz[:, 2]).mean(-1)
        corr_temp = (xz[:, 0] * xz[:, 3]).mean(-1)
    ok_front = ~(bad[:, 1] | bad[:, 2])
    ok_temp = ~(bad[:, 0] | bad[:, 3])
    hemi = [np.where(ok_front, alpha[:, 1] - alpha[:, 2], np.nan),
            np.where(ok_temp, alpha[:, 0] - alpha[:, 3], np.nan),
            np.where(ok_front, delta[:, 1] - delta[:, 2], np.nan),
            np.where(ok_temp, delta[:, 0] - delta[:, 3], np.nan),
            np.where(ok_front, corr_front, np.nan), np.where(ok_temp, corr_temp, np.nan)]
    return np.stack(fine + shape + burst + hemi, axis=1).astype(np.float32)


def default_extra_path() -> Path:
    home = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch"))
    return home / "features" / "muse_extra_v1.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--out", type=Path, default=default_extra_path())
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="3 recordings, scratch output in C:\\bch\\tests\\SO-016, never a result")
    args = parser.parse_args()
    if args.test:
        args.out = TEST_ROOT / "SO-016" / "muse_extra_test.npz"
        args.force = True
        print(f"TEST MODE: output goes to {args.out.parent}; this checks that the script runs.", flush=True)
    elif args.out.exists() and not args.force:
        print(f"{args.out} exists; nothing to do (use --force to rebuild).")
        return

    import mne

    mne.set_log_level("ERROR")
    sessions = load_sessions(args.data)
    win = build_windows(sessions)
    counts = np.bincount(win["rec"], minlength=len(sessions))
    names = feature_names()
    feats = np.full((len(win["rec"]), len(names)), np.nan, dtype=np.float32)
    starts = np.concatenate([[0], np.cumsum(counts)])
    n_rec = 3 if args.test else len(sessions)
    started, spent, done = time.time(), 0.0, 0
    for rec in range(n_rec):
        n = int(counts[rec])
        if n == 0:
            continue
        row = sessions.iloc[rec]
        vhdr = (args.data / row["subject"] / row["session_id"] / "eeg" /
                f"{row['subject']}_{row['session_id']}_task-sleeponset_eeg.vhdr")
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
        if tuple(raw.ch_names) != CHANNELS or int(raw.info["sfreq"]) != FS:
            raise RuntimeError(f"{vhdr.name}: unexpected channels/rate {raw.ch_names} {raw.info['sfreq']}")
        data = raw.get_data() * 1e6  # volts -> microvolts
        if data.shape[1] < n * WIN_N:
            raise RuntimeError(f"{vhdr.name}: {data.shape[1]} samples, need {n * WIN_N}")
        windows = data[:, : n * WIN_N].reshape(len(CHANNELS), n, WIN_N).transpose(1, 0, 2)
        t0 = time.time()
        feats[starts[rec]:starts[rec + 1]] = window_extra(windows)
        spent += time.time() - t0
        done += n
        if (rec + 1) % 50 == 0 or rec + 1 == n_rec:
            print(f"  {rec + 1}/{n_rec} recordings, {time.time() - started:.0f} s", flush=True)
    print(f"feature computation: {1000 * spent / max(done, 1):.2f} ms per window (batched numpy; "
          "the streaming package would compute one window at a time)", flush=True)

    keep = np.arange(len(feats)) if not args.test else np.flatnonzero(win["rec"] < n_rec)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rec=win["rec"][keep], t=win["t"][keep], y=win["y"][keep],
                        feat=feats[keep], names=np.array(names))
    os.replace(tmp, args.out)
    nan_share = 100 * float(np.isnan(feats[keep]).mean())
    print(f"wrote {args.out}: {len(keep)} windows x {len(names)} features; NaN share {nan_share:.2f}%")
    print("per-feature median (sanity): " + ", ".join(
        f"{nm} {float(np.nanmedian(feats[keep][:, i])):.2f}" for i, nm in enumerate(names)))


if __name__ == "__main__":
    main()
