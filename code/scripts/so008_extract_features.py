"""Window-level EEG band-power features for the Muse sleep-onset recordings.

For every 5 s window (the same windows, in the same order, as
``so005_explore_targets.build_windows``: contiguous, from the start of a recording to
its first N2 epoch) compute causal-safe, per-window spectral features. Nothing
after the first N2 epoch is read, and no feature looks across windows here
(temporal context is added later, strictly backwards in time, by
``so008_countdown_experiment.py``).

Per window (4 channels TP9, AF7, AF8, TP10 at 128 Hz, microvolts):
  * Welch PSD (256-sample segments, 50% overlap, constant detrend, 0.5 Hz bins);
  * log10 power in delta 0.5-4, theta 4-8, alpha 8-13, sigma 13-16 (spindle
    range) and beta 16-30 Hz, per channel (20 features);
  * the same five, averaged over channels (5), three log-ratios of those
    (theta-alpha, delta-beta, sigma-alpha) and the median over channels of
    log10 window standard deviation (amplitude, an artifact indicator) (1).
Flat or non-finite channels give NaN (the models handle NaN).

Output: <BENCHOPT_DATA_HOME or C:\\bch>/features/muse_bandpower_v1.npz with
``rec`` (recording index), ``t`` (window end, s), ``feat`` (float32, N x F) and
``names``. Re-running is a no-op unless --force is given.

Usage (from 2026-competition, .venv active):
    python scripts/so008_extract_features.py
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import welch

from so005_explore_targets import WIN_S, build_windows, default_data_dir, load_sessions

FS = 128
WIN_N = int(WIN_S * FS)
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
         "sigma": (13.0, 16.0), "beta": (16.0, 30.0)}
CHANNELS = ("TP9", "AF7", "AF8", "TP10")


def feature_names() -> list[str]:
    names = [f"{ch}_{band}" for ch in CHANNELS for band in BANDS]
    names += [f"mean_{band}" for band in BANDS]
    names += ["lr_theta_alpha", "lr_delta_beta", "lr_sigma_alpha", "amp_logstd"]
    return names


def window_features(windows: np.ndarray) -> np.ndarray:
    """(n, 4, 640) microvolt windows -> (n, F) float features."""
    n = len(windows)
    freqs, psd = welch(windows, fs=FS, nperseg=256, noverlap=128, detrend="constant", axis=-1)
    df = freqs[1] - freqs[0]
    band = np.stack([psd[:, :, (freqs >= lo) & (freqs < hi)].sum(-1) * df
                     for lo, hi in BANDS.values()], axis=-1)  # (n, 4, 5)
    log_band = np.log10(np.maximum(band, 1e-6))
    std = windows.std(axis=2)
    bad = (std == 0) | ~np.isfinite(windows).all(axis=2)  # (n, 4)
    log_band[bad] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_band = np.nanmean(log_band, axis=1)  # (n, 5)
        theta_alpha = mean_band[:, 1] - mean_band[:, 2]
        delta_beta = mean_band[:, 0] - mean_band[:, 4]
        sigma_alpha = mean_band[:, 3] - mean_band[:, 2]
        log_std = np.where(bad, np.nan, np.log10(np.maximum(std, 1e-6)))
        amp = np.nanmedian(log_std, axis=1)
    return np.concatenate([log_band.reshape(n, -1), mean_band, theta_alpha[:, None],
                           delta_beta[:, None], sigma_alpha[:, None], amp[:, None]],
                          axis=1).astype(np.float32)


def default_feature_path() -> Path:
    home = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch"))
    return home / "features" / "muse_bandpower_v1.npz"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--out", type=Path, default=default_feature_path())
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.force:
        print(f"{args.out} exists; nothing to do (use --force to rebuild).")
        return

    import mne

    mne.set_log_level("ERROR")
    sessions = load_sessions(args.data)
    win = build_windows(sessions)
    counts = np.bincount(win["rec"], minlength=len(sessions))
    feats = np.full((len(win["rec"]), len(feature_names())), np.nan, dtype=np.float32)
    starts = np.concatenate([[0], np.cumsum(counts)])
    started = time.time()
    for rec, row in sessions.iterrows():
        n = int(counts[rec])
        if n == 0:
            continue
        vhdr = (args.data / row["subject"] / row["session_id"] / "eeg" /
                f"{row['subject']}_{row['session_id']}_task-sleeponset_eeg.vhdr")
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
        if tuple(raw.ch_names) != CHANNELS or int(raw.info["sfreq"]) != FS:
            raise RuntimeError(f"{vhdr.name}: unexpected channels/rate {raw.ch_names} {raw.info['sfreq']}")
        data = raw.get_data() * 1e6  # volts -> microvolts
        if data.shape[1] < n * WIN_N:
            raise RuntimeError(f"{vhdr.name}: {data.shape[1]} samples, need {n * WIN_N}")
        # Only samples before the first N2 epoch are used.
        windows = data[:, : n * WIN_N].reshape(4, n, WIN_N).transpose(1, 0, 2)
        feats[starts[rec]:starts[rec + 1]] = window_features(windows)
        if (rec + 1) % 50 == 0 or rec + 1 == len(sessions):
            print(f"  {rec + 1}/{len(sessions)} recordings, {time.time() - started:.0f} s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rec=win["rec"], t=win["t"], y=win["y"], feat=feats,
                        names=np.array(feature_names()))
    os.replace(tmp, args.out)
    print(f"wrote {args.out}: {feats.shape[0]} windows x {feats.shape[1]} features; "
          f"NaN share {100 * float(np.isnan(feats).mean()):.2f}%")


if __name__ == "__main__":
    main()
