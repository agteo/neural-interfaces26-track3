"""SO-022 step 1: six per-window "waking sign" features (eye, muscle, movement, alpha occupancy).

For every 5 s window (the same windows, in the same order, as
``so005_explore_targets.build_windows``; nothing after the first N2 epoch is read) compute six
signs that the SO-008 (29) and SO-016 (24) feature sets do not contain. Each uses ONE window only,
so the batch computation here and a streaming computation (one window at a time) are the same.

  fr_p2p      log10 peak-to-peak of the mean of AF7 and AF8 after a 0.25 s moving average
              (blinks and large eye movements)
  sem_pow     log10 power of AF7 - AF8 between 0.2 and 1 Hz minus the same for AF7 + AF8
              (slow horizontal eye movements: opposite polarity at the two sites)
  emg_tp      log10 power 30-45 Hz, mean of TP9 and TP10 (muscle tone near the ears)
  emg_af      the same for AF7 and AF8 (forehead muscle tone)
  amp_max     log10 of the largest absolute deviation from the window median, over valid channels
              (movement on any one channel)
  alpha_frac  fraction of the five 1 s sub-windows in which 8-13 Hz power exceeds half of the
              1-30 Hz power, mean of TP9 and TP10 (alpha occupancy)

A flat or non-finite channel is invalid; a sign that needs an invalid channel is NaN.

The script also stores one threshold per sign: the median of the sign over the first minute (the
first 12 windows) of every recording in the cache. It uses no label and nothing from after the
first minute of any recording; it does use held-out recordings' first minutes (an unsupervised
constant, stated as a limitation in SO-022). SO-022 uses the thresholds to define "this window
shows the sign".

Output: <BENCHOPT_DATA_HOME or C:\\bch>/features/muse_events_v1.npz (``rec``, ``t``, ``y``, ``feat``,
``names``, ``thresholds``). Re-running is a no-op unless --force is given.

Usage (from 2026-competition, .venv active):
    python scripts/so022_extract_events.py --test      # 3 recordings, timing, scratch output
    python scripts/so022_extract_events.py             # all 540 recordings (a few minutes)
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
from so016_extract_features import _logband

SIGN_NAMES = ["fr_p2p", "sem_pow", "emg_tp", "emg_af", "amp_max", "alpha_frac"]
FIRST_MINUTE_WINDOWS = 12
MA_N = int(round(0.25 * FS))  # 0.25 s moving average = 32 samples
EYE_BAND = (0.2, 1.0)
EMG_BAND = (30.0, 45.0)
ALPHA_BAND = (8.0, 13.0)
TOTAL_BAND = (1.0, 30.0)
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"
STREAM_TOL = 1e-4  # batch vs one window at a time
TP, AF = [0, 3], [1, 2]  # TP9/TP10 and AF7/AF8 in CHANNELS order


def default_events_path() -> Path:
    home = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch"))
    return home / "features" / "muse_events_v1.npz"


def _pair_mean(values: np.ndarray, bad: np.ndarray, idx: list[int]) -> np.ndarray:
    """Mean over the valid channels of ``idx``; NaN if none is valid. values, bad: (n, 4)."""
    v = np.where(bad[:, idx], np.nan, values[:, idx])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(v, axis=1)


def window_events(windows: np.ndarray) -> np.ndarray:
    """(n, 4, 640) microvolt windows -> (n, 6) float32 signs, columns as ``SIGN_NAMES``."""
    n = len(windows)
    windows = np.asarray(windows, dtype=np.float64)
    bad = (windows.std(axis=2) == 0) | ~np.isfinite(windows).all(axis=2)  # (n, 4)
    w = np.where(bad[..., None], 0.0, windows)  # invalid channels carry zeros and are masked below

    # fr_p2p: mean of AF7 and AF8, 0.25 s moving average, peak-to-peak
    m = w[:, 1] + w[:, 2]
    m = m / 2.0
    c = np.cumsum(np.concatenate([np.zeros((n, 1)), m], axis=1), axis=1)
    ma = (c[:, MA_N:] - c[:, :-MA_N]) / MA_N
    ptp = ma.max(axis=1) - ma.min(axis=1)
    fr_p2p = np.where(bad[:, 1] | bad[:, 2], np.nan, np.log10(np.maximum(ptp, 1e-6)))

    # sem_pow: slow band of the difference against the sum of AF7 and AF8 (full-window periodogram)
    d = w[:, 1] - w[:, 2]
    s = w[:, 1] + w[:, 2]
    d, s = d - d.mean(axis=1, keepdims=True), s - s.mean(axis=1, keepdims=True)
    freqs = np.fft.rfftfreq(WIN_N, 1.0 / FS)
    band = (freqs >= EYE_BAND[0] - 1e-9) & (freqs <= EYE_BAND[1] + 1e-9)
    pd = (np.abs(np.fft.rfft(d, axis=1)[:, band]) ** 2).sum(axis=1)
    ps = (np.abs(np.fft.rfft(s, axis=1)[:, band]) ** 2).sum(axis=1)
    sem_pow = np.where(bad[:, 1] | bad[:, 2], np.nan,
                       np.log10(np.maximum(pd, 1e-12)) - np.log10(np.maximum(ps, 1e-12)))

    # emg: 30-45 Hz log power per channel (Welch, as the other band features)
    f, psd = welch(w, fs=FS, nperseg=256, noverlap=128, detrend="constant", axis=-1)
    emg = _logband(psd, f, *EMG_BAND)  # (n, 4)
    emg_tp, emg_af = _pair_mean(emg, bad, TP), _pair_mean(emg, bad, AF)

    # amp_max: largest absolute deviation from the window median over the valid channels
    dev = np.abs(w - np.median(w, axis=2, keepdims=True)).max(axis=2)  # (n, 4)
    dev = np.where(bad, np.nan, dev)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        top = np.nanmax(dev, axis=1)
    amp_max = np.log10(np.maximum(top, 1e-6))

    # alpha_frac: sub-windows of 1 s in which alpha is more than half of the 1-30 Hz power
    sub = w[:, :, : 5 * 128].reshape(n, len(CHANNELS), 5, 128)
    f2, p2 = welch(sub, fs=FS, nperseg=128, noverlap=0, detrend="constant", axis=-1)  # (n, 4, 5, 65)
    a_pow = p2[..., (f2 >= ALPHA_BAND[0]) & (f2 < ALPHA_BAND[1])].sum(-1)
    t_pow = p2[..., (f2 >= TOTAL_BAND[0]) & (f2 < TOTAL_BAND[1])].sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = (a_pow > 0.5 * t_pow).mean(axis=2)  # (n, 4)
    alpha_frac = _pair_mean(frac, bad, TP)

    return np.stack([fr_p2p, sem_pow, emg_tp, emg_af, amp_max, alpha_frac], axis=1).astype(np.float32)


def stream_check(windows: np.ndarray) -> float:
    """Largest difference between the batch computation and one window at a time (inf if NaN patterns differ)."""
    batch = window_events(windows)
    single = np.concatenate([window_events(windows[i:i + 1]) for i in range(len(windows))])
    if not np.array_equal(np.isnan(batch), np.isnan(single)):
        return float("inf")
    ok = ~np.isnan(batch)
    return float(np.abs(batch[ok] - single[ok]).max()) if ok.any() else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--out", type=Path, default=default_events_path())
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="3 recordings, scratch output in C:\\bch\\tests\\SO-022, never a result")
    args = parser.parse_args()
    if args.test:
        args.out = TEST_ROOT / "SO-022" / "muse_events_test.npz"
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
    feats = np.full((len(win["rec"]), len(SIGN_NAMES)), np.nan, dtype=np.float32)
    starts = np.concatenate([[0], np.cumsum(counts)])
    n_rec = 3 if args.test else len(sessions)
    started, spent, done, worst = time.time(), 0.0, 0, 0.0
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
        feats[starts[rec]:starts[rec + 1]] = window_events(windows)
        spent += time.time() - t0
        done += n
        if rec < 3 or rec % 60 == 0:  # batch == one window at a time, on a few windows of some recordings
            worst = max(worst, stream_check(windows[: min(n, 6)]))
        if (rec + 1) % 50 == 0 or rec + 1 == n_rec:
            print(f"  {rec + 1}/{n_rec} recordings, {time.time() - started:.0f} s", flush=True)
    print(f"feature computation: {1000 * spent / max(done, 1):.2f} ms per window (batched numpy; "
          "one window at a time is checked below)", flush=True)
    if worst > STREAM_TOL:
        raise SystemExit(f"batch and single-window computations differ by {worst}; the signs are not window-local")
    print(f"check: batch == one window at a time (max abs difference {worst:.2e})")

    keep = np.arange(len(feats)) if not args.test else np.flatnonzero(win["rec"] < n_rec)
    rec_k, f_k, y_k = win["rec"][keep], feats[keep], win["y"][keep]
    t_k = win["t"][keep]
    first_min = np.zeros(len(keep), bool)
    for r in np.unique(rec_k):
        first_min[np.flatnonzero(rec_k == r)[:FIRST_MINUTE_WINDOWS]] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        thr = np.nanmedian(f_k[first_min], axis=0).astype(np.float32)
    print("thresholds (median of the first minute, all cached recordings): " + ", ".join(
        f"{nm} {v:.3f}" for nm, v in zip(SIGN_NAMES, thr)))

    last_min = y_k < 60
    print("medians (sanity, not a result):  first minute | last pre-onset minute | share of windows at/above the "
          "threshold, first minute / last minute")
    for i, nm in enumerate(SIGN_NAMES):
        a, b = f_k[first_min, i], f_k[last_min, i]
        with np.errstate(invalid="ignore"):
            sa, sb = np.nanmean(a >= thr[i]), np.nanmean(b >= thr[i])
        print(f"  {nm:11s} {np.nanmedian(a):8.3f} {np.nanmedian(b):8.3f}   {sa:5.2f} / {sb:5.2f}")
    print(f"NaN share per sign: " + ", ".join(
        f"{nm} {100 * float(np.isnan(f_k[:, i]).mean()):.2f}%" for i, nm in enumerate(SIGN_NAMES)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rec=rec_k, t=t_k, y=y_k, feat=f_k, names=np.array(SIGN_NAMES), thresholds=thr)
    os.replace(tmp, args.out)
    print(f"wrote {args.out}: {len(keep)} windows x {len(SIGN_NAMES)} signs")


if __name__ == "__main__":
    main()
