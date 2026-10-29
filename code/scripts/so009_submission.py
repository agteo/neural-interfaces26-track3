"""SO-009 submission: streaming EEG band-power features + gradient-boosted trees.

Self-contained: this file is copied unchanged to ``submission.py`` inside the
Codabench ZIP, so it imports nothing from our own scripts (only numpy, scipy,
torch and the organizers' ``benchmark_utils``).

What it does, one 5 s window at a time (the evaluator calls ``predict`` with
``B = 1``, in time order, on a fresh copy of the model with ``reset_state()``
called first):

1. per-window log band power (delta, theta, alpha, sigma, beta) per channel, the
   channel means, three band ratios and an amplitude indicator: 29 features
   (the same computation as ``so008_extract_features.py``);
2. backward-looking context kept as state: exponential moving averages (30 s and
   120 s half-life), the difference of the channel-averaged features to the
   recording's own first-minute baseline, and the EMA30 - EMA120 trend: 105
   features (the same as ``so008_countdown_experiment.causal_features``);
3. optionally elapsed time (window end and its log);
4. the gradient-boosted trees, exported to plain arrays at build time and
   evaluated here with numpy (no scikit-learn, no pickle, so nothing depends on
   the worker's scikit-learn version);
5. the prediction is clipped to [0, 600] seconds.

No feature uses a later window or the recording length.
"""

import json
import warnings

import numpy as np
import torch
from scipy.signal import welch

from benchmark_utils.base_solver import CompetSolver

FS = 128
WIN_S = 5.0
CAP_S = 600.0
BANDS = (("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0),
         ("sigma", 13.0, 16.0), ("beta", 16.0, 30.0))
HALF_LIVES_S = (30.0, 120.0)
BASELINE_WINDOWS = 12          # first minute
N_FEAT = 29
AGG = np.arange(20, 29)        # mean_* (5), ratios (3), amplitude (1)


def window_features(windows):
    """(n, 4, 640) microvolt windows -> (n, 29) float32 features."""
    n = len(windows)
    freqs, psd = welch(windows, fs=FS, nperseg=256, noverlap=128, detrend="constant", axis=-1)
    df = freqs[1] - freqs[0]
    band = np.stack([psd[:, :, (freqs >= lo) & (freqs < hi)].sum(-1) * df
                     for _, lo, hi in BANDS], axis=-1)  # (n, 4, 5)
    log_band = np.log10(np.maximum(band, 1e-6))
    std = windows.std(axis=2)
    bad = (std == 0) | ~np.isfinite(windows).all(axis=2)
    log_band[bad] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean_band = np.nanmean(log_band, axis=1)
        theta_alpha = mean_band[:, 1] - mean_band[:, 2]
        delta_beta = mean_band[:, 0] - mean_band[:, 4]
        sigma_alpha = mean_band[:, 3] - mean_band[:, 2]
        log_std = np.where(bad, np.nan, np.log10(np.maximum(std, 1e-6)))
        amp = np.nanmedian(log_std, axis=1)
    return np.concatenate([log_band.reshape(n, -1), mean_band, theta_alpha[:, None],
                           delta_beta[:, None], sigma_alpha[:, None], amp[:, None]],
                          axis=1).astype(np.float32)


class TreeEnsemble:
    """Gradient-boosted regression trees as flat arrays, evaluated with numpy/Python."""

    def __init__(self, arrays):
        self.baseline = float(arrays["baseline"])
        self.roots = [int(v) for v in arrays["roots"]]
        self.feature = arrays["feature"].astype(np.int64).tolist()
        self.threshold = arrays["threshold"].astype(np.float64).tolist()
        self.left = arrays["left"].astype(np.int64).tolist()
        self.right = arrays["right"].astype(np.int64).tolist()
        self.value = arrays["value"].astype(np.float64).tolist()
        self.missing_left = arrays["missing_left"].astype(bool).tolist()
        self.is_leaf = arrays["is_leaf"].astype(bool).tolist()

    def predict_row(self, x):
        """x: sequence of floats (NaN allowed). Returns the raw prediction."""
        total = self.baseline
        feature, threshold = self.feature, self.threshold
        left, right, is_leaf = self.left, self.right, self.is_leaf
        missing_left, value = self.missing_left, self.value
        for node in self.roots:
            while not is_leaf[node]:
                v = x[feature[node]]
                if v != v:                       # NaN
                    go_left = missing_left[node]
                else:
                    go_left = v <= threshold[node]
                node = left[node] if go_left else right[node]
            total += value[node]
        return total


class StreamingEEGBoost:
    """Causal feature state + tree ensemble: ``predict(X)`` for one window at a time."""

    def __init__(self, trees, with_time=False):
        self.trees = trees
        self.with_time = with_time
        self.alphas = [1 - 0.5 ** (WIN_S / hl) for hl in HALF_LIVES_S]
        self.reset_state()

    def reset_state(self):
        self.n = 0
        self.ema = [np.full(N_FEAT, np.nan, dtype=np.float32) for _ in self.alphas]
        self.base_sum = np.zeros(len(AGG), dtype=np.float32)
        self.base_cnt = np.zeros(len(AGG), dtype=np.int64)
        self.base = None

    @staticmethod
    def _ema_step(cur, x, a):
        ok = ~np.isnan(x)
        first = ok & np.isnan(cur)
        cur = np.where(first, x, cur)
        return np.where(ok & ~first, (1 - a) * cur + a * x, cur)

    def step(self, window):
        """Consume one (4, 640) window; return the model's feature row (float32)."""
        feat = window_features(np.asarray(window)[None])[0]
        self.ema = [self._ema_step(cur, feat, a) for cur, a in zip(self.ema, self.alphas)]
        if self.n < BASELINE_WINDOWS:               # running mean over the first minute
            xa = feat[AGG]
            valid = ~np.isnan(xa)
            self.base_sum = self.base_sum + np.where(valid, xa, 0.0)
            self.base_cnt = self.base_cnt + valid
            with np.errstate(invalid="ignore", divide="ignore"):
                run_mean = np.where(self.base_cnt > 0,
                                    self.base_sum / np.maximum(self.base_cnt, 1), np.nan)
            if self.n == BASELINE_WINDOWS - 1:
                self.base = run_mean                # frozen from here on
            base = run_mean
        else:
            base = self.base
        rel_base = (self.ema[0][AGG] - base).astype(np.float32)
        trend = self.ema[0][AGG] - self.ema[1][AGG]
        parts = [feat, self.ema[0], self.ema[1], rel_base, trend]
        if self.with_time:
            t = WIN_S * (self.n + 1)
            parts.append(np.array([t, np.log(t)], dtype=np.float32))
        self.n += 1
        return np.concatenate(parts).astype(np.float32)

    def predict(self, X):
        x = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
        out = []
        for window in x:                            # B = 1 in streamed evaluation
            row = self.step(window).astype(np.float64)
            out.append(min(max(self.trees.predict_row(row), 0.0), CAP_S))
        return torch.tensor(out, dtype=torch.float32)


class Solver(CompetSolver):

    name = "SO-009-EEG-boosting"

    def load_model(self, meta):
        folder = meta["submission_dir"]
        config = json.loads((folder / "config.json").read_text())
        with np.load(folder / "trees.npz") as z:
            trees = TreeEnsemble({k: z[k] for k in z.files})
        return StreamingEEGBoost(trees, with_time=bool(config["with_time"]))
