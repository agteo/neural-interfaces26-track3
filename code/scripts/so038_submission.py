"""SO-038 submission: 0.5 * causal GRU + 0.5 * SO-035 trees, both trained on randomly start-cut streams (SO-037 `blend_aug_nt`).

Self-contained: this file is copied unchanged to ``submission.py`` inside the Codabench ZIP, so
it imports nothing from our own scripts (only numpy, scipy, torch and the organizers'
``benchmark_utils``).

It is the SO-024 model minus its two elapsed-time columns (so 225 + 6 = 231 columns; the trees were trained on the
uncut streams plus two randomly start-cut copies of each, SO-034). It is the SO-017 model (227 columns) plus six columns built
from an N2-likeness score, 233 columns in all:

    [227 columns of so017_submission]                                             227 columns
    [n2s, n2s_ema10, n2s_ema30, n2s_max60, n2s_ema30_minus_base, n2s_ema10_minus_ema30]   6 columns

The score is the logit of a second boosted-tree model (100 trees) on the 53 instantaneous
columns of the current window (29 band-power + 24 SO-016 features), no context and no time. It
was trained to separate EEG recorded after the first N2 epoch from EEG recorded at least 90 s
before it (SO-021 / SO-023). The post-onset EEG is used only at training time; at inference the
score of a window depends on that window alone and the six columns on the scores of that window
and earlier ones. Probabilities were clipped to [1e-4, 1 - 1e-4] before the logit, which is a clip
of the raw tree output at +-log((1 - 1e-4) / 1e-4).

The evaluator calls ``predict`` with ``B = 1``, in time order, on a fresh copy of the model with
``reset_state()`` called first (this clears the score state too). No feature uses a later window
or the recording length. Both tree ensembles are exported to plain arrays at build time and
evaluated with numpy (no scikit-learn, no pickle). The prediction is clipped to [0, 600] seconds.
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
N_CH = 4
BANDS = (("delta", 0.5, 4.0), ("theta", 4.0, 8.0), ("alpha", 8.0, 13.0),
         ("sigma", 13.0, 16.0), ("beta", 16.0, 30.0))
HALF_LIVES_S = (30.0, 120.0)
BASELINE_WINDOWS = 12          # first minute
N_BASE = 29
AGG_BASE = np.arange(20, 29)   # mean_* (5), ratios (3), amplitude (1)
N_EXTRA = 24
AGG_EXTRA = np.arange(N_EXTRA)  # every extra feature is a mean_* or lr_* aggregate
FINE = [(0.5, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 10.5), (10.5, 13.0),
        (13.0, 16.0), (16.0, 20.0), (20.0, 30.0)]
BURST = ((0.5, 4.0), (8.0, 13.0), (13.0, 16.0))  # delta, alpha, sigma


def window_features(windows):
    """(n, 4, 640) microvolt windows -> (n, 29) float32 band-power features (as SO-008)."""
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


def _logband(psd, freqs, lo, hi):
    df = freqs[1] - freqs[0]
    return np.log10(np.maximum(psd[..., (freqs >= lo) & (freqs < hi)].sum(-1) * df, 1e-6))


def window_extra(windows):
    """(n, 4, 640) microvolt windows -> (n, 24) float32 features (as so016_extract_features)."""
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

    sub = windows[:, :, : 5 * 128].reshape(n, N_CH, 5, 128)
    f2, p2 = welch(sub, fs=FS, nperseg=128, noverlap=0, detrend="constant", axis=-1)
    burst = [over_channels(_logband(p2, f2, lo, hi).std(axis=2)) for lo, hi in BURST]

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


class ContextState:
    """Causal context of one feature block: EMAs at 30 s and 120 s, minus first-minute baseline, trend."""

    def __init__(self, n_feat, agg):
        self.n_feat = n_feat
        self.agg = agg
        self.alphas = [1 - 0.5 ** (WIN_S / hl) for hl in HALF_LIVES_S]
        self.reset()

    def reset(self):
        self.n = 0
        self.ema = [np.full(self.n_feat, np.nan, dtype=np.float32) for _ in self.alphas]
        self.base_sum = np.zeros(len(self.agg), dtype=np.float32)
        self.base_cnt = np.zeros(len(self.agg), dtype=np.int64)
        self.base = None

    @staticmethod
    def _ema_step(cur, x, a):
        ok = ~np.isnan(x)
        first = ok & np.isnan(cur)
        cur = np.where(first, x, cur)
        return np.where(ok & ~first, (1 - a) * cur + a * x, cur)

    def step(self, feat):
        """Consume one window's features; return [feat, ema30, ema120, minus_baseline, trend]."""
        self.ema = [self._ema_step(cur, feat, a) for cur, a in zip(self.ema, self.alphas)]
        if self.n < BASELINE_WINDOWS:               # running mean over the first minute
            xa = feat[self.agg]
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
        rel_base = (self.ema[0][self.agg] - base).astype(np.float32)
        trend = self.ema[0][self.agg] - self.ema[1][self.agg]
        self.n += 1
        return [feat, self.ema[0], self.ema[1], rel_base, trend]


LOGIT_CLIP = float(np.log((1 - 1e-4) / 1e-4))   # SO-021's probability clip P_CLIP = 1e-4, as a logit clip
SCORE_HALF_LIVES_S = (10.0, 30.0)
SCORE_WINDOWS = 12                               # 60 s for the running maximum
N_FEATURES = 231


class ScoreState:
    """Six causal columns of the N2-likeness logit (as ``so021_post_onset.score_context``)."""

    def __init__(self):
        self.alphas = [1 - 0.5 ** (WIN_S / hl) for hl in SCORE_HALF_LIVES_S]
        self.reset()

    def reset(self):
        self.n = 0
        self.ema10 = self.ema30 = 0.0
        self.recent = []
        self.total = 0.0
        self.base = 0.0

    def step(self, x):
        a10, a30 = self.alphas
        if self.n == 0:                              # the EMAs start at the first value
            self.ema10 = self.ema30 = x
        else:
            self.ema10 = (1 - a10) * self.ema10 + a10 * x
            self.ema30 = (1 - a30) * self.ema30 + a30 * x
        self.recent.append(x)
        if len(self.recent) > SCORE_WINDOWS:
            self.recent.pop(0)
        self.total += x
        if self.n < BASELINE_WINDOWS:                # running mean of the first minute, then frozen
            self.base = self.total / (self.n + 1)
        self.n += 1
        return np.array([x, self.ema10, self.ema30, max(self.recent),
                         self.ema30 - self.base, self.ema10 - self.ema30], dtype=np.float32)


class StreamingN2Score:
    """Causal feature state + score state + two tree ensembles: ``predict(X)`` for one window at a time."""

    def __init__(self, reg_trees, clf_trees):
        self.reg_trees = reg_trees
        self.clf_trees = clf_trees
        self.reset_state()

    def reset_state(self):
        self.n = 0
        self.base_ctx = ContextState(N_BASE, AGG_BASE)
        self.extra_ctx = ContextState(N_EXTRA, AGG_EXTRA)
        self.score = ScoreState()
        self.inst = None

    def step(self, window):
        """Consume one (4, 640) window; return the model's 231-column feature row (float32)."""
        w = np.asarray(window, dtype=np.float64)[None]
        inst_base = window_features(w)[0]
        inst_extra = window_extra(w)[0]
        base_parts = self.base_ctx.step(inst_base)
        extra_parts = self.extra_ctx.step(inst_extra)
        self.n += 1
        raw = np.concatenate([inst_base, inst_extra]).astype(np.float64).tolist()
        self.inst = np.asarray(raw, dtype=np.float64)   # the 53 instantaneous columns (the GRU's input)
        logit = min(max(self.clf_trees.predict_row(raw), -LOGIT_CLIP), LOGIT_CLIP)
        score = self.score.step(logit)
        parts = base_parts + extra_parts + [score]   # no elapsed-time columns (SO-034 `aug_nt`)
        return np.concatenate(parts).astype(np.float32)

    def predict(self, X):
        x = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
        out = []
        for window in x:                            # B = 1 in streamed evaluation
            row = self.step(window).astype(np.float64)
            out.append(min(max(self.reg_trees.predict_row(row), 0.0), CAP_S))
        return torch.tensor(out, dtype=torch.float32)


N_INST = 53


class GRUStep:
    """One network: Linear -> GELU -> GRU cell -> countdown head, stepped one window at a time (CPU, float32)."""

    def __init__(self, state, hidden):
        self.hidden = hidden
        self.inp = torch.nn.Linear(N_INST, hidden)
        self.gru = torch.nn.GRU(hidden, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 1)
        self.inp.load_state_dict({"weight": state["inp.weight"], "bias": state["inp.bias"]})
        self.gru.load_state_dict({k[4:]: v for k, v in state.items() if k.startswith("gru.")})
        self.head.load_state_dict({"weight": state["head.weight"], "bias": state["head.bias"]})
        for m in (self.inp, self.gru, self.head):
            m.eval()
        self.h = None

    def reset(self):
        self.h = torch.zeros(1, 1, self.hidden)

    @torch.no_grad()
    def step(self, z):
        """z: float32 tensor (N_INST,). Returns the countdown in seconds (before clipping)."""
        x = torch.nn.functional.gelu(self.inp(z))[None, None]
        out, self.h = self.gru(x, self.h)
        return float(CAP_S * torch.sigmoid(self.head(out[0, 0]))[0])


class StreamingBlend(StreamingN2Score):
    """Trees (231 columns) + GRU networks on the 53 instantaneous columns; the prediction is their 0.5 / 0.5 average."""

    def __init__(self, reg_trees, clf_trees, nets, mu, sd):
        self.nets, self.mu, self.sd = nets, mu, sd
        super().__init__(reg_trees, clf_trees)

    def reset_state(self):
        super().reset_state()
        for net in self.nets:
            net.reset()

    def predict(self, X):
        x = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
        out = []
        for window in x:                            # B = 1 in streamed evaluation
            row = self.step(window).astype(np.float64)
            tree = min(max(self.reg_trees.predict_row(row), 0.0), CAP_S)
            z = np.clip(np.nan_to_num((self.inst - self.mu) / self.sd, nan=0.0), -8.0, 8.0)
            z = torch.from_numpy(z.astype(np.float32))
            gru = min(max(float(np.mean([net.step(z) for net in self.nets])), 0.0), CAP_S)
            out.append(min(max(0.5 * gru + 0.5 * tree, 0.0), CAP_S))
        return torch.tensor(out, dtype=torch.float32)


class Solver(CompetSolver):

    name = "SO-038-EEG-GRU-trees-cutaug-blend"

    def load_model(self, meta):
        folder = meta["submission_dir"]
        torch.set_num_threads(1)
        with np.load(folder / "trees.npz") as z:
            reg = TreeEnsemble({k[4:]: z[k] for k in z.files if k.startswith("reg_")})
            clf = TreeEnsemble({k[4:]: z[k] for k in z.files if k.startswith("clf_")})
        config = json.loads((folder / "config.json").read_text())
        assert config["n_features"] == N_FEATURES and config["n_inst"] == N_INST, config
        with np.load(folder / "scaler.npz") as z:
            mu, sd = z["mu"].astype(np.float64), z["sd"].astype(np.float64)
        weights = torch.load(folder / "gru.pt", map_location="cpu", weights_only=True)
        nets = [GRUStep(state, config["hidden"]) for state in weights]
        return StreamingBlend(reg, clf, nets, mu, sd)
