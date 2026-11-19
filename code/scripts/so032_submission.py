"""SO-032 submission: streaming causal GRU over 53 instantaneous EEG features + an elapsed-time phase table.

Self-contained: this file is copied unchanged to ``submission.py`` inside the Codabench ZIP, so
it imports nothing from our own scripts (only numpy, scipy, torch and the organizers'
``benchmark_utils``).

Per 5 s window (the evaluator calls ``predict`` with ``B = 1``, in time order, on a fresh copy of the model with
``reset_state()`` called first):

  1. 53 instantaneous features of that window alone (29 band-power + 24 richer features; no context);
  2. z-score with the training recordings' pre-onset statistics (NaN -> 0, clipped at +-8) and append
     log(t), t = 5 s * (windows seen since ``reset_state``);
  3. a causal GRU (Linear -> GELU -> GRU(128)) carries a 128-float state; three networks (three seeds) are run and
     their countdown heads (600 * sigmoid) averaged;
  4. the average is clipped to [0, 600] and passed through a lookup table (prediction bin x (-t) mod 30 s phase)
     fitted on out-of-fold predictions of the training recordings; cells the table does not hold keep the value.

The networks were trained with a second head (N2-likeness, supervised on the post-onset EEG of the training
recordings); that head is not used at inference and its weights are not shipped. No feature uses a later window or
the recording length. The phase is derived from the window count since ``reset_state`` (the evaluator's windows
start at the recording start and step by 5 s).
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
N_EXTRA = 24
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


N_INST = 53
N_IN = N_INST + 1
EPOCH_S = 30.0
PHASE_STEP = 5.0
N_PHASE = int(EPOCH_S / PHASE_STEP)
PRED_EDGES = np.r_[np.arange(5, 90, 5), np.arange(90, 180, 15), np.arange(180, 300, 30), 300, 400].astype(float)


class GRUStep:
    """One network: Linear -> GELU -> GRU cell -> countdown head, stepped one window at a time (CPU, float32)."""

    def __init__(self, state, hidden):
        self.hidden = hidden
        self.inp = torch.nn.Linear(N_IN, hidden)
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
        """z: float32 tensor (N_IN,). Returns the countdown in seconds (before clipping)."""
        x = torch.nn.functional.gelu(self.inp(z))[None, None]
        out, self.h = self.gru(x, self.h)
        return float(CAP_S * torch.sigmoid(self.head(out[0, 0]))[0])


def cell_of(pred, phase):
    b = int(np.searchsorted(PRED_EDGES, pred, side="right")) * N_PHASE
    return b + min(int(np.floor(phase / PHASE_STEP + 1e-9)), N_PHASE - 1)


class StreamingGRU:
    """Features + GRU state + phase table: ``predict(X)`` for one window at a time."""

    def __init__(self, nets, mu, sd, table):
        self.nets, self.mu, self.sd, self.table = nets, mu, sd, table
        self.reset_state()

    def reset_state(self):
        self.n = 0
        for net in self.nets:
            net.reset()

    def step(self, window):
        """Consume one (4, 640) window; return (raw network average, tabled prediction) in seconds."""
        w = np.asarray(window, dtype=np.float64)[None]
        inst = np.concatenate([window_features(w)[0], window_extra(w)[0]]).astype(np.float64)
        t = WIN_S * (self.n + 1)
        self.n += 1
        z = np.clip(np.nan_to_num((inst - self.mu) / self.sd, nan=0.0), -8.0, 8.0)
        z = torch.from_numpy(np.concatenate([z, [np.log(t)]]).astype(np.float32))
        raw = float(np.mean([net.step(z) for net in self.nets]))
        raw = min(max(raw, 0.0), CAP_S)
        phase = (-t) % EPOCH_S
        return raw, self.table.get(cell_of(raw, phase), raw)

    def predict(self, X):
        x = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
        out = [self.step(window)[1] for window in x]       # B = 1 in streamed evaluation
        return torch.tensor(out, dtype=torch.float32)


class Solver(CompetSolver):

    name = "SO-032-EEG-GRU-phase-table"

    def load_model(self, meta):
        folder = meta["submission_dir"]
        torch.set_num_threads(1)
        config = json.loads((folder / "config.json").read_text())
        assert config["n_inst"] == N_INST, config
        with np.load(folder / "scaler.npz") as z:
            mu, sd = z["mu"].astype(np.float64), z["sd"].astype(np.float64)
        weights = torch.load(folder / "gru.pt", map_location="cpu", weights_only=True)
        nets = [GRUStep(state, config["hidden"]) for state in weights]
        table = {int(k): float(v) for k, v in json.loads((folder / "table.json").read_text()).items()}
        return StreamingGRU(nets, mu, sd, table)
