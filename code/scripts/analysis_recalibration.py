"""Is the far-bin under-prediction a calibration error (fixable after the fact) or the metric-optimal hedge?

Cross-fitted recalibration of SO-023's n2score out-of-fold predictions (repeat 1): sleepers are split in two
halves; on one half, map prediction (and optionally elapsed time) -> metric-weighted median of the truth in each
cell; apply to the other half. If the model is already metric-optimal given its information, this gains ~0.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "scripts"))
sys.path.insert(0, str(Path.cwd()))
import so015_feature_ablation as ab  # noqa: E402
from so005_explore_targets import default_data_dir  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402

CACHE = Path(r"C:\bch\resume\so021_9a697cdf5fbce776")
S = ab.load_setup(default_data_dir(), default_feature_path())
_, folds = next(fold_stream(S, 1, 5, 33))
oof = {}
for p in "US":
    a = np.zeros(len(S.y))
    for k in range(5):
        te = (folds[p] == k)[S.rec]
        with np.load(CACHE / f"r0_{p}_f{k}.npz") as z:
            a[te] = z["post_n2score"]
    oof[p] = a
coef, y, rec = S.scorer.coef, S.y, S.rec
recs = {"U": np.ones(S.n_rec, bool), "S": S.eligible}


def wmedian(v, w):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return v[o][np.searchsorted(c, c[-1] / 2)]


def macro(pred):
    return np.mean([np.bincount(rec, weights=coef * np.abs(pred[p] - y), minlength=S.n_rec)[recs[p]].mean()
                    for p in "US"])


def recalibrate(pred, cells):
    out = pred.copy()
    rng = np.random.default_rng(7)
    half = rng.permutation(S.n_sub) % 2            # by sleeper: fit on one half, apply to the other
    h = half[S.subject_idx][rec]
    for src in (0, 1):
        fit, app = h == src, h != src
        for c in np.unique(cells):
            f, a = fit & (cells == c), app & (cells == c)
            if a.any() and f.sum() >= 50:
                out[a] = wmedian(y[f], coef[f])
    return out


print(f"n2score as is: {macro(oof):.3f}")
for nq in (10, 20, 40):
    res = {}
    for p in "US":
        qs = np.quantile(oof[p], np.linspace(0, 1, nq + 1)[1:-1])
        res[p] = recalibrate(oof[p], np.digitize(oof[p], qs))
    print(f"recalibrated on {nq} prediction bins: {macro(res):.3f}")
for nq in (10, 20):
    res = {}
    for p in "US":
        qs = np.quantile(oof[p], np.linspace(0, 1, nq + 1)[1:-1])
        tb = np.digitize(S.t, [60, 180, 400, 800])
        res[p] = recalibrate(oof[p], np.digitize(oof[p], qs) * 10 + tb)
    print(f"recalibrated on {nq} prediction bins x 5 elapsed-time bins: {macro(res):.3f}")
# Scale check: would simply stretching far predictions help?
for f in (1.1, 1.25, 1.5):
    res = {p: np.where(oof[p] > 90, np.minimum(90 + (oof[p] - 90) * f, 600), oof[p]) for p in "US"}
    print(f"stretch predictions above 90 s by x{f}: {macro(res):.3f}")
