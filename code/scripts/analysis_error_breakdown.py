"""Exact decomposition of the macro W-bMAE of SO-023's models (repeat 1, from SO-021's saved folds).

W-bMAE(rec) = sum over its windows of coef * |err|, so every split below adds up exactly to the macro score
(macro = (mean over all recordings in U + mean over eligible recordings in S) / 2). Analysis only: no training.
Run from 2026-competition with the .venv python and PYTHONPATH set to it.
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
KEYS = ["constant", "eeg_time_extra", "post_n2score"]
SHOW = {"constant": "constant", "eeg_time_extra": "control", "post_n2score": "n2score"}
BINS = ["[0,40)", "[40,90)", "[90,300)", "[300,600]"]

S = ab.load_setup(default_data_dir(), default_feature_path())
_, folds = next(fold_stream(S, 1, 5, 33))
oof = {p: {k: np.zeros(len(S.y)) for k in KEYS} for p in "US"}
for p in "US":
    for k in range(5):
        te = (folds[p] == k)[S.rec]
        with np.load(CACHE / f"r0_{p}_f{k}.npz") as z:
            for key in KEYS:
                oof[p][key][te] = z[key]

coef, y, rec, b = S.coef if hasattr(S, "coef") else S.scorer.coef, S.y, S.rec, S.bin_idx
onset = S.sessions["n2_onset"].to_numpy(float)
recs = {"U": np.ones(S.n_rec, bool), "S": S.eligible}


def macro_of(contrib_fn):
    """contrib_fn(proto) -> per-window contributions; returns the macro-averaged total."""
    out = 0.0
    for p in "US":
        per_rec = np.bincount(rec, weights=contrib_fn(p), minlength=S.n_rec)
        out += per_rec[recs[p]].mean() / 2
    return out


def contrib(p, key, mask=None):
    c = coef * np.abs(oof[p][key] - y)
    return c if mask is None else c * mask


print("Reconstruction check (repeat 1; SO-021 screen: control 48.0073, n2score 44.5288)")
for key in KEYS:
    print(f"  {SHOW[key]:9s} {macro_of(lambda p: contrib(p, key)):.4f}")

print("\n1. Macro W-bMAE split by true-time bin (seconds of the macro score; columns add up to the total)")
print(f"  {'bin':10s} {'weight share':>12s} " + " ".join(f"{SHOW[k]:>10s}" for k in KEYS) + "   n2score share")
tot = {k: macro_of(lambda p: contrib(p, k)) for k in KEYS}
for i, name in enumerate(BINS):
    m = (b == i).astype(float)
    wshare = macro_of(lambda p: coef * m)  # sum of coef in this bin = its share of each recording's weight
    vals = {k: macro_of(lambda p: contrib(p, k, m)) for k in KEYS}
    print(f"  {name:10s} {100 * wshare:11.1f}% " + " ".join(f"{vals[k]:10.2f}" for k in KEYS)
          + f"   {100 * vals['post_n2score'] / tot['post_n2score']:5.1f}%")
print(f"  {'total':10s} {'':12s} " + " ".join(f"{tot[k]:10.2f}" for k in KEYS))

print("\n2. Signed error per bin (n2score, mean of protocols; negative = predicts too early / too low)")
print(f"  {'bin':10s} {'mean err':>9s} {'median':>8s} {'MAE':>7s} {'% too low':>9s}")
for i, name in enumerate(BINS):
    sel = b == i
    e = np.concatenate([(oof[p]["post_n2score"] - y)[sel & recs[p][rec]] for p in "US"])
    print(f"  {name:10s} {e.mean():9.1f} {np.median(e):8.1f} {np.abs(e).mean():7.1f} {100 * (e < 0).mean():8.1f}%")

print("\n3. By the recording's onset latency (macro seconds contributed; the share of recordings in each group)")
groups = [(0, 180), (180, 600), (600, 1200), (1200, 1e9)]
print(f"  {'onset':12s} {'recs':>5s} {'share':>6s} " + " ".join(f"{SHOW[k]:>10s}" for k in KEYS)
      + "  n2score per-rec mean   bins (n2score: [0,40) [40,90) [90,300) [300,600])")
for lo, hi in groups:
    g = ((onset >= lo) & (onset < hi))[rec].astype(float)
    nrec = int(((onset >= lo) & (onset < hi)).sum())
    vals = {k: macro_of(lambda p: contrib(p, k, g)) for k in KEYS}
    per = np.mean([np.bincount(rec, weights=contrib(p, "post_n2score"), minlength=S.n_rec)
                   [recs[p] & (onset >= lo) & (onset < hi)].mean() for p in "US"])
    bins = [macro_of(lambda p: contrib(p, "post_n2score", g * (b == i))) for i in range(4)]
    label = f"{lo:.0f}-{hi:.0f} s" if hi < 1e8 else f">= {lo:.0f} s"
    print(f"  {label:12s} {nrec:5d} {100 * nrec / S.n_rec:5.1f}% " + " ".join(f"{vals[k]:10.2f}" for k in KEYS)
          + f"  {per:10.1f}             " + " ".join(f"{x:6.2f}" for x in bins))

print("\n4. Seen / unseen (n2score)")
for p, label in (("U", "unseen (U)"), ("S", "seen (S)")):
    per = np.bincount(rec, weights=contrib(p, "post_n2score"), minlength=S.n_rec)[recs[p]]
    srt = np.sort(per)[::-1]
    print(f"  {label:11s} mean {per.mean():6.2f}; worst 10% of recordings carry {100 * srt[: len(srt) // 10].sum() / srt.sum():.0f}% "
          f"of the error; median recording {np.median(per):.1f}")

print("\n5. Headroom (n2score, macro seconds): the score if one bin's error were halved / removed")
for i, name in enumerate(BINS):
    m = (b == i).astype(float)
    part = macro_of(lambda p: contrib(p, "post_n2score", m))
    print(f"  {name:10s} halved -> {tot['post_n2score'] - part / 2:6.2f}; removed -> {tot['post_n2score'] - part:6.2f}")

print("\n6. Far bins: n2score prediction against the truth (mean of protocols)")
for i in (2, 3):
    sel = b == i
    pr = np.concatenate([oof[p]["post_n2score"][sel & recs[p][rec]] for p in "US"])
    tr = np.concatenate([y[sel & recs[p][rec]] for p in "US"])
    qs = np.percentile(pr, [10, 25, 50, 75, 90])
    print(f"  {BINS[i]:10s} truth median {np.median(tr):5.0f}; prediction percentiles 10/25/50/75/90: "
          + " ".join(f"{q:5.0f}" for q in qs))
sel = y >= 599.9
pr = np.concatenate([oof[p]["post_n2score"][sel & recs[p][rec]] for p in "US"])
print(f"  windows with truth clipped at 600 (onset >= 600 s ahead): {int(sel.sum())}; prediction median "
      f"{np.median(pr):.0f}, 90th percentile {np.percentile(pr, 90):.0f}")
tt = S.t
for lo, hi in ((0, 60), (60, 300), (300, 900), (900, 1e9)):
    s2 = sel & (tt > lo) & (tt <= hi)
    if s2.any():
        pr = np.concatenate([oof[p]["post_n2score"][s2 & recs[p][rec]] for p in "US"])
        print(f"    elapsed {lo:.0f}-{hi if hi < 1e8 else 'end'} s: {int(s2.sum()):5d} windows, prediction median {np.median(pr):4.0f}")
