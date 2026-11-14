"""Why is post_n2score worse than the constant in [0,40)? (repeat 1, SO-025 screen out-of-fold predictions)

All numbers are seconds of the macro W-bMAE (exact decomposition: per-recording W-bMAE = sum coef*|err|), unless
stated. Run from 2026-competition with the .venv python.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd() / "scripts"))
sys.path.insert(0, str(Path.cwd()))
import so015_feature_ablation as ab  # noqa: E402
from so005_explore_targets import default_data_dir  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402

RES = Path.cwd().parent / "experiments" / "results" / "SO-025"
S = ab.load_setup(default_data_dir(), default_feature_path())
z = np.load(RES / "oof_predictions-screen.npz")
assert np.array_equal(z["rec"], S.rec)
P = {p: {k: z[f"{p}_{k}_r1"].astype(float) for k in ("post_n2score", "constant", "n2_nearfar")} for p in "US"}
sc = np.load(RES / "stage0_scores.npz")
pre = ~sc["is_post"]
n2 = sc["n2"][pre]          # stage-0 cross-fitted N2 logit (subject-grouped), aligned with S rows
assert np.allclose(sc["t"][pre], S.t)
coef, y, rec, b, t = S.scorer.coef, S.y, S.rec, S.bin_idx, S.t
onset = S.sessions["n2_onset"].to_numpy(float)
recs = {"U": np.ones(S.n_rec, bool), "S": S.eligible}
near = b == 0


def macro(fn):
    return sum(np.bincount(rec, weights=fn(p), minlength=S.n_rec)[recs[p]].mean() / 2 for p in "US")


def c(p, k, mask=1.0):
    return coef * np.abs(P[p][k] - y) * mask


print(f"constant value: U {np.unique(P['U']['constant'])[:3]}, S {np.unique(P['S']['constant'])[:3]}")
tot = {k: macro(lambda p: c(p, k)) for k in ("post_n2score", "constant")}
nb = {k: macro(lambda p: c(p, k, near)) for k in ("post_n2score", "constant")}
print(f"total: model {tot['post_n2score']:.2f}, constant {tot['constant']:.2f}")
print(f"[0,40) part: model {nb['post_n2score']:.2f}, constant {nb['constant']:.2f}  (excess {nb['post_n2score'] - nb['constant']:+.2f})")

# share of the [0,40) weight by recording type: recordings whose onset is so early that [0,40) is (almost) all they have
print("\n1. [0,40) part by onset latency of the recording (macro s; recordings in group)")
groups = [(0, 45), (45, 95), (95, 180), (180, 300), (300, 600), (600, 1200), (1200, 1e9)]
for lo, hi in groups:
    g = ((onset >= lo) & (onset < hi))[rec].astype(float)
    m, k = (macro(lambda p: c(p, key, near * g)) for key in ("post_n2score", "constant"))
    nr = int(((onset >= lo) & (onset < hi)).sum())
    print(f"  onset {lo:5.0f}-{hi if hi < 1e8 else 'inf':>5}: {nr:3d} recs  model {m:5.2f}  constant {k:5.2f}  excess {m - k:+5.2f}")

print("\n2. [0,40) part by the model's prediction (macro s; share of [0,40) coef weight)")
wsum = macro(lambda p: coef * near)
for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 90), (90, 150), (150, 1e9)):
    sel = lambda p: near * (P[p]["post_n2score"] >= lo) * (P[p]["post_n2score"] < hi)  # noqa: E731
    share = macro(lambda p: coef * sel(p)) / wsum
    m, k = (macro(lambda p: c(p, key, sel(p))) for key in ("post_n2score", "constant"))
    print(f"  pred {lo:4.0f}-{hi if hi < 1e8 else 'inf':>4}: weight {100 * share:5.1f}%  model {m:5.2f}  constant {k:5.2f}  excess {m - k:+5.2f}")

print("\n3. [0,40) part by elapsed time in the recording at the window")
for lo, hi in ((0, 60), (60, 120), (120, 300), (300, 600), (600, 1e9)):
    g = ((t >= lo) & (t < hi)).astype(float)
    share = macro(lambda p: coef * near * g) / wsum
    m, k = (macro(lambda p: c(p, key, near * g)) for key in ("post_n2score", "constant"))
    print(f"  t {lo:4.0f}-{hi if hi < 1e8 else 'inf':>4}: weight {100 * share:5.1f}%  model {m:5.2f}  constant {k:5.2f}  excess {m - k:+5.2f}")

print("\n4. [0,40) windows: signed error and prediction by true time (mean of protocols)")
for lo in range(0, 40, 5):
    sel = near & (y >= lo) & (y < lo + 5)
    e = np.concatenate([(P[p]["post_n2score"] - y)[sel & recs[p][rec]] for p in "US"])
    pr = np.concatenate([P[p]["post_n2score"][sel & recs[p][rec]] for p in "US"])
    print(f"  y {lo:2d}-{lo + 5:2d}: n {sel.sum():5d}  pred median {np.median(pr):5.1f}  p75 {np.percentile(pr, 75):5.1f}  "
          f"p90 {np.percentile(pr, 90):5.1f}  mean err {e.mean():+6.1f}")

print("\n5. Per recording: [0,40) bin error of the model vs the constant")
for p in "US":
    m = np.bincount(rec, weights=c(p, "post_n2score", near), minlength=S.n_rec)[recs[p]]
    k = np.bincount(rec, weights=c(p, "constant", near), minlength=S.n_rec)[recs[p]]
    d = m - k
    srt = np.sort(d)[::-1]
    pos = srt[srt > 0]
    print(f"  {p}: model worse in {100 * (d > 0).mean():.0f}% of recordings; the worst 10% of recordings carry "
          f"{100 * srt[: len(srt) // 10].sum() / pos.sum():.0f}% of the positive excess; net excess {d.mean():+.2f}")

print("\n6. 'Missed' approach: [0,40) windows predicted >= 90 s, vs [0,40) windows predicted < 40")
for p in "U":
    pr = P[p]["post_n2score"]
    miss, hit = near & (pr >= 90), near & (pr < 40)
    print(f"  N2 logit (stage 0): missed median {np.median(n2[miss]):+.2f}, hit median {np.median(n2[hit]):+.2f}; "
          f"far windows (y>=300) median {np.median(n2[y >= 300]):+.2f}")
    print(f"  elapsed t: missed median {np.median(t[miss]):.0f} s, hit median {np.median(t[hit]):.0f} s")
    print(f"  onset of their recording: missed median {np.median(onset[rec[miss]]):.0f} s, hit {np.median(onset[rec[hit]]):.0f} s")
    # per recording: is a 'missed' recording missed throughout its [0,40) bin?
    rr = np.unique(rec[near])
    frac = np.array([(pr[near & (rec == r)] >= 90).mean() for r in rr])
    print(f"  recordings by share of [0,40) windows predicted >= 90 s: none {100 * (frac == 0).mean():.0f}%, "
          f"some {100 * ((frac > 0) & (frac < 1)).mean():.0f}%, all {100 * (frac == 1).mean():.0f}%")
    nmax = np.array([n2[near & (rec == r)].max() for r in rr])
    print(f"  max N2 logit in the [0,40) bin: recordings fully missed median {np.median(nmax[frac == 1]):+.2f}, "
          f"never missed {np.median(nmax[frac == 0]):+.2f}")

print("\n7. Oracle bounds (what fixing [0,40) alone could give; not achievable, they use the truth)")
for cval in (20, 25, 30):
    fix = {p: np.where(near, np.minimum(P[p]["post_n2score"], cval), P[p]["post_n2score"]) for p in "US"}
    print(f"  clip [0,40) predictions to <= {cval}: {macro(lambda p: coef * np.abs(fix[p] - y)):.2f}")
fix = {p: np.where(near & (P[p]["post_n2score"] >= 90), 30.0, P[p]["post_n2score"]) for p in "US"}
print(f"  replace only the missed (>= 90) [0,40) predictions by 30: {macro(lambda p: coef * np.abs(fix[p] - y)):.2f}")

print("\n8. The cost side: if every window predicted >= 90 were set to 30, all bins")
fix = {p: np.where(P[p]["post_n2score"] >= 90, 30.0, P[p]["post_n2score"]) for p in "US"}
print(f"  {macro(lambda p: coef * np.abs(fix[p] - y)):.2f}  (vs {tot['post_n2score']:.2f})")
