"""Gate: do causal spindle / slow-wave events add information beyond the SO-028 bag prediction?

Same bar as the YASA gate (fixed before looking): conditional AUC >= 0.8 for y < 90 within deciles of the bag
prediction. Also: AUCs for y < 40 / y >= 300, and a cross-fitted weighted-L1 stacker + SO-027 table with vs without
the event columns (exploratory). Run from 2026-competition with the main interpreter.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path.cwd() / "scripts"))
import so015_feature_ablation as ab  # noqa: E402
import so027_phase_table as t27  # noqa: E402
from so005_explore_targets import default_data_dir  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402

SCR = Path(r"C:\Users\alext\AppData\Local\Temp\claude\995606d944009b2e\43204f12-de13-4299-91e4-f25ef5064c34\scratchpad")
S = ab.load_setup(default_data_dir(), default_feature_path())
E = np.load(SCR / "events_causal.npz")
assert np.array_equal(E["rec"], S.rec) and np.allclose(E["t"], S.t), "event windows do not match"
z = np.load(Path.cwd().parent / "experiments/results/SO-028/oof_predictions-screen.npz")
bag = {p: z[f"{p}_nearfar_bag_r1"].astype(float) for p in "US"}
coef, rec, y, t = S.scorer.coef, S.rec, S.y, S.t
ph = t27.phase_of(t)
names = [str(n) for n in E["names"]]
F = E["feat"].astype(float)
sp = F[:, :4].sum(1)
sw = F[:, 4:8].sum(1)
spch = (F[:, :4] > 0).sum(1)

# causal context per recording (rows are sorted by recording, then time)
df = pd.DataFrame({"rec": rec, "sp": sp, "sw": sw, "spch": spch})
g = df.groupby("rec", sort=False)
cols = {}
for name, v in (("sp", "sp"), ("sw", "sw")):
    for w in (3, 6, 12):  # 15, 30, 60 s
        cols[f"{name}_last{5 * w}"] = g[v].transform(lambda s, w=w: s.rolling(w, min_periods=1).sum()).to_numpy()
    cum = g[v].cumsum().to_numpy()
    cols[f"{name}_cum"] = cum
    cols[f"{name}_rate_excess60"] = cols[f"{name}_last60"] - cum / (t / 5) * 12
k_idx = g.cumcount().to_numpy()
last_sp = pd.Series(np.where(sp > 0, k_idx, np.nan)).groupby(rec).ffill().to_numpy()
cols["since_sp"] = np.where(np.isnan(last_sp), 600.0, np.minimum(5 * (k_idx - last_sp), 600.0))
last_sw = pd.Series(np.where(sw > 0, k_idx, np.nan)).groupby(rec).ffill().to_numpy()
cols["since_sw"] = np.where(np.isnan(last_sw), 600.0, np.minimum(5 * (k_idx - last_sw), 600.0))
# AASM: an event in the second half of an epoch (window inside the epoch's last 15 s, i.e. phase < 15)
second_half = ph < 15
epoch = ((t - 5) // 30).astype(int)
key = rec * 100000 + epoch
cols["sp_epoch_2nd_half"] = pd.Series(sp * second_half).groupby(key).cumsum().to_numpy()
cols["sw_epoch_2nd_half"] = pd.Series(sw * second_half).groupby(key).cumsum().to_numpy()
cols["spch"] = spch
C = np.column_stack(list(cols.values()))
cnames = list(cols)

near = y < 90
print(f"spindles per window: mean {sp.mean():.3f}; y<40 {sp[y < 40].mean():.3f}, 40-90 {sp[(y >= 40) & (y < 90)].mean():.3f}, "
      f">=300 {sp[y >= 300].mean():.3f}")
print(f"slow waves per window: mean {sw.mean():.3f}; y<40 {sw[y < 40].mean():.3f}, >=300 {sw[y >= 300].mean():.3f}")


def cond_auc(s, target, pred, nq=10):
    qs = np.quantile(pred, np.linspace(0, 1, nq + 1)[1:-1])
    st = np.digitize(pred, qs)
    num = den = 0.0
    for q in range(nq):
        k = st == q
        npos, nneg = target[k].sum(), (~target[k]).sum()
        if npos >= 20 and nneg >= 20 and np.ptp(s[k]) > 0:
            num += roc_auc_score(target[k], s[k]) * npos * nneg
            den += npos * nneg
    return num / den if den else float("nan")


pred = bag["U"]
print("\nconditional AUC within deciles of the bag prediction (protocol U); raw AUC in brackets")
best, bestv = None, -1
for i, n in enumerate(cnames):
    s = C[:, i] if not n.startswith("since") else -C[:, i]
    r = []
    for lab, tg in (("y<40", y < 40), ("y<90", near), ("y>=300", y >= 300)):
        sg = s if lab != "y>=300" else -s
        ca = cond_auc(sg, tg, pred)
        if lab == "y<90" and ca > bestv:
            best, bestv = n, ca
        r.append(f"{lab} {ca:.3f} [{roc_auc_score(tg, sg):.3f}]")
    print(f"  {n:20s} " + "   ".join(r))
print(f"GATE (y<90, best single column {best}): {bestv:.3f} vs bar 0.8 -> {'PASS' if bestv >= 0.8 else 'FAIL'}")

boot = ab.make_boot(S, 5000, 33)
elig_w = S.eligible[rec]


def stacker(base, fw, extra):
    out = {p: base[p].copy() for p in "US"}
    for p in "US":
        X = np.column_stack([base[p], ph, t] + ([extra] if extra is not None else []))
        held = np.ones(len(y), bool) if p == "U" else elig_w
        for j in range(t27.N_CROSS):
            fit, app = held & (fw != j), held & (fw == j)
            m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=0.06,
                                              max_leaf_nodes=15, min_samples_leaf=300, random_state=0)
            m.fit(X[fit], y[fit], sample_weight=coef[fit] / coef[fit].mean())
            out[p][app] = np.clip(m.predict(X[app]), 0, 600)
    return out


def macro(pr):
    return (pr["U"].mean() + pr["S"][S.eligible].mean()) / 2


res = {k: {p: np.zeros(S.n_rec) for p in "US"} for k in ("table", "stacker+table", "stacker+events+table")}
for s in range(3):
    fw = (np.random.default_rng([33, 27, s]).permutation(S.n_sub) % 5)[S.subject_idx][rec]
    outs = {"table": t27.recalibrate(S, bag, True, fw, ph, ph),
            "stacker+table": t27.recalibrate(S, stacker(bag, fw, None), True, fw, ph, ph),
            "stacker+events+table": t27.recalibrate(S, stacker(bag, fw, C), True, fw, ph, ph)}
    for k, o in outs.items():
        for p in "US":
            res[k][p] += S.scorer.per_recording(o[p]) / 3
print("\nmacro W-bMAE (repeat-1 OOF of nearfar_bag, cross-fitted, 3 seeds); exploratory")
for k in res:
    g_ = boot(res["stacker+table"]["U"] - res[k]["U"], res["stacker+table"]["S"] - res[k]["S"])["macro"]
    print(f"  {k:22s} {macro(res[k]):.2f}   vs stacker+table {g_['gain']:+.2f} [{g_['ci'][0]:+.2f},{g_['ci'][1]:+.2f}]")
