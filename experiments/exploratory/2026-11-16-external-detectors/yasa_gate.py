"""Gate for direction B: does causal YASA staging add information beyond the SO-028 bag prediction?

Bar (fixed before looking): conditional AUC >= 0.8 for y < 90 within strata of the current prediction.
Also reported: conditional AUC for y < 40 and y >= 300, and two quick gain estimates (cross-fitted on sleepers,
SO-028 repeat-1 OOF of nearfar_bag): the SO-027 table with a stager-tercile axis, and a weighted-L1 HGB stacker.
Run from 2026-competition with the main interpreter.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path.cwd() / "scripts"))
import so015_feature_ablation as ab  # noqa: E402
import so027_phase_table as t27  # noqa: E402
from so005_explore_targets import default_data_dir  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402

SCR = Path(r"C:\Users\alext\AppData\Local\Temp\claude\995606d944009b2e\43204f12-de13-4299-91e4-f25ef5064c34\scratchpad")
S = ab.load_setup(default_data_dir(), default_feature_path())
Y = np.load(SCR / "yasa_causal.npz")
z = np.load(Path.cwd().parent / "experiments/results/SO-028/oof_predictions-screen.npz")
bag = {p: z[f"{p}_nearfar_bag_r1"].astype(float) for p in "US"}
coef, rec, y, t = S.scorer.coef, S.rec, S.y, S.t
ph = t27.phase_of(t)
onset = S.sessions["n2_onset"].to_numpy(float)
on = np.isclose(np.mod(onset, 30), 0) | np.isclose(np.mod(onset, 30), 30)

# window -> last complete epoch (end <= t)
n_ep = np.bincount(Y["rec"], minlength=S.n_rec)
start = np.r_[0, np.cumsum(n_ep)[:-1]]
e_idx = (np.floor(t / 30 + 1e-9) - 1).astype(int)
ok = (e_idx >= 0) & (e_idx < n_ep[rec])
row = np.where(ok, start[rec] + np.clip(e_idx, 0, None), 0)
P = np.where(ok[:, None, None], Y["proba"][row], np.nan)       # (n, 2 derivations, 5 stages)
stages = [str(s) for s in Y["stages"]]
Pm = np.nanmean(P, axis=1)                                     # mean over the two derivations
sig = {"P(N2)": Pm[:, stages.index("N2")], "P(N1)+P(N2)": Pm[:, stages.index("N1")] + Pm[:, stages.index("N2")],
       "1-P(W)": 1 - Pm[:, stages.index("WAKE")]}
print(f"windows with a stager value: {100 * np.mean(~np.isnan(sig['P(N2)'])):.1f}%; NaN epochs: "
      f"{100 * np.isnan(Y['proba']).any(axis=(1, 2)).mean():.1f}%")


def cond_auc(s, target, pred, nq=10):
    """AUC of s for target within deciles of pred, pooled by pairs."""
    m = ~np.isnan(s)
    qs = np.quantile(pred[m], np.linspace(0, 1, nq + 1)[1:-1])
    st = np.digitize(pred, qs)
    num = den = 0.0
    for q in range(nq):
        k = m & (st == q)
        npos, nneg = target[k].sum(), (~target[k]).sum()
        if npos >= 20 and nneg >= 20:
            a = roc_auc_score(target[k], s[k])
            num += a * npos * nneg
            den += npos * nneg
    return num / den if den else float("nan")


pred = bag["U"]
print("\nconditional AUC within deciles of the bag prediction (protocol U); raw AUC in brackets")
for name, s in sig.items():
    m = ~np.isnan(s)
    row_txt = []
    for lab, tg in (("y<40", y < 40), ("y<90", y < 90), ("y>=300", y >= 300)):
        sg = s if lab != "y>=300" else -s
        raw_auc = roc_auc_score(tg[m], sg[m])
        row_txt.append(f"{lab} {cond_auc(sg, tg, pred):.3f} [{raw_auc:.3f}]")
    print(f"  {name:12s} " + "   ".join(row_txt))
best = max(sig, key=lambda k: cond_auc(sig[k], y < 90, pred))
c90 = cond_auc(sig[best], y < 90, pred)
print(f"GATE (y<90, best signal {best}): {c90:.3f} vs bar 0.8 -> {'PASS' if c90 >= 0.8 else 'FAIL'}")

# ---- quick gain estimates (cross-fitted over sleepers, 3 seeds)
boot = ab.make_boot(S, 5000, 33)
elig_w = S.eligible[rec]


def macro(pr):
    return (pr["U"].mean() + pr["S"][S.eligible].mean()) / 2


def table3(base, extra, fw):
    """SO-027 table with an extra tercile axis of `extra` (cut points from the fitting rows)."""
    out = {p: base[p].copy() for p in "US"}
    for j in range(t27.N_CROSS):
        fitU, fitS = fw != j, (fw != j) & elig_w
        e_fit = np.r_[extra[fitU], extra[fitS]]
        cuts = np.nanquantile(e_fit, [1 / 3, 2 / 3])
        terc = lambda e: np.where(np.isnan(e), 3, np.digitize(e, cuts))  # noqa: E731
        cell = lambda p, m: t27.cells(base[p][m], ph[m]) * 4 + terc(extra[m])  # noqa: E731
        tab = t27.fit_table(np.r_[cell("U", fitU), cell("S", fitS)], np.r_[y[fitU], y[fitS]],
                            np.r_[coef[fitU], coef[fitS]])
        for p in "US":
            a = fw == j
            if p == "S":
                a &= elig_w
            out[p][a] = t27.apply_table(tab, base[p][a], cell(p, a))
    return out


def stacker(base, fw, cols):
    out = {p: base[p].copy() for p in "US"}
    for p in "US":
        X = np.column_stack([base[p], ph, t] + cols)
        held = np.ones(len(y), bool) if p == "U" else elig_w
        for j in range(t27.N_CROSS):
            fit, app = held & (fw != j), held & (fw == j)
            m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=0.06,
                                              max_leaf_nodes=15, min_samples_leaf=300, random_state=0)
            m.fit(X[fit], y[fit], sample_weight=coef[fit] / coef[fit].mean())
            out[p][app] = np.clip(m.predict(X[app]), 0, 600)
    return out


res = {k: {p: np.zeros(S.n_rec) for p in "US"} for k in ("table", "table x stager", "stacker+table",
                                                          "stacker(no stager)+table")}
yc = [Pm[:, i] for i in range(5)] + [P[:, d, i] for d in range(2) for i in (1, 2)]
for s in range(3):
    fw = (np.random.default_rng([33, 27, s]).permutation(S.n_sub) % 5)[S.subject_idx][rec]
    outs = {"table": t27.recalibrate(S, bag, True, fw, ph, ph),
            "table x stager": table3(bag, sig[best], fw)}
    st = stacker(bag, fw, yc)
    outs["stacker+table"] = t27.recalibrate(S, st, True, fw, ph, ph)
    st0 = stacker(bag, fw, [])
    outs["stacker(no stager)+table"] = t27.recalibrate(S, st0, True, fw, ph, ph)
    for k, o in outs.items():
        for p in "US":
            res[k][p] += S.scorer.per_recording(o[p]) / 3
print("\nmacro W-bMAE (repeat-1 OOF of nearfar_bag, cross-fitted, 3 seeds); exploratory")
for k in res:
    g = boot(res["table"]["U"] - res[k]["U"], res["table"]["S"] - res[k]["S"])["macro"]
    print(f"  {k:26s} {macro(res[k]):.2f}   vs table {g['gain']:+.2f} [{g['ci'][0]:+.2f},{g['ci'][1]:+.2f}]")
