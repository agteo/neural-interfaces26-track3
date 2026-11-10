"""SO-021: does the EEG recorded after the first N2 epoch help predict the approach to it?

Every public recording continues 300 s past its first N2 epoch; those ~32,400 windows were never
used. Two ways to use them, both at training time only (the record SO-021 has the rationale and the
pre-registered rule):

    eeg_time_extra   control: the SO-016 regressor (227 columns), reproduced to 1e-6
    post_n2score     control + 6 columns from an "N2-likeness" score (below); same rows and target
    post_signed      the same 227 columns; training rows also include the post-onset windows of the
                     training recordings, with the signed target onset - t (negative after onset)
    post_both        both changes: the primary comparison

The score: a binary HistGradientBoostingClassifier on the 53 instantaneous columns (no context, no
time) separates post-onset windows (1) from pre-onset windows with >= 90 s remaining (0); windows
with 0-90 s remaining are not used to fit it. Each recording gives equal total weight to each of
its classes. Inside every outer training set the scores of the training rows are out-of-fold
(5 inner folds grouped like the outer protocol: by sleeper in U, by recording in S); the held-out
fold is scored by a classifier fitted on the whole outer training set. The regressor gets six
causal columns of the logit: current, 10 s EMA, 30 s EMA, max over the last 60 s, 30 s EMA minus
the first-minute mean, 10 s EMA minus 30 s EMA. The context runs over the whole stream (pre and post
together, as in deployment); the script checks that the pre-onset values do not depend on any
later window.

Signed target weights: the post-onset rows of a recording together get the weight of that
recording's [0,40) bin, spread evenly. Pre-onset weights are the metric's own, unchanged. Held-out
rows are pre-onset only; predictions are clipped to [0, 600] for every variant.

Stages (the record's decision rule):

    (default)   stage 0 diagnostic + gate, then stage 1: repeat 1 only (5 folds x 2 protocols),
                screen verdict; writes report-screen.txt / summary-screen.json and KEEPS the
                per-fold resume cache so stage 2 reuses it
    --full      stage 0 again + all 3 repeats (repeat 1 from the cache), parity with SO-016, the full
                rule; refuses to run unless the screen passed; writes report.txt / summary.json

Usage (after so021_extract_postonset.py), from 2026-competition:
    python scripts/run.py so021 --test        # tiny settings, scratch output; runs every stage once
    python scripts/run.py so021               # stages 0 and 1 (CPU; estimate 40 min)
    python scripts/run.py so021 --full        # stage 2 (estimate 80 min more); crash-safe
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, REPO, WIN_S, default_data_dir  # noqa: E402
from so008_countdown_experiment import BASELINE_WINDOWS, EARLY_ONSET_S, causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so012_seen_unseen import PARAMS  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

CONTROL = "eeg_time_extra"
SINGLES = ("post_n2score", "post_signed")
PRIMARY = "post_both"
VARIANTS = SINGLES + (PRIMARY,)
CLF_PARAMS = dict(loss="log_loss", learning_rate=0.1, max_iter=100, max_leaf_nodes=15,
                  min_samples_leaf=200, max_features=0.5, early_stopping=False)  # others: sklearn defaults
FAR_S = 90.0              # classifier negatives: pre-onset windows with at least this much remaining
P_CLIP = 1e-4             # probabilities are clipped before the logit
MAX_WINDOWS = 12          # 60 s for the running maximum
SCORE_NAMES = ["n2s", "n2s_ema10", "n2s_ema30", "n2s_max60", "n2s_ema30_minus_base", "n2s_ema10_minus_ema30"]
WEIGHT_RULE = "post rows of a recording share the weight of its [0,40) bin (v1)"

STAGE0_MIN_AUC = 0.55     # [0,40) vs [90,300) AUC of the score; below this, stop
SCREEN_MIN_GAIN = 0.3     # stage 1: primary macro gain on repeat 1
SCREEN_MAX_NEAR_LOSS = 0.5
SCREEN_SINGLE_NOTE = 0.5
FULL_MIN_GAIN = 0.5
NEAR_TOL = 0.2
EARLY_TOL = 20.0
BIN_LABELS = ["[0,40)", "[40,90)", "[90,300)", "[300,600]"]


# ------------------------------------------------------------------ model pieces
def fit_rows(X, y, w, train_idx, test_idx, seed):
    """The SO-012 regressor on explicit row indices (``ab.fit_predict`` takes boolean masks of one matrix)."""
    params = dict(PARAMS)
    if ab.FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], ab.FAST["iter_cap"])
    idx = train_idx[:: ab.FAST["step"]]
    model = HistGradientBoostingRegressor(**params, random_state=seed)
    model.fit(X[idx], y[idx], sample_weight=w[idx] / w[idx].mean())
    return np.clip(model.predict(X[test_idx]), 0.0, CAP_S)


def clf_score(X, lab, cw, fit_idx, pred_idx, seed):
    """Logit of P(post-onset) for ``pred_idx`` from a classifier fitted on ``fit_idx``."""
    params = dict(CLF_PARAMS)
    if ab.FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], ab.FAST["iter_cap"])
    idx = fit_idx[:: ab.FAST["step"]]
    model = HistGradientBoostingClassifier(**params, random_state=seed)
    model.fit(X[idx], lab[idx], sample_weight=cw[idx] / cw[idx].mean())
    p = np.clip(model.predict_proba(X[pred_idx])[:, list(model.classes_).index(1)], P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def ema(x: np.ndarray, a: float) -> np.ndarray:
    """Causal EMA started at the first value (no NaN in the score)."""
    return lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])[0]


def score_context(rec: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The six causal score columns, recording by recording (rows sorted by recording, then time)."""
    a10, a30 = (1 - 0.5 ** (WIN_S / hl) for hl in (10.0, 30.0))
    s = s.astype(np.float64)
    out = np.empty((len(s), len(SCORE_NAMES)), np.float32)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(rec)) + 1, [len(rec)]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        x = s[a:b]
        e10, e30 = ema(x, a10), ema(x, a30)
        pad = np.concatenate([np.full(MAX_WINDOWS - 1, -np.inf), x])
        mx = np.lib.stride_tricks.sliding_window_view(pad, MAX_WINDOWS).max(1)
        run = np.cumsum(x) / np.arange(1, len(x) + 1)
        base = run[np.minimum(np.arange(len(x)), BASELINE_WINDOWS - 1)]
        out[a:b] = np.stack([x, e10, e30, mx, e30 - base, e10 - e30], axis=1)
    return out


def inner_folds(proto: str, tr_rec: np.ndarray, subject_idx: np.ndarray, n_inner: int, rng) -> np.ndarray:
    """Inner fold per recording (-1 outside the outer training set): by sleeper (U) or by recording (S)."""
    out = np.full(len(tr_rec), -1, int)
    subs = np.unique(subject_idx[tr_rec])
    if proto == "U":
        f = np.full(subject_idx.max() + 1, -1, int)
        f[rng.permutation(subs)] = np.arange(len(subs)) % n_inner
        out[tr_rec] = f[subject_idx[tr_rec]]
        return out
    counter = 0  # S: spread each sleeper's training recordings over the inner folds (as seen_folds)
    for s in rng.permutation(subs):
        recs = rng.permutation(np.flatnonzero(tr_rec & (subject_idx == s)))
        out[recs] = (counter + np.arange(len(recs))) % n_inner
        counter += len(recs)
    return out


# ------------------------------------------------------------------ data
def build_combined(S, extra_names, e_feat, P) -> dict:
    """Pre- and post-onset rows in stream order (recording, then time), with every derived array."""
    n = len(S.rec)
    onset = S.sessions["n2_onset"].to_numpy(dtype=float)
    rec_all = np.concatenate([S.rec, P["rec"]])
    t_all = np.concatenate([S.t, P["t"]])
    order = np.lexsort((t_all, rec_all))
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    pre_pos, post_pos = inv[:n], inv[n:]
    assert np.all(np.diff(pre_pos) > 0), "pre-onset rows are not in stream order"
    rec_c, t_c = rec_all[order], t_all[order]
    fb = np.concatenate([S.feat, P["feat"]])[order]
    fe = np.concatenate([e_feat, P["feat_extra"]])[order]
    X_eeg, X_time, _ = causal_features(rec_c, t_c, fb, S.base_names)
    X_blk, _, _ = causal_features(rec_c, t_c, fe, extra_names)
    is_post = np.zeros(len(order), bool)
    is_post[post_pos] = True

    bin0 = S.bin_idx == 0
    bin0_total = np.bincount(S.rec[bin0], weights=S.w[bin0], minlength=S.n_rec)
    n_post = np.bincount(P["rec"], minlength=S.n_rec)
    assert (n_post > 0).all() and (bin0_total > 0).all(), "a recording has no post-onset or no [0,40) window"
    w_post = bin0_total[P["rec"]] / n_post[P["rec"]]

    lab = np.concatenate([np.where(S.y >= FAR_S, 0, -1), np.ones(len(P["rec"]), int)])[order]
    key = rec_c * 2 + np.maximum(lab, 0)
    cnt = np.bincount(key[lab >= 0], minlength=2 * S.n_rec)
    cw = np.where(lab >= 0, 1.0 / np.maximum(cnt[key], 1), 0.0)
    return dict(
        rec=rec_c, t=t_c, is_post=is_post, pre_pos=pre_pos, post_pos=post_pos,
        X_ctrl=np.concatenate([X_eeg, X_time, X_blk], axis=1),
        X_inst=np.concatenate([fb, fe], axis=1),
        y=np.concatenate([S.y, P["tau"]])[order].astype(np.float64),
        w=np.concatenate([S.w, w_post])[order],
        tau=np.concatenate([onset[S.rec] - S.t, P["tau"]])[order],
        lab=lab, cw=cw, n_post=n_post)


def resume_key(S, C, folds, seed, n_inner) -> str:
    """Everything a saved fold depends on, EXCEPT the number of repeats (stage 2 reuses stage 1)."""
    h = hashlib.blake2b(digest_size=8)
    h.update(repr((folds, seed, n_inner, sorted(PARAMS.items()), sorted(CLF_PARAMS.items()), FAR_S, P_CLIP,
                   SCORE_NAMES, WEIGHT_RULE, ab.FAST["step"], ab.FAST["iter_cap"])).encode())
    for arr in (S.y, S.w, S.rec, S.subject_idx, C["X_ctrl"], C["X_inst"], C["y"], C["w"], C["lab"]):
        h.update(np.ascontiguousarray(arr).data)
    return h.hexdigest()


# ------------------------------------------------------------------ stage 0
def stage0(S, C, folds, seed, say) -> dict:
    """One subject-grouped pass of the classifier: score profile against time to onset, and AUCs."""
    _, fold_sets = next(fold_stream(S, 1, folds, seed))
    fold = fold_sets["U"]
    s0 = np.zeros(len(C["rec"]))
    t0 = time.time()
    for k in range(folds):
        te = (fold == k)[C["rec"]]
        s0[te] = clf_score(C["X_inst"], C["lab"], C["cw"], np.flatnonzero(~te & (C["lab"] >= 0)),
                           np.flatnonzero(te), seed)
    tau, pre, lab = C["tau"], ~C["is_post"], C["lab"]

    def auc(pos, neg):
        return float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[s0[pos], s0[neg]]))

    far = lab >= 0
    res = dict(seconds=time.time() - t0,
               auc_post_vs_far=float(roc_auc_score(lab[far], s0[far])),
               auc_0_40_vs_90_300=auc(pre & (tau < 40), pre & (tau >= 90) & (tau < 300)),
               auc_40_90_vs_90_300=auc(pre & (tau >= 40) & (tau < 90), pre & (tau >= 90) & (tau < 300)),
               auc_0_40_vs_40_90=auc(pre & (tau < 40), pre & (tau >= 40) & (tau < 90)))
    say(f"\nSTAGE 0  N2-likeness classifier, one subject-grouped {folds}-fold pass ({res['seconds']:.0f} s)")
    say(f"  AUC post-onset vs >= {FAR_S:.0f} s before (what it was trained for): {res['auc_post_vs_far']:.3f}")
    say(f"  AUC [0,40) vs [90,300)   (the gate, >= {STAGE0_MIN_AUC}): {res['auc_0_40_vs_90_300']:.3f}")
    say(f"  AUC [40,90) vs [90,300): {res['auc_40_90_vs_90_300']:.3f};  AUC [0,40) vs [40,90): "
        f"{res['auc_0_40_vs_40_90']:.3f}")
    say("  mean score against time to onset (negative = after onset); logit and probability")
    profile = []
    for lo in range(-300, 600, 10):
        sel = (tau >= lo) & (tau < lo + 10)
        if sel.any():
            row = dict(lo=lo, n=int(sel.sum()), logit=float(s0[sel].mean()),
                       p=float((1 / (1 + np.exp(-s0[sel]))).mean()))
            profile.append(row)
            say(f"    [{lo:+5d},{lo + 10:+5d}) s  n {row['n']:6d}  logit {row['logit']:+6.2f}  p {row['p']:.3f}")
    sel = tau >= 600
    profile.append(dict(lo=600, n=int(sel.sum()), logit=float(s0[sel].mean()),
                        p=float((1 / (1 + np.exp(-s0[sel]))).mean())))
    say(f"    [ +600,  inf) s  n {int(sel.sum()):6d}  logit {s0[sel].mean():+6.2f}  "
        f"p {(1 / (1 + np.exp(-s0[sel]))).mean():.3f}")
    res["profile"] = profile
    res["gate_pass"] = res["auc_0_40_vs_90_300"] >= STAGE0_MIN_AUC
    res["scores"] = s0
    say(f"  GATE {'PASS' if res['gate_pass'] else 'FAIL'}: AUC [0,40) vs [90,300) "
        f"{res['auc_0_40_vs_90_300']:.3f} {'>=' if res['gate_pass'] else '<'} {STAGE0_MIN_AUC}")
    return res


def causality_checks(S, C, X_ctrl, s0, seed, say) -> None:
    if not np.array_equal(C["X_ctrl"][C["pre_pos"]], X_ctrl, equal_nan=True):
        raise SystemExit("check failed: control columns of the pre-onset rows change when post-onset rows are added")
    if not np.array_equal(score_context(C["rec"], s0)[C["pre_pos"]], score_context(S.rec, s0[C["pre_pos"]])):
        raise SystemExit("check failed: score context of the pre-onset rows depends on post-onset rows")
    rng = np.random.default_rng([seed, 21])
    counts = np.bincount(S.rec, minlength=S.n_rec)
    k0 = 20
    for r in rng.choice(np.flatnonzero(counts >= 40), size=12, replace=False):
        rows = np.flatnonzero(C["rec"] == r)
        a = score_context(C["rec"][rows], s0[rows])
        s_mod = s0[rows].copy()
        s_mod[k0:] = rng.normal(0, 5, len(rows) - k0)
        if not np.array_equal(a[:k0], score_context(C["rec"][rows], s_mod)[:k0]):
            raise SystemExit("causality check failed: a score column depends on later windows")
    say("CHECKS: pre-onset control columns and score columns are unchanged by post-onset rows; the first 20 "
        "score columns of 12 streams do not change when later scores are replaced -> OK")


# ------------------------------------------------------------------ CV
def fold_predictions(S, C, X_ctrl, fold, k, proto, rep, seed, n_inner, sweep) -> dict:
    te_rec = fold == k
    tr_rec = ~te_rec
    tr_pre, te_pre = tr_rec[S.rec], te_rec[S.rec]
    out = {"constant": np.full(int(te_pre.sum()), S.grid[sweep[:, tr_rec].mean(1).argmin()])}
    out[CONTROL] = ab.fit_predict(X_ctrl, S.y, S.w, tr_pre, te_pre, seed + rep)

    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])
    inner = inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    s = np.zeros(len(C["rec"]))
    tr_c, usable = tr_rec[C["rec"]], C["lab"] >= 0
    for j in range(n_inner):
        in_j = (inner == j)[C["rec"]]
        if in_j.any():
            s[in_j] = clf_score(C["X_inst"], C["lab"], C["cw"], np.flatnonzero(tr_c & ~in_j & usable),
                                np.flatnonzero(in_j), seed + rep)
    te_c = te_rec[C["rec"]]
    s[te_c] = clf_score(C["X_inst"], C["lab"], C["cw"], np.flatnonzero(tr_c & usable), np.flatnonzero(te_c),
                        seed + rep)
    ctx = score_context(C["rec"], s)

    out["post_n2score"] = ab.fit_predict(np.concatenate([X_ctrl, ctx[C["pre_pos"]]], axis=1), S.y, S.w,
                                         tr_pre, te_pre, seed + rep)
    train_idx, test_idx = np.flatnonzero(tr_c), C["pre_pos"][te_pre]
    out["post_signed"] = fit_rows(C["X_ctrl"], C["y"], C["w"], train_idx, test_idx, seed + rep)
    out[PRIMARY] = fit_rows(np.concatenate([C["X_ctrl"], ctx], axis=1), C["y"], C["w"], train_idx, test_idx,
                            seed + rep)
    return out


def run_cv(S, C, X_ctrl, repeats, folds, seed, n_inner, cache, say):
    sweep = np.stack([S.scorer.per_recording(np.full_like(S.y, c)) for c in S.grid])
    keys = [CONTROL, *VARIANTS, "constant"]
    sc = {p: {v: np.zeros((repeats, S.n_rec)) for v in keys} for p in "US"}
    bin_err = {p: {v: np.zeros(4) for v in keys} for p in "US"}
    started, first = time.time(), None
    for rep, fold_sets in fold_stream(S, repeats, folds, seed):
        for proto in "US":
            fold = fold_sets[proto]
            oof = {v: np.zeros(len(S.y)) for v in keys}
            for k in range(folds):
                te_pre = (fold == k)[S.rec]
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                chunk = ab.load_chunk(path, keys, int(te_pre.sum()))
                cached = chunk is not None
                if chunk is None:
                    t0 = time.time()
                    chunk = fold_predictions(S, C, X_ctrl, fold, k, proto, rep, seed, n_inner, sweep)
                    ab.save_chunk(path, chunk)
                    if first is None:
                        first = time.time() - t0
                        say(f"  timing: one outer fold (4 regressors + {n_inner + 1} classifiers) took {first:.0f} s; "
                            f"one repeat is about {2 * folds * first / 60:.0f} min")
                for v in keys:
                    oof[v][te_pre] = chunk[v]
                say(f"  repeat {rep + 1}/{repeats} protocol {proto} fold {k + 1}/{folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
            held = np.ones(len(S.y), bool) if proto == "U" else S.eligible[S.rec]
            for v in keys:
                sc[proto][v][rep] = S.scorer.per_recording(oof[v])
                err = np.abs(oof[v] - S.y)
                bin_err[proto][v] += np.array([err[held & (S.bin_idx == b)].mean() for b in range(4)])
    mean = {p: {v: a.mean(0) for v, a in d.items()} for p, d in sc.items()}
    bins = {p: {v: b / repeats for v, b in d.items()} for p, d in bin_err.items()}
    return mean, bins, first


# ------------------------------------------------------------------ report
def report(S, mean, bins, boot, cols, say) -> dict:
    out: dict = {"absolute": {}, "gain_over_constant": {}, "gain_over_control": {}, "bin_mae": {}, "early": {}}
    variants = [CONTROL, *VARIANTS]
    say("\nW-bMAE in seconds (lower is better)")
    say(f"  {'variant':16s} {'cols':>5s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    for v in ["constant"] + variants:
        u, s = float(mean["U"][v].mean()), float(mean["S"][v][S.eligible].mean())
        out["absolute"][v] = dict(unseen=u, seen=s, macro=(u + s) / 2)
        out["bin_mae"][v] = {p: [float(x) for x in bins[p][v]] for p in "US"}
        say(f"  {v:16s} {cols.get(v, 0):5d} {u:8.2f} {s:8.2f} {(u + s) / 2:8.2f}")

    say("\nGain over the best constant (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'variant':16s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    for v in variants:
        r = boot(mean["U"]["constant"] - mean["U"][v], mean["S"]["constant"] - mean["S"][v])
        out["gain_over_constant"][v] = r
        say(f"  {v:16s} {ab.fmt(r)}")
    say(f"\nGain over the control `{CONTROL}` (s; positive = the change helps). Single changes: family-wise "
        f"macro interval ({len(SINGLES)} comparisons) in the last column.")
    say(f"  {'variant':16s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}   macro, family-wise CI")
    for v in VARIANTS:
        m = len(SINGLES) if v in SINGLES else 1
        r = boot(mean["U"][CONTROL] - mean["U"][v], mean["S"][CONTROL] - mean["S"][v], m)
        out["gain_over_control"][v] = r
        extra = f"   [{r['macro']['ci_fw'][0]:+6.2f},{r['macro']['ci_fw'][1]:+6.2f}]" if m > 1 else ""
        say(f"  {v:16s} {ab.fmt(r)}{extra}")

    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): W-bMAE change vs the control (s; positive = worse)")
    for v in VARIANTS:
        d_u = float((mean["U"][v] - mean["U"][CONTROL])[S.early].mean())
        d_s = float((mean["S"][v] - mean["S"][CONTROL])[S.early & S.eligible].mean())
        out["early"][v] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
        say(f"  {v:16s} unseen {d_u:+6.2f}  seen {d_s:+6.2f}  mean {(d_u + d_s) / 2:+6.2f}")

    say("\nMAE per true-time bin (s), mean of the two protocols")
    say(f"  {'variant':16s} " + " ".join(f"{b:>10s}" for b in BIN_LABELS))
    for v in ["constant"] + variants:
        bm = np.mean([out["bin_mae"][v][p] for p in "US"], axis=0)
        say(f"  {v:16s} " + " ".join(f"{x:10.1f}" for x in bm))
    return out


def near_gain(summary, v) -> list[float]:
    b = summary["bin_mae"]
    return [float(np.mean([b[CONTROL][p][i] - b[v][p][i] for p in "US"])) for i in (0, 1)]


def screen_verdict(summary, say) -> dict:
    g = summary["gain_over_control"][PRIMARY]["macro"]["gain"]
    near = near_gain(summary, PRIMARY)
    ok = g >= SCREEN_MIN_GAIN and all(x >= -SCREEN_MAX_NEAR_LOSS for x in near)
    singles = {v: summary["gain_over_control"][v]["macro"]["gain"] for v in SINGLES}
    say(f"\nSTAGE 1 screen on {PRIMARY} (repeat 1 only; intervals above are indicative)")
    say(f"  macro gain {g:+.2f} s (need >= {SCREEN_MIN_GAIN}); bin gains [0,40) {near[0]:+.2f}, [40,90) {near[1]:+.2f} "
        f"(each must be >= -{SCREEN_MAX_NEAR_LOSS})")
    say(f"  SCREEN {'PASS: run stage 2 with --full' if ok else 'FAIL: stop here; record the screen as the result'}")
    noted = [v for v, x in singles.items() if x >= SCREEN_SINGLE_NOTE]
    if not ok and noted:
        say(f"  note: {', '.join(noted)} gained >= {SCREEN_SINGLE_NOTE} s on its own; per the record that is a "
            "hypothesis for its own experiment, not a result")
    return dict(pass_=ok, primary_gain=g, near_gain=near, single_gains=singles)


def full_rule(summary, say) -> dict:
    gc = summary["gain_over_control"][PRIMARY]
    near = near_gain(summary, PRIMARY)
    checks = {
        f"1 macro gain over control, CI above 0 and gain >= {FULL_MIN_GAIN} s":
            gc["macro"]["ci"][0] > 0 and gc["macro"]["gain"] >= FULL_MIN_GAIN,
        "2 neither group hurt (CI not entirely below 0)": gc["seen"]["ci"][1] >= 0 and gc["unseen"]["ci"][1] >= 0,
        f"3 [0,40) and [40,90) not worse by more than {NEAR_TOL} s, and at least one improves":
            all(x > -NEAR_TOL for x in near) and any(x > 0 for x in near),
        f"4 early-onset loss not more than {EARLY_TOL:.0f} s worse": summary["early"][PRIMARY]["mean"] <= EARLY_TOL,
    }
    say(f"\nDecision rule on {PRIMARY} (SO-021 record; check 5, streaming cost, is measured at packaging)")
    say(f"  bin gains (s) [0,40) {near[0]:+.2f}, [40,90) {near[1]:+.2f}")
    for k, ok in checks.items():
        say(f"  {'PASS' if ok else 'FAIL'}  {k}")
    return {k: bool(ok) for k, ok in checks.items()}


# ------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-021")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3, help="repeats of the full run (stage 2)")
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--full", action="store_true", help="stage 2: all repeats, parity, the full rule")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 2 folds, 2 inner folds, 100 bootstrap draws, every 8th training "
                        "window, at most 10 trees; runs every stage; output in C:\\bch\\tests\\SO-021")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.inner, args.boot = 1, 2, 2, 100
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-021"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    stage = "test" if args.test else ("full" if args.full else "screen")
    repeats = args.repeats if stage == "full" else 1
    suffix = "" if stage in ("full", "test") else "-screen"
    if stage == "full":
        prev = args.out / "summary-screen.json"
        if not prev.exists() or not json.loads(prev.read_text()).get("screen", {}).get("pass_"):
            raise SystemExit(f"REFUSING --full: {prev} is missing or the stage 1 screen did not pass "
                             "(run `python scripts\\run.py so021` first)")
    if not args.post.exists():
        raise SystemExit(f"{args.post} not found: run `python scripts\\so021_extract_postonset.py` first")

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    def finish(summary: dict) -> None:
        (args.out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2))
        (args.out / f"report{suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post,
                                          "seed": args.seed, "stage": stage}, name=f"provenance{suffix}.json")
        say(f"outputs: {args.out}")

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t), \
        "extra-feature cache does not match the windows (rebuild with so016_extract_features.py --force)"
    extra_names = [str(s) for s in e["names"]]
    e_feat = e["feat"]
    X_blk, _, _ = causal_features(S.rec, S.t, e_feat, extra_names)
    X_ctrl = np.concatenate([S.X_eeg, S.X_time, X_blk], axis=1)
    assert X_ctrl.shape[1] == 227, X_ctrl.shape

    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(s) for s in z["names"]] == list(S.base_names) and [str(s) for s in z["names_extra"]] == extra_names
    assert set(np.unique(P["rec"])) == set(range(S.n_rec)), "post-onset cache does not cover every recording"
    last_pre = np.zeros(S.n_rec)
    np.maximum.at(last_pre, S.rec, S.t)
    assert (P["t"] > last_pre[P["rec"]]).all() and (P["tau"] < 0).all(), "post-onset rows overlap the pre-onset rows"
    C = build_combined(S, extra_names, e_feat, P)

    say(f"SO-021  post-onset EEG as training information for the SO-016 model ({stage} stage)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} pre-onset windows + {len(P['rec'])} post-onset "
        f"windows (per recording {C['n_post'].min()}-{C['n_post'].max()}); {repeats} x {args.folds}-fold CV per "
        f"protocol, {args.inner} inner folds; classifier rows: {int((C['lab'] == 1).sum())} positive, "
        f"{int((C['lab'] == 0).sum())} negative, {int((C['lab'] < 0).sum())} unused (< {FAR_S:.0f} s before onset)")

    s0 = stage0(S, C, args.folds, args.seed, say)
    causality_checks(S, C, X_ctrl, s0.pop("scores"), args.seed, say)
    summary: dict = {"stage": stage, "stage0": s0}
    if not s0["gate_pass"]:
        if stage != "test":
            say("\nStopped at stage 0 (pre-registered gate): the score does not separate the approach to onset.")
            summary["screen"] = dict(pass_=False, reason="stage 0 gate")
            finish(summary)
            return
        say("  (test mode: continuing past the gate to exercise the remaining stages)")

    cache = ab.RESUME_ROOT / ("so021_" + resume_key(S, C, args.folds, args.seed, args.inner))
    cache.mkdir(parents=True, exist_ok=True)
    say(f"\nresume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds already saved "
        "(re-run the same command after a freeze to continue; stage 2 reuses the stage 1 folds)")
    mean, bins, first = run_cv(S, C, X_ctrl, repeats, args.folds, args.seed, args.inner, cache, say)
    summary["fold_seconds"] = first

    parity: dict = {}
    ref_file = REPO.parent / "experiments" / "results" / "SO-016" / "summary.json"
    if stage == "full" and ref_file.exists() and (repeats, args.folds, args.seed) == (3, 5, 33):
        ref = json.loads(ref_file.read_text())["absolute"][CONTROL]
        u, s = float(mean["U"][CONTROL].mean()), float(mean["S"][CONTROL][S.eligible].mean())
        for label, got, want in [("unseen", u, ref["unseen"]), ("seen", s, ref["seen"]), ("macro", (u + s) / 2, ref["macro"])]:
            parity[label] = abs(got - want) < 1e-6
            say(f"PARITY control {label}: {got:.4f} vs {want:.4f} (SO-016) -> {'OK' if parity[label] else 'MISMATCH'}")
        if not all(parity.values()):
            raise SystemExit("parity of the control with SO-016 failed")
    else:
        say("(parity check runs only in the full stage: 3 repeats x 5 folds, seed 33)")
    summary["parity"] = parity

    cols = {CONTROL: 227, "post_n2score": 233, "post_signed": 227, PRIMARY: 233}
    summary.update(report(S, mean, bins, ab.make_boot(S, args.boot, args.seed), cols, say))
    if stage in ("screen", "test"):
        summary["screen"] = screen_verdict(summary, say)
    if stage in ("full", "test"):
        summary["rule"] = full_rule(summary, say)
    finish(summary)
    if stage in ("full", "test"):
        shutil.rmtree(cache, ignore_errors=True)  # the screen keeps its cache for stage 2


if __name__ == "__main__":
    main()
