"""SO-025: do more state scores, learned like the N2-likeness score, discriminate far from near?

    post_n2score   control: SO-016's 227 columns + the six N2-score columns (233), as SO-023
    n2_depth       control + six columns of a depth score (239): the primary comparison
    n2_nearfar     control + six columns of a near/far score (239): attribution only

depth:   HGB regressor (absolute_error, the N2 classifier's settings) on the 53 instantaneous columns, trained
         on pre- AND post-onset windows, target onset - t clipped to [-300, 600], each recording total weight
         1; the value passed on is closeness = -prediction (higher = nearer, like the N2 logit).
nearfar: HGB classifier on the same columns, pre-onset windows only: y < 90 (1) against y >= 300 (0), each
         recording equal total weight per class it has; logit clipped as the N2 logit.

Both scores are cross-fitted exactly like the N2 score (same inner folds, same random streams), and get the same
six causal context columns (``s21.score_context``). The control is SO-023's call for call, so it must reproduce
SO-021's screen fold by fold (checked against SO-021's resume cache when it is present) and SO-023's 3-repeat
result; the script stops otherwise.

Stages (the resume cache is shared; stage 2 reuses stage 1's folds):
    python scripts/run.py so025 --stage0   # stage 0 only: AUCs, profiles, redundancy gate (minutes)
    python scripts/run.py so025 --screen   # stage 0 + stage 1: repeat 1 only (10 folds)
    python scripts/run.py so025            # stage 0 + stage 2: 3 x 5 folds x 2 protocols
    python scripts/run.py so025 --test     # tiny settings, scratch output, never a result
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
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import REPO, default_data_dir  # noqa: E402
from so008_countdown_experiment import EARLY_ONSET_S, causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

CONTROL = "post_n2score"
DEPTH = "n2_depth"
NEARFAR = "n2_nearfar"

DEPTH_PARAMS = {**s21.CLF_PARAMS, "loss": "absolute_error"}   # same settings as the N2 classifier
DEPTH_CLIP = (-300.0, 600.0)
NEAR_S, FAR_S = 90.0, 300.0     # nearfar labels: y < 90 -> 1, y >= 300 -> 0, between left out

STAGE0_MAX_RHO = 0.95           # redundant if Spearman with N2 >= this ...
STAGE0_MIN_AUC_GAIN = 0.02      # ... and no contrast's AUC beats N2's by at least this
SCREEN_MIN_GAIN = 0.3           # stage 1: n2_depth macro gain on repeat 1
SCREEN_MAX_NEAR_LOSS = 0.5      # stage 1: [0,40) MAE not worse by more than this
SCREEN_NEARFAR_NOTE = 0.5       # stage 1: n2_nearfar gain that makes it its own hypothesis
MIN_GAIN = 0.5                  # stage 2 check 1
FRESH_MIN_GAIN = 0.3            # stage 2 check 3 (repeats 2-3)
NEAR_TOL = 0.2                  # stage 2 check 4
EARLY_TOL = 20.0                # stage 2 check 5
REPRO_TOL = 1e-6
CONTRASTS = [("[0,40) vs [90,300)", (0, 40), (90, 300)),
             ("[40,90) vs [90,300)", (40, 90), (90, 300)),
             ("[90,300) vs [300,inf)", (90, 300), (300, np.inf))]


# ------------------------------------------------------------------ the two new scores
def depth_inputs(C) -> dict:
    """Target and weights of the depth regressor on the combined rows (pre- and post-onset)."""
    n_rows = np.bincount(C["rec"])
    return dict(y=np.clip(C["tau"], *DEPTH_CLIP).astype(np.float64), w=1.0 / n_rows[C["rec"]])


def nearfar_inputs(C) -> dict:
    """Labels (-1 = not used) and class weights of the near/far classifier on the combined rows."""
    pre, tau = ~C["is_post"], C["tau"]
    lab = np.full(len(tau), -1, int)
    lab[pre & (tau < NEAR_S)] = 1
    lab[pre & (tau >= FAR_S)] = 0
    key = C["rec"] * 2 + np.maximum(lab, 0)
    cnt = np.bincount(key[lab >= 0], minlength=2 * (C["rec"].max() + 1))
    return dict(lab=lab, cw=np.where(lab >= 0, 1.0 / np.maximum(cnt[key], 1), 0.0))


def depth_score(X, D, fit_idx, pred_idx, seed):
    """Closeness (= -predicted time to onset) for ``pred_idx`` from a regressor fitted on ``fit_idx``."""
    params = dict(DEPTH_PARAMS)
    if ab.FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], ab.FAST["iter_cap"])
    idx = fit_idx[:: ab.FAST["step"]]
    model = HistGradientBoostingRegressor(**params, random_state=seed)
    model.fit(X[idx], D["y"][idx], sample_weight=D["w"][idx] / D["w"][idx].mean())
    return -model.predict(X[pred_idx])


def scorers(C, D, NF, keys, seed):
    """name -> (score function(fit_idx, pred_idx), usable rows) for the scores the variants in ``keys`` need."""
    out = {"n2": (lambda f, p: s21.clf_score(C["X_inst"], C["lab"], C["cw"], f, p, seed), C["lab"] >= 0)}
    if DEPTH in keys:
        out["depth"] = (lambda f, p: depth_score(C["X_inst"], D, f, p, seed), np.ones(len(C["rec"]), bool))
    if NEARFAR in keys:
        out["nearfar"] = (lambda f, p: s21.clf_score(C["X_inst"], NF["lab"], NF["cw"], f, p, seed), NF["lab"] >= 0)
    return out


# ------------------------------------------------------------------ stage 0
def stage0(S, C, D, NF, folds, seed, say) -> dict:
    """One subject-grouped pass of the three scores: AUCs, profiles, Spearman with N2, redundancy gate."""
    _, fold_sets = next(fold_stream(S, 1, folds, seed))
    fold = fold_sets["U"]
    t0 = time.time()
    sc = {}
    for name, (fn, usable) in scorers(C, D, NF, [DEPTH, NEARFAR], seed).items():
        s = np.zeros(len(C["rec"]))
        for k in range(folds):
            te = (fold == k)[C["rec"]]
            s[te] = fn(np.flatnonzero(~te & usable), np.flatnonzero(te))
        sc[name] = s
    tau, pre = C["tau"], ~C["is_post"]

    def auc(s, near, far):
        pos = pre & (tau >= near[0]) & (tau < near[1])
        neg = pre & (tau >= far[0]) & (tau < far[1])
        return float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[s[pos], s[neg]]))

    res = {"seconds": time.time() - t0, "auc": {}, "spearman_with_n2": {}, "redundant": {}}
    say(f"\nSTAGE 0  the three scores, one subject-grouped {folds}-fold pass ({res['seconds']:.0f} s)")
    say("  AUC on pre-onset windows (nearer class positive; depth uses closeness = -prediction)")
    say(f"  {'contrast':24s} " + " ".join(f"{n:>9s}" for n in sc))
    for label, near, far in CONTRASTS:
        res["auc"][label] = {n: auc(s, near, far) for n, s in sc.items()}
        say(f"  {label:24s} " + " ".join(f"{res['auc'][label][n]:9.3f}" for n in sc))
    for n in ("depth", "nearfar"):
        rho = float(spearmanr(sc[n][pre], sc["n2"][pre])[0])
        best = max(res["auc"][c][n] - res["auc"][c]["n2"] for c, _, _ in CONTRASTS)
        red = rho >= STAGE0_MAX_RHO and best < STAGE0_MIN_AUC_GAIN
        res["spearman_with_n2"][n], res["redundant"][n] = rho, bool(red)
        say(f"  {n:8s} Spearman with N2 {rho:+.3f}; best AUC gain over N2 {best:+.3f} -> "
            f"{'REDUNDANT (stop this score)' if red else 'not redundant'}")
    say("  mean score against time to onset (negative = after onset)")
    say(f"    {'bin (s)':16s} {'n':>7s} " + " ".join(f"{n:>9s}" for n in sc))
    profile = []
    edges = [(lo, lo + 10) for lo in range(-300, 600, 10)] + [(600, np.inf)]
    for lo, hi in edges:
        sel = (tau >= lo) & (tau < hi)
        if sel.any():
            row = dict(lo=lo, n=int(sel.sum()), **{n: float(s[sel].mean()) for n, s in sc.items()})
            profile.append(row)
            hi_s = f"{hi:+5.0f}" if np.isfinite(hi) else "  inf"
            say(f"    [{lo:+5d},{hi_s})    {row['n']:7d} " + " ".join(f"{row[n]:+9.2f}" for n in sc))
    res["profile"] = profile
    res["scores"] = sc
    return res


# ------------------------------------------------------------------ cross-validation
def fold_predictions(S, C, D, NF, X_ctrl, fold, k, proto, rep, seed, n_inner, sweep, keys) -> dict:
    """SO-023's fold for ``post_n2score`` (same calls and random streams), plus one regressor per new score."""
    te_rec = fold == k
    tr_rec = ~te_rec
    tr_pre, te_pre = tr_rec[S.rec], te_rec[S.rec]
    out = {"constant": np.full(int(te_pre.sum()), S.grid[sweep[:, tr_rec].mean(1).argmin()])}

    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])  # as SO-021 / SO-023
    inner = s21.inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    tr_c, te_c = tr_rec[C["rec"]], te_rec[C["rec"]]
    ctx = {}
    for name, (fn, usable) in scorers(C, D, NF, keys, seed + rep).items():
        s = np.zeros(len(C["rec"]))
        for j in range(n_inner):
            in_j = (inner == j)[C["rec"]]
            if in_j.any():
                s[in_j] = fn(np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j))
        s[te_c] = fn(np.flatnonzero(tr_c & usable), np.flatnonzero(te_c))
        ctx[name] = s21.score_context(C["rec"], s)[C["pre_pos"]]
    base = np.concatenate([X_ctrl, ctx["n2"]], axis=1)
    out[CONTROL] = ab.fit_predict(base, S.y, S.w, tr_pre, te_pre, seed + rep)
    for v, name in ((DEPTH, "depth"), (NEARFAR, "nearfar")):
        if v in keys:
            out[v] = ab.fit_predict(np.concatenate([base, ctx[name]], axis=1), S.y, S.w, tr_pre, te_pre, seed + rep)
    return out


def resume_key(S, C, D, NF, folds, seed, n_inner, keys) -> str:
    h = hashlib.blake2b(digest_size=8)
    h.update(s21.resume_key(S, C, folds, seed, n_inner).encode())
    h.update(repr((sorted(DEPTH_PARAMS.items()), DEPTH_CLIP, NEAR_S, FAR_S, keys)).encode())
    for arr in (D["y"], D["w"], NF["lab"], NF["cw"]):
        h.update(np.ascontiguousarray(arr).data)
    return h.hexdigest()


def run_cv(S, C, D, NF, X_ctrl, repeats, folds, seed, n_inner, cache, ref_cache, keys, say):
    sweep = np.stack([S.scorer.per_recording(np.full_like(S.y, c)) for c in S.grid])
    coef = S.scorer.coef
    sc = {p: {v: np.zeros((repeats, S.n_rec)) for v in keys} for p in "US"}
    bin_err = {p: {v: np.zeros(4) for v in keys} for p in "US"}
    bin_w = {p: {v: np.zeros((repeats, 4)) for v in keys} for p in "US"}  # W-bMAE share of each bin (exact)
    oof_store: dict[str, np.ndarray] = {}
    started, first, checked = time.time(), None, 0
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
                    chunk = fold_predictions(S, C, D, NF, X_ctrl, fold, k, proto, rep, seed, n_inner, sweep, keys)
                    ab.save_chunk(path, chunk)
                    if first is None:
                        first = time.time() - t0
                        say(f"  timing: one outer fold ({len(keys) - 1} regressors + score fits) took {first:.0f} s; "
                            f"{2 * folds * repeats} folds are about {2 * folds * repeats * first / 60:.0f} min")
                ref = ref_cache / f"r{rep}_{proto}_f{k}.npz" if ref_cache else None
                if ref is not None and ref.exists():   # the control, fold by fold, against SO-021's saved fold
                    with np.load(ref) as z:
                        diff = float(np.abs(z[CONTROL] - chunk[CONTROL]).max())
                    if diff > REPRO_TOL:
                        raise SystemExit(f"reproduction check failed: control fold r{rep} {proto} f{k} differs from "
                                         f"SO-021's by {diff:.2e} s")
                    checked += 1
                for v in keys:
                    oof[v][te_pre] = chunk[v]
                say(f"  repeat {rep + 1}/{repeats} protocol {proto} fold {k + 1}/{folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
            held = np.ones(len(S.y), bool) if proto == "U" else S.eligible[S.rec]
            recs = np.ones(S.n_rec, bool) if proto == "U" else S.eligible
            for v in keys:
                sc[proto][v][rep] = S.scorer.per_recording(oof[v])
                err = oof[v] - S.y
                bin_err[proto][v] += np.array([np.abs(err)[held & (S.bin_idx == b)].mean() for b in range(4)])
                contrib = coef * np.abs(err)
                bin_w[proto][v][rep] = [np.bincount(S.rec, weights=contrib * (S.bin_idx == b),
                                                    minlength=S.n_rec)[recs].mean() for b in range(4)]
                oof_store[f"{proto}_{v}_r{rep + 1}"] = oof[v].astype(np.float32)
    if checked:
        say(f"CHECK: {checked} control folds equal SO-021's saved folds to {REPRO_TOL:g} s -> OK")
    bins = {p: {v: b / repeats for v, b in d.items()} for p, d in bin_err.items()}
    return sc, bins, bin_w, oof_store, first


def macro_of(S, sc, v, reps) -> dict:
    u = float(sc["U"][v][reps].mean(0).mean())
    s = float(sc["S"][v][reps].mean(0)[S.eligible].mean())
    return dict(unseen=u, seen=s, macro=(u + s) / 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-025")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--stage0", action="store_true", help="stage 0 only")
    parser.add_argument("--screen", action="store_true", help="stage 1: repeat 1 only")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 2 folds, 2 inner folds, 100 bootstrap draws, every 8th "
                        "training window, at most 10 trees; output in C:\\bch\\tests\\SO-025")
    args = parser.parse_args()
    if args.screen:
        args.repeats = 1
    if args.test:
        args.repeats, args.folds, args.inner, args.boot = 1, 2, 2, 100
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-025"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.post.exists():
        raise SystemExit(f"{args.post} not found: run `python scripts\\so021_extract_postonset.py` first")
    full = (args.folds, args.seed, args.inner) == (5, 33, 5) and not args.test
    suffix = "-stage0" if args.stage0 else "-screen" if args.screen else ""

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    def finish(summary: dict, oof_store: dict | None, s0: dict) -> None:
        (args.out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2))
        (args.out / f"report{suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        np.savez_compressed(args.out / "stage0_scores.npz", rec=C["rec"], t=C["t"], tau=C["tau"],
                            is_post=C["is_post"], **{k: v.astype(np.float32) for k, v in s0["scores"].items()})
        if oof_store is not None:
            np.savez_compressed(args.out / f"oof_predictions{suffix}.npz", rec=S.rec, t=S.t, y=S.y, **oof_store)
        write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post,
                                          "seed": args.seed}, name=f"provenance{suffix}.json")
        print(f"outputs: {args.out}")

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t), "extra-feature cache does not match"
    extra_names = [str(x) for x in e["names"]]
    X_blk, _, _ = causal_features(S.rec, S.t, e["feat"], extra_names)
    X_ctrl = np.concatenate([S.X_eeg, S.X_time, X_blk], axis=1)
    assert X_ctrl.shape[1] == 227, X_ctrl.shape
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(x) for x in z["names"]] == list(S.base_names) and [str(x) for x in z["names_extra"]] == extra_names
    assert set(np.unique(P["rec"])) == set(range(S.n_rec)), "post-onset cache does not cover every recording"
    C = s21.build_combined(S, extra_names, e["feat"], P)
    D, NF = depth_inputs(C), nearfar_inputs(C)
    assert C["X_inst"].shape[1] == 53, C["X_inst"].shape

    stage = "test" if args.test else "stage 0" if args.stage0 else "screen" if args.screen else "full"
    say(f"SO-025  depth and near/far scores on the SO-023 model ({stage} run)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} pre-onset + {int(C['is_post'].sum())} post-onset "
        f"windows; {args.repeats} x {args.folds}-fold CV per protocol, {args.inner} inner folds")
    say(f"depth rows {len(D['y'])} (target clipped to {DEPTH_CLIP}); nearfar rows: near {int((NF['lab'] == 1).sum())}, "
        f"far {int((NF['lab'] == 0).sum())}")

    s0 = stage0(S, C, D, NF, args.folds, args.seed, say)
    s21.causality_checks(S, C, X_ctrl, s0["scores"]["n2"], args.seed, say)
    summary: dict = {"stage": stage, "stage0": {k: v for k, v in s0.items() if k != "scores"},
                     "checks_of_reproduction": {}}
    if s0["redundant"]["depth"]:
        say("\nSTAGE 0 RESULT: the depth score is redundant with the N2 score -> the experiment ends here "
            "(record stage 0 as the result)")
        summary["candidate"] = False
        finish(summary, None, s0)
        return
    keys = [CONTROL, DEPTH] + ([] if s0["redundant"]["nearfar"] else [NEARFAR]) + ["constant"]
    if NEARFAR not in keys:
        say("  n2_nearfar dropped from the later stages (redundant)")
    if args.stage0:
        say("\nstage 0 only (--stage0): stopping before the regressors")
        summary["candidate"] = None
        finish(summary, None, s0)
        return

    ref_cache = None
    if full:
        ref_cache = ab.RESUME_ROOT / ("so021_" + s21.resume_key(S, C, args.folds, args.seed, args.inner))
        if not ref_cache.exists():
            say(f"(SO-021's resume cache {ref_cache.name} is gone: the fold-by-fold control check is skipped; "
                "the end-of-run checks still apply)")
            ref_cache = None
    cache = ab.RESUME_ROOT / ("so025_" + resume_key(S, C, D, NF, args.folds, args.seed, args.inner, keys))
    cache.mkdir(parents=True, exist_ok=True)
    say(f"\nresume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds already saved "
        "(re-run the same command after a freeze to continue; stage 2 reuses stage 1)")
    sc, bins, bin_w, oof_store, first = run_cv(S, C, D, NF, X_ctrl, args.repeats, args.folds, args.seed,
                                                args.inner, cache, ref_cache, keys, say)
    summary["fold_seconds"] = first
    all_reps = list(range(args.repeats))
    mean = {p: {k: a.mean(0) for k, a in d.items()} for p, d in sc.items()}

    if full:
        refs = [("SO-021 screen / SO-023 repeat 1", REPO.parent / "experiments" / "results" / "SO-021" /
                 "summary-screen.json", [0])]
        if args.repeats == 3:
            refs.append(("SO-023 3 repeats", REPO.parent / "experiments" / "results" / "SO-023" / "summary.json",
                         all_reps))
        for label, path, reps in refs:
            r = json.loads(path.read_text())["absolute"][CONTROL]
            got = macro_of(S, sc, CONTROL, reps)
            for g in ("unseen", "seen", "macro"):
                ok = abs(got[g] - r[g]) < REPRO_TOL
                summary["checks_of_reproduction"][f"{label} {g}"] = ok
                say(f"REPRODUCTION control {g}: {got[g]:.4f} vs {r[g]:.4f} ({label}) -> {'OK' if ok else 'MISMATCH'}")
        if not all(summary["checks_of_reproduction"].values()):
            raise SystemExit("reproduction check failed: the control is not SO-023's post_n2score")
    else:
        say("(reproduction checks run only on the full-size settings: 5 folds, 5 inner folds, seed 33)")

    variants = [v for v in (DEPTH, NEARFAR) if v in keys]
    m = len(variants)
    boot = ab.make_boot(S, args.boot, args.seed)
    say("\nW-bMAE in seconds (lower is better), all repeats of this run")
    say(f"  {'variant':16s} {'cols':>5s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    summary["absolute"] = {}
    for k in ["constant", CONTROL] + variants:
        a = macro_of(S, sc, k, all_reps)
        summary["absolute"][k] = a
        say(f"  {k:16s} {0 if k == 'constant' else 233 if k == CONTROL else 239:5d} "
            f"{a['unseen']:8.2f} {a['seen']:8.2f} {a['macro']:8.2f}")
    say("\nPer repeat, macro (control / " + " / ".join(variants) + ")")
    summary["per_repeat"] = []
    for r in all_reps:
        vals = {k: macro_of(S, sc, k, [r])["macro"] for k in [CONTROL] + variants}
        summary["per_repeat"].append(vals)
        say(f"  repeat {r + 1}: " + " / ".join(f"{vals[k]:7.2f}" for k in [CONTROL] + variants)
            + "   (gains " + " / ".join(f"{vals[CONTROL] - vals[k]:+.2f}" for k in variants) + ")")

    say(f"\nGain over the control `post_n2score` (s; positive = better), 95% sleeper-level bootstrap CI; "
        f"second line: family-wise ({m} comparisons)")
    say(f"  {'comparison':22s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    gains = {}
    for v in variants:
        g = boot(mean["U"][CONTROL] - mean["U"][v], mean["S"][CONTROL] - mean["S"][v], m=m)
        gains[v] = g
        say(f"  {v + ' vs control':22s} {ab.fmt(g)}")
        say(f"  {'  (family-wise)':22s} {ab.fmt(g, 'ci_fw')}")
    summary["gain"] = gains

    d_u = float((mean["U"][DEPTH] - mean["U"][CONTROL])[S.early].mean())
    d_s = float((mean["S"][DEPTH] - mean["S"][CONTROL])[S.early & S.eligible].mean())
    summary["early"] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): n2_depth change vs control "
        f"(positive = worse) unseen {d_u:+.2f}  seen {d_s:+.2f}  mean {(d_u + d_s) / 2:+.2f}")

    say("\nMAE per true-time bin (s), mean of the two protocols")
    say(f"  {'variant':16s} " + " ".join(f"{b:>10s}" for b in s21.BIN_LABELS))
    summary["bin_mae"] = {}
    for k in ["constant", CONTROL] + variants:
        bm = np.mean([bins[p][k] for p in "US"], axis=0)
        summary["bin_mae"][k] = [float(x) for x in bm]
        say(f"  {k:16s} " + " ".join(f"{x:10.1f}" for x in bm))
    near_loss = summary["bin_mae"][DEPTH][0] - summary["bin_mae"][CONTROL][0]

    say("\nMacro W-bMAE split by true-time bin (s of the macro score; rows add up to the totals above)")
    say(f"  {'variant':16s} " + " ".join(f"{b:>10s}" for b in s21.BIN_LABELS))
    summary["bin_wbmae"] = {}
    for k in [CONTROL] + variants:
        bw = np.mean([bin_w[p][k].mean(0) for p in "US"], axis=0)
        summary["bin_wbmae"][k] = [float(x) for x in bw]
        say(f"  {k:16s} " + " ".join(f"{x:10.2f}" for x in bw))
    gd = np.array(summary["bin_wbmae"][CONTROL]) - np.array(summary["bin_wbmae"][DEPTH])
    far_share = float(gd[2:].sum() / gd.sum()) if abs(gd.sum()) > 1e-9 else float("nan")
    summary["depth_gain_by_bin"] = [float(x) for x in gd]
    summary["depth_far_share"] = far_share
    say("  n2_depth gain by bin (s): " + ", ".join(f"{b} {g:+.2f}" for b, g in zip(s21.BIN_LABELS, gd))
        + f"; far bins' share of the gain {100 * far_share:.0f}% (mechanism, reported, not gated)")

    g_d = gains[DEPTH]["macro"]["gain"]
    if args.screen:
        ok = g_d >= SCREEN_MIN_GAIN and near_loss <= SCREEN_MAX_NEAR_LOSS
        say(f"\nSTAGE 1 screen (repeat 1): n2_depth macro gain {g_d:+.2f} s (need >= {SCREEN_MIN_GAIN}); "
            f"[0,40) MAE change {near_loss:+.2f} s (need <= {SCREEN_MAX_NEAR_LOSS})")
        say(f"  -> {'CONTINUE to stage 2 (repeats 2-3)' if ok else 'STOP: record the screen as the result'}")
        if not ok and NEARFAR in gains and gains[NEARFAR]["macro"]["gain"] >= SCREEN_NEARFAR_NOTE:
            say(f"  n2_nearfar gains {gains[NEARFAR]['macro']['gain']:+.2f} s (>= {SCREEN_NEARFAR_NOTE}): record it as "
                "the hypothesis of its own experiment")
        summary["rule"] = {"screen": bool(ok)}
        summary["candidate"] = None
    else:
        fresh = [r for r in all_reps if r > 0]
        g_fresh = (macro_of(S, sc, CONTROL, fresh)["macro"] - macro_of(S, sc, DEPTH, fresh)["macro"]) if fresh else float("nan")
        summary["fresh_gain"] = g_fresh
        gm = gains[DEPTH]
        checks = {
            f"1 n2_depth macro gain CI above 0 and gain >= {MIN_GAIN} s": gm["macro"]["ci"][0] > 0 and g_d >= MIN_GAIN,
            "2 neither group hurt (CI not entirely below 0)": gm["seen"]["ci"][1] >= 0 and gm["unseen"]["ci"][1] >= 0,
            f"3 gain on repeats 2-3 alone >= {FRESH_MIN_GAIN} s ({g_fresh:+.2f})": bool(g_fresh >= FRESH_MIN_GAIN),
            f"4 [0,40) MAE not worse by more than {NEAR_TOL} s ({near_loss:+.2f})": near_loss <= NEAR_TOL,
            f"5 early-onset loss not more than {EARLY_TOL:.0f} s": summary["early"]["mean"] <= EARLY_TOL,
        }
        say("\nDecision rule (SO-025 record; check 6, streaming cost, is measured at packaging)")
        for k, ok in checks.items():
            say(f"  {'PASS' if ok else 'FAIL'}  {k}")
        verdict = all(checks.values())
        say(f"  -> {'CANDIDATE: package it (check 6 at packaging)' if verdict else 'NOT a candidate'}")
        summary["rule"] = {k: bool(ok) for k, ok in checks.items()}
        summary["candidate"] = verdict

    finish(summary, oof_store, s0)
    if not args.screen:
        shutil.rmtree(cache, ignore_errors=True)  # the screen keeps its folds for stage 2


if __name__ == "__main__":
    main()
