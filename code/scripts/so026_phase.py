"""SO-026: does knowing where the window sits in the 30 s scoring epoch improve the SO-023 model?

    post_n2score       control: 233 columns, as SO-023
    n2_phase           control + phase = (-t) mod 30 (234): the primary comparison
    n2_phase_epoch     n2_phase + 4 epoch-aligned N2-score columns (238): stacking candidate
    n2_phase_nearfar   n2_phase + SO-025's six near/far-score columns (240): stacking candidate
    n2_phase_shifted   the n2_phase model with each held-out recording's phase shifted by 5-25 s (downside check)

86% of the onsets are multiples of 30 s from the recording start (the first N2 *epoch*), so (onset - t) mod 30
equals (-t) mod 30 there; trees cannot form this from t or log t. The control and the scores are SO-023/SO-025's,
call for call, so the control must reproduce SO-021's folds; the script stops otherwise.

    python scripts/run.py so026 --screen   # stage 1: repeat 1 only (10 folds)
    python scripts/run.py so026            # stage 2: 3 x 5 folds x 2 protocols (reuses stage 1's folds)
    python scripts/run.py so026 --test     # tiny settings, scratch output, never a result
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
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so025_state_scores as s25  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, REPO, WIN_S, default_data_dir  # noqa: E402
from so008_countdown_experiment import EARLY_ONSET_S, causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so012_seen_unseen import PARAMS  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

CONTROL = "post_n2score"
PHASE = "n2_phase"
EPOCH = "n2_phase_epoch"
NEARFAR = "n2_phase_nearfar"
SHIFTED = "n2_phase_shifted"
KEYS = [CONTROL, PHASE, EPOCH, NEARFAR, SHIFTED, "constant"]
STACK = (EPOCH, NEARFAR)
EPOCH_S = 30.0
EPOCH_NAMES = ["n2_epoch_mean", "n2_epoch_max", "n2_prev_epoch_mean", "n2_prev_epoch_max"]

SCREEN_MIN_GAIN = 0.5
MIN_GAIN = 0.5
FRESH_MIN_GAIN = 0.3
SHIFT_TOL = 1.5
EARLY_TOL = 20.0
STACK_MIN_GAIN = 0.3
REPRO_TOL = 1e-6


# ------------------------------------------------------------------ new columns
def phase_of(t: np.ndarray, offset: np.ndarray | float = 0.0) -> np.ndarray:
    """Seconds to the next 30 s epoch boundary, (-t) mod 30, as one float32 column (0, 5, ..., 25)."""
    return np.mod(-t + offset, EPOCH_S).astype(np.float32)[:, None]


def epoch_columns(rec: np.ndarray, t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Mean and max of score ``s`` over the current epoch's windows so far and over the previous epoch.

    Rows sorted by recording, then time. The window ending at ``t`` lies in epoch floor((t - 5) / 30); the
    previous epoch is complete whenever the current one has started. NaN where there is no previous epoch."""
    e = ((t - WIN_S) // EPOCH_S).astype(np.int64)
    key = rec.astype(np.int64) * 100_000 + e
    df = pd.DataFrame({"k": key, "s": s.astype(np.float64)})
    g = df.groupby("k", sort=False)["s"]
    cur_mean = (g.cumsum() / (g.cumcount() + 1)).to_numpy()
    cur_max = g.cummax().to_numpy()
    agg = g.agg(["mean", "max"])
    prev = agg.reindex(key - 1)
    return np.stack([cur_mean, cur_max, prev["mean"].to_numpy(), prev["max"].to_numpy()], axis=1).astype(np.float32)


def causality_check(S, seed, say) -> None:
    rng = np.random.default_rng([seed, 26, 1])
    counts = np.bincount(S.rec, minlength=S.n_rec)
    k0 = 20
    for r in rng.choice(np.flatnonzero(counts >= 40), size=12, replace=False):
        rows = np.flatnonzero(S.rec == r)
        s = rng.normal(0, 2, len(rows))
        a = epoch_columns(S.rec[rows], S.t[rows], s)
        s2 = s.copy()
        s2[k0:] = rng.normal(0, 5, len(rows) - k0)
        b = epoch_columns(S.rec[rows], S.t[rows], s2)
        if not np.array_equal(a[:k0], b[:k0], equal_nan=True):
            raise SystemExit("causality check failed: an epoch column depends on later windows")
    say("CHECK: the first 20 epoch-column rows of 12 streams do not change when later scores change -> OK")


def fit_model(X, y, w, train, seed):
    """``ab.fit_predict``'s regressor, returned so that it can predict twice (aligned and shifted phase)."""
    params = dict(PARAMS)
    if ab.FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], ab.FAST["iter_cap"])
    idx = np.flatnonzero(train)[:: ab.FAST["step"]]
    model = HistGradientBoostingRegressor(**params, random_state=seed)
    model.fit(X[idx], y[idx], sample_weight=w[idx] / w[idx].mean())
    return model


# ------------------------------------------------------------------ cross-validation
def fold_predictions(S, C, NF, X_ctrl, X_ph, X_ph_shift, fold, k, proto, rep, seed, n_inner, sweep) -> dict:
    te_rec = fold == k
    tr_rec = ~te_rec
    tr_pre, te_pre = tr_rec[S.rec], te_rec[S.rec]
    out = {"constant": np.full(int(te_pre.sum()), S.grid[sweep[:, tr_rec].mean(1).argmin()])}

    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])  # as SO-021 / SO-023 / SO-025
    inner = s21.inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    tr_c, te_c = tr_rec[C["rec"]], te_rec[C["rec"]]
    raw, ctx = {}, {}
    for name, (fn, usable) in s25.scorers(C, None, NF, [s25.NEARFAR], seed + rep).items():
        s = np.zeros(len(C["rec"]))
        for j in range(n_inner):
            in_j = (inner == j)[C["rec"]]
            if in_j.any():
                s[in_j] = fn(np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j))
        s[te_c] = fn(np.flatnonzero(tr_c & usable), np.flatnonzero(te_c))
        raw[name] = s[C["pre_pos"]]
        ctx[name] = s21.score_context(C["rec"], s)[C["pre_pos"]]
    base = np.concatenate([X_ctrl, ctx["n2"]], axis=1)
    out[CONTROL] = ab.fit_predict(base, S.y, S.w, tr_pre, te_pre, seed + rep)

    with_ph = np.concatenate([base, X_ph], axis=1)
    model = fit_model(with_ph, S.y, S.w, tr_pre, seed + rep)
    out[PHASE] = np.clip(model.predict(with_ph[te_pre]), 0.0, CAP_S)
    shifted = with_ph[te_pre].copy()
    shifted[:, -1] = X_ph_shift[te_pre, 0]
    out[SHIFTED] = np.clip(model.predict(shifted), 0.0, CAP_S)

    X_ep = epoch_columns(S.rec, S.t, raw["n2"])
    out[EPOCH] = ab.fit_predict(np.concatenate([with_ph, X_ep], axis=1), S.y, S.w, tr_pre, te_pre, seed + rep)
    out[NEARFAR] = ab.fit_predict(np.concatenate([with_ph, ctx["nearfar"]], axis=1), S.y, S.w, tr_pre, te_pre,
                                  seed + rep)
    return out


def resume_key(S, C, NF, X_ph_shift, folds, seed, n_inner) -> str:
    h = hashlib.blake2b(digest_size=8)
    h.update(s21.resume_key(S, C, folds, seed, n_inner).encode())
    h.update(repr((KEYS, EPOCH_S, EPOCH_NAMES, s25.NEAR_S, s25.FAR_S)).encode())
    for arr in (NF["lab"], NF["cw"], X_ph_shift):
        h.update(np.ascontiguousarray(arr).data)
    return h.hexdigest()


def run_cv(S, C, NF, X_ctrl, X_ph, X_ph_shift, repeats, folds, seed, n_inner, cache, ref_cache, say):
    sweep = np.stack([S.scorer.per_recording(np.full_like(S.y, c)) for c in S.grid])
    coef = S.scorer.coef
    sc = {p: {v: np.zeros((repeats, S.n_rec)) for v in KEYS} for p in "US"}
    bin_w = {p: {v: np.zeros((repeats, 4)) for v in KEYS} for p in "US"}
    near_bias = {p: {v: 0.0 for v in KEYS} for p in "US"}
    oof_store: dict[str, np.ndarray] = {}
    started, first, checked = time.time(), None, 0
    for rep, fold_sets in fold_stream(S, repeats, folds, seed):
        for proto in "US":
            fold = fold_sets[proto]
            oof = {v: np.zeros(len(S.y)) for v in KEYS}
            for k in range(folds):
                te_pre = (fold == k)[S.rec]
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                chunk = ab.load_chunk(path, KEYS, int(te_pre.sum()))
                cached = chunk is not None
                if chunk is None:
                    t0 = time.time()
                    chunk = fold_predictions(S, C, NF, X_ctrl, X_ph, X_ph_shift, fold, k, proto, rep, seed,
                                             n_inner, sweep)
                    ab.save_chunk(path, chunk)
                    if first is None:
                        first = time.time() - t0
                        say(f"  timing: one outer fold (4 regressors + score fits) took {first:.0f} s; "
                            f"{2 * folds * repeats} folds are about {2 * folds * repeats * first / 60:.0f} min")
                ref = ref_cache / f"r{rep}_{proto}_f{k}.npz" if ref_cache else None
                if ref is not None and ref.exists():
                    with np.load(ref) as z:
                        diff = float(np.abs(z[CONTROL] - chunk[CONTROL]).max())
                    if diff > REPRO_TOL:
                        raise SystemExit(f"reproduction check failed: control fold r{rep} {proto} f{k} differs from "
                                         f"SO-021's by {diff:.2e} s")
                    checked += 1
                for v in KEYS:
                    oof[v][te_pre] = chunk[v]
                say(f"  repeat {rep + 1}/{repeats} protocol {proto} fold {k + 1}/{folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
            held = np.ones(len(S.y), bool) if proto == "U" else S.eligible[S.rec]
            recs = np.ones(S.n_rec, bool) if proto == "U" else S.eligible
            for v in KEYS:
                sc[proto][v][rep] = S.scorer.per_recording(oof[v])
                contrib = coef * np.abs(oof[v] - S.y)
                bin_w[proto][v][rep] = [np.bincount(S.rec, weights=contrib * (S.bin_idx == b),
                                                    minlength=S.n_rec)[recs].mean() for b in range(4)]
                near_bias[proto][v] += float((oof[v] - S.y)[held & (S.bin_idx == 0)].mean()) / repeats
                oof_store[f"{proto}_{v}_r{rep + 1}"] = oof[v].astype(np.float32)
    if checked:
        say(f"CHECK: {checked} control folds equal SO-021's saved folds to {REPRO_TOL:g} s -> OK")
    return sc, bin_w, near_bias, oof_store, first


def macro_of(S, sc, v, reps, sel=None) -> dict:
    sel = np.ones(S.n_rec, bool) if sel is None else sel
    u = float(sc["U"][v][reps].mean(0)[sel].mean())
    s = float(sc["S"][v][reps].mean(0)[S.eligible & sel].mean())
    return dict(unseen=u, seen=s, macro=(u + s) / 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-026")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--screen", action="store_true", help="stage 1: repeat 1 only")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 2 folds, 2 inner folds, 100 bootstrap draws, every 8th "
                        "training window, at most 10 trees; output in C:\\bch\\tests\\SO-026")
    args = parser.parse_args()
    if args.screen:
        args.repeats = 1
    if args.test:
        args.repeats, args.folds, args.inner, args.boot = 1, 2, 2, 100
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-026"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.post.exists():
        raise SystemExit(f"{args.post} not found: run `python scripts\\so021_extract_postonset.py` first")
    full = (args.folds, args.seed, args.inner) == (5, 33, 5) and not args.test
    suffix = "-screen" if args.screen else ""

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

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
    NF = s25.nearfar_inputs(C)

    onset = S.sessions["n2_onset"].to_numpy(float)
    r30 = np.mod(onset, EPOCH_S)
    on_grid = np.isclose(r30, 0) | np.isclose(r30, EPOCH_S)
    X_ph = phase_of(S.t)
    shift = np.random.default_rng([args.seed, 26]).integers(1, 6, S.n_rec) * WIN_S  # 5..25 s per recording
    X_ph_shift = phase_of(S.t, shift[S.rec])

    stage = "test" if args.test else "screen" if args.screen else "full"
    say(f"SO-026  epoch phase on the SO-023 model ({stage} run)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} pre-onset windows; {args.repeats} x {args.folds}-fold "
        f"CV per protocol, {args.inner} inner folds")
    say(f"onsets on the 30 s grid: {int(on_grid.sum())} / {S.n_rec} ({100 * on_grid.mean():.1f}%); off-grid onsets "
        f">= {onset[~on_grid].min():.0f} s; train {100 * on_grid[S.is_train].mean():.1f}%, test "
        f"{100 * on_grid[S.is_test].mean():.1f}%")
    yy = np.mod(onset[S.rec] - S.t, EPOCH_S)
    agree = np.isclose(yy, X_ph[:, 0]) | np.isclose(np.abs(yy - X_ph[:, 0]), EPOCH_S)
    say(f"CHECK: on-grid windows whose (onset - t) mod 30 equals the phase column: "
        f"{100 * agree[on_grid[S.rec]].mean():.1f}%")
    causality_check(S, args.seed, say)

    ref_cache = None
    if full:
        ref_cache = ab.RESUME_ROOT / ("so021_" + s21.resume_key(S, C, args.folds, args.seed, args.inner))
        if not ref_cache.exists():
            say(f"(SO-021's resume cache {ref_cache.name} is gone: the fold-by-fold control check is skipped)")
            ref_cache = None
    cache = ab.RESUME_ROOT / ("so026_" + resume_key(S, C, NF, X_ph_shift, args.folds, args.seed, args.inner))
    cache.mkdir(parents=True, exist_ok=True)
    say(f"\nresume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds already saved "
        "(re-run the same command after a freeze to continue; stage 2 reuses stage 1)")
    sc, bin_w, near_bias, oof_store, first = run_cv(S, C, NF, X_ctrl, X_ph, X_ph_shift, args.repeats, args.folds,
                                                    args.seed, args.inner, cache, ref_cache, say)
    summary: dict = {"stage": stage, "fold_seconds": first, "checks_of_reproduction": {},
                     "on_grid": int(on_grid.sum())}
    all_reps = list(range(args.repeats))
    mean = {p: {k: a.mean(0) for k, a in d.items()} for p, d in sc.items()}

    if full:
        refs = [("SO-021 screen / SO-023 repeat 1",
                 REPO.parent / "experiments" / "results" / "SO-021" / "summary-screen.json", [0])]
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

    cols = {"constant": 0, CONTROL: 233, PHASE: 234, EPOCH: 238, NEARFAR: 240, SHIFTED: 234}
    show = ["constant", CONTROL, PHASE, EPOCH, NEARFAR, SHIFTED]
    boot = ab.make_boot(S, args.boot, args.seed)
    say("\nW-bMAE in seconds (lower is better), all repeats of this run")
    say(f"  {'variant':18s} {'cols':>5s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    summary["absolute"] = {}
    for k in show:
        a = macro_of(S, sc, k, all_reps)
        summary["absolute"][k] = a
        say(f"  {k:18s} {cols[k]:5d} {a['unseen']:8.2f} {a['seen']:8.2f} {a['macro']:8.2f}")
    say("\nPer repeat, macro gain over the control (n2_phase / n2_phase_epoch / n2_phase_nearfar / shifted)")
    summary["per_repeat"] = []
    for r in all_reps:
        c = macro_of(S, sc, CONTROL, [r])["macro"]
        g = {k: c - macro_of(S, sc, k, [r])["macro"] for k in (PHASE, EPOCH, NEARFAR, SHIFTED)}
        summary["per_repeat"].append(dict(control=c, **g))
        say(f"  repeat {r + 1}: control {c:6.2f}  gains " + " / ".join(f"{g[k]:+.2f}" for k in g))

    say("\nGain over the control `post_n2score` (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'comparison':26s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    gains = {}
    for v in (PHASE, SHIFTED):
        gains[v] = boot(mean["U"][CONTROL] - mean["U"][v], mean["S"][CONTROL] - mean["S"][v])
        say(f"  {v + ' vs control':26s} {ab.fmt(gains[v])}")
    say("Stacking: gain over `n2_phase`; second line family-wise (2 comparisons)")
    for v in STACK:
        gains[v] = boot(mean["U"][PHASE] - mean["U"][v], mean["S"][PHASE] - mean["S"][v], m=2)
        say(f"  {v + ' vs n2_phase':26s} {ab.fmt(gains[v])}")
        say(f"  {'  (family-wise)':26s} {ab.fmt(gains[v], 'ci_fw')}")
    summary["gain"] = gains

    say("\nOn-grid / off-grid recordings, macro (control -> n2_phase; shifted)")
    summary["grid_split"] = {}
    for label, sel in (("on-grid", on_grid), ("off-grid", ~on_grid)):
        c, p, sh = (macro_of(S, sc, k, all_reps, sel)["macro"] for k in (CONTROL, PHASE, SHIFTED))
        summary["grid_split"][label] = dict(control=c, phase=p, shifted=sh)
        say(f"  {label:9s} ({int(sel.sum()):3d} recs): {c:6.2f} -> {p:6.2f} ({c - p:+.2f}); shifted {sh:6.2f}")

    d_u = float((mean["U"][PHASE] - mean["U"][CONTROL])[S.early].mean())
    d_s = float((mean["S"][PHASE] - mean["S"][CONTROL])[S.early & S.eligible].mean())
    summary["early"] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): n2_phase change vs control "
        f"(positive = worse) unseen {d_u:+.2f}  seen {d_s:+.2f}  mean {(d_u + d_s) / 2:+.2f}")

    say("\nMacro W-bMAE split by true-time bin (s of the macro score; rows add up to the totals); [0,40) mean signed error")
    say(f"  {'variant':18s} " + " ".join(f"{b:>10s}" for b in s21.BIN_LABELS) + "   [0,40) bias")
    summary["bin_wbmae"], summary["near_bias"] = {}, {}
    for k in show[1:]:
        bw = np.mean([bin_w[p][k].mean(0) for p in "US"], axis=0)
        nb = float(np.mean([near_bias[p][k] for p in "US"]))
        summary["bin_wbmae"][k], summary["near_bias"][k] = [float(x) for x in bw], nb
        say(f"  {k:18s} " + " ".join(f"{x:10.2f}" for x in bw) + f"   {nb:+8.1f}")

    g_p = gains[PHASE]["macro"]["gain"]
    if args.screen:
        ok = g_p >= SCREEN_MIN_GAIN
        say(f"\nSTAGE 1 screen (repeat 1): n2_phase macro gain {g_p:+.2f} s (need >= {SCREEN_MIN_GAIN})")
        say(f"  -> {'CONTINUE to stage 2 (repeats 2-3)' if ok else 'STOP: record the screen as the result'}")
        summary["rule"] = {"screen": bool(ok)}
        summary["candidate"] = None
    else:
        fresh = [r for r in all_reps if r > 0]
        g_fresh = (macro_of(S, sc, CONTROL, fresh)["macro"] - macro_of(S, sc, PHASE, fresh)["macro"]) if fresh \
            else float("nan")
        shift_loss = -gains[SHIFTED]["macro"]["gain"]
        summary["fresh_gain"], summary["shift_loss"] = g_fresh, shift_loss
        gm = gains[PHASE]
        checks = {
            f"1 n2_phase macro gain CI above 0 and gain >= {MIN_GAIN} s": gm["macro"]["ci"][0] > 0 and g_p >= MIN_GAIN,
            "2 neither group hurt (CI not entirely below 0)": gm["seen"]["ci"][1] >= 0 and gm["unseen"]["ci"][1] >= 0,
            f"3 gain on repeats 2-3 alone >= {FRESH_MIN_GAIN} s ({g_fresh:+.2f})": bool(g_fresh >= FRESH_MIN_GAIN),
            f"4 shifted phase not worse than the control by more than {SHIFT_TOL} s ({shift_loss:+.2f})":
                shift_loss <= SHIFT_TOL,
            f"5 early-onset loss not more than {EARLY_TOL:.0f} s": summary["early"]["mean"] <= EARLY_TOL,
        }
        say("\nDecision rule (SO-026 record; check 6, streaming cost, is measured at packaging)")
        for k, ok in checks.items():
            say(f"  {'PASS' if ok else 'FAIL'}  {k}")
        verdict = all(checks.values())
        summary["rule"] = {k: bool(ok) for k, ok in checks.items()}
        summary["candidate"] = verdict
        pick = PHASE
        if verdict:
            qual = {v: gains[v]["macro"]["gain"] for v in STACK
                    if gains[v]["macro"]["gain"] >= STACK_MIN_GAIN and gains[v]["macro"]["ci_fw"][0] > 0}
            if qual:
                pick = max(qual, key=qual.get)
            say("  stacking: " + (", ".join(f"{v} qualifies ({g:+.2f} s)" for v, g in qual.items()) if qual
                                  else "no stacking variant qualifies"))
        summary["package"] = pick if verdict else None
        say(f"  -> {'CANDIDATE: package ' + pick + ' (check 6 at packaging)' if verdict else 'NOT a candidate'}")

    (args.out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    (args.out / f"report{suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / f"oof_predictions{suffix}.npz", rec=S.rec, t=S.t, y=S.y, **oof_store)
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post,
                                      "seed": args.seed}, name=f"provenance{suffix}.json")
    print(f"outputs: {args.out}")
    if not args.screen:
        shutil.rmtree(cache, ignore_errors=True)  # the screen keeps its folds for stage 2


if __name__ == "__main__":
    main()
