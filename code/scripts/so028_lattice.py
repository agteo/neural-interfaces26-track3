"""SO-028: a lattice (onset-epoch) classifier and seed-bagging against the best clean package (near/far + table).

On the 30 s grid the target is phase + 30 k, (phase = (-t) mod 30), so the problem is choosing the epoch k. A
21-class boosting classifier (k = 0..19, plus 600 s) on the 240 `n2_phase_nearfar` columns, trained with the
metric's window weights, gives a distribution over the lattice; the prediction is its weighted median, which is the
decision that minimises the expected weighted absolute error.

    n2_phase_nearfar       SO-026's regressor (reproduced fold by fold): the base of the comparator
    nearfar_bag            mean of 3 seeds of that regressor
    lattice                the classifier's median lattice value
    lattice_shifted        the lattice model with each held-out recording's phase shifted 5-25 s (downside)
  after CV, the SO-027 table (cross-fitted on sleepers, fixed design) is applied to each repeat's predictions:
    n2_phase_nearfar+table (comparator), nearfar_bag+table, lattice+table

Candidates (pre-registered): lattice, lattice+table, nearfar_bag+table. The screen picks the best; the full run
judges that one.

    python scripts/run.py so028 --screen   # stage 1: repeat 1 only
    python scripts/run.py so028            # stage 2: 3 repeats (reuses the screen's folds)
    python scripts/run.py so028 --test     # tiny settings, scratch output, never a result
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
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so025_state_scores as s25  # noqa: E402
import so026_phase as s26  # noqa: E402
import so027_phase_table as t27  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, REPO, WIN_S, default_data_dir  # noqa: E402
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

NEARFAR = "n2_phase_nearfar"
BAG = "nearfar_bag"
LATTICE = "lattice"
LAT_SHIFT = "lattice_shifted"
KEYS = [NEARFAR, BAG, LATTICE, LAT_SHIFT]
TAB = "+table"
COMPARATOR = NEARFAR + TAB
CANDIDATES = [LATTICE, LATTICE + TAB, BAG + TAB]
EPOCH_S = 30.0
N_LAT = 20                      # lattice classes k = 0..19 (phase + 30 k <= 595 s); class 20 = 600 s
BAG_SEEDS = (0, 1000, 2000)     # added to seed + rep; offset 0 is SO-026's regressor
LAT_PARAMS = dict(loss="log_loss", learning_rate=0.1, max_iter=100, max_leaf_nodes=15, min_samples_leaf=200,
                  max_features=0.5, early_stopping=False)  # as the N2 classifier (SO-021 CLF_PARAMS)

SEALED_OFFSET = 44.42 - 43.38   # SO-023/SO-024: 3-repeat CV minus the sealed score of the same model
SCREEN_MAX = 41.1               # stage 1: best candidate's repeat-1 macro (repeat 1 ran ~0.1 s above 3 repeats)
FULL_MAX = 41.0                 # stage 2: 3-repeat macro (projected sealed < 40 with SEALED_OFFSET)
FRESH_MAX = 41.2                # stage 2: repeats 2-3 alone
TABLE_SEEDS = 5
REPRO_TOL = 1e-6


# ------------------------------------------------------------------ lattice
def lattice_labels(y: np.ndarray, ph: np.ndarray) -> np.ndarray:
    k = np.clip(np.round((y - ph) / EPOCH_S), 0, N_LAT - 1).astype(int)
    return np.where(y >= CAP_S - 1e-6, N_LAT, k)


def lattice_values(ph: np.ndarray) -> np.ndarray:
    v = ph[:, None] + EPOCH_S * np.arange(N_LAT)[None, :]
    return np.concatenate([v, np.full((len(ph), 1), CAP_S)], axis=1)  # ascending in every row


def lattice_decision(P: np.ndarray, ph: np.ndarray) -> np.ndarray:
    """Median of the predicted distribution over the window's lattice values."""
    c = np.cumsum(P, axis=1)
    idx = np.argmax(c >= 0.5 * c[:, -1:], axis=1)
    return lattice_values(ph)[np.arange(len(ph)), idx]


def fit_lattice(X, lab, w, train, seed):
    params = dict(LAT_PARAMS)
    if ab.FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], ab.FAST["iter_cap"])
    idx = np.flatnonzero(train)[:: ab.FAST["step"]]
    model = HistGradientBoostingClassifier(**params, random_state=seed)
    model.fit(X[idx], lab[idx], sample_weight=w[idx] / w[idx].mean())  # the metric's weights, as the regressor
    return model


def proba(model, X) -> np.ndarray:
    P = np.zeros((len(X), N_LAT + 1))
    P[:, model.classes_] = model.predict_proba(X)
    return P


# ------------------------------------------------------------------ cross-validation
def fold_predictions(S, C, NF, X_ctrl, X_ph, ph, ph_shift, fold, k, proto, rep, seed, n_inner) -> dict:
    te_rec = fold == k
    tr_rec = ~te_rec
    tr_pre, te_pre = tr_rec[S.rec], te_rec[S.rec]
    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])  # as SO-021 / SO-023 / SO-025 / SO-026
    inner = s21.inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    tr_c, te_c = tr_rec[C["rec"]], te_rec[C["rec"]]
    ctx = {}
    for name, (fn, usable) in s25.scorers(C, None, NF, [s25.NEARFAR], seed + rep).items():
        s = np.zeros(len(C["rec"]))
        for j in range(n_inner):
            in_j = (inner == j)[C["rec"]]
            if in_j.any():
                s[in_j] = fn(np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j))
        s[te_c] = fn(np.flatnonzero(tr_c & usable), np.flatnonzero(te_c))
        ctx[name] = s21.score_context(C["rec"], s)[C["pre_pos"]]
    X = np.concatenate([X_ctrl, ctx["n2"], X_ph, ctx["nearfar"]], axis=1)  # SO-026's n2_phase_nearfar columns
    ph_col = X_ctrl.shape[1] + ctx["n2"].shape[1]

    bag = [ab.fit_predict(X, S.y, S.w, tr_pre, te_pre, seed + rep + off) for off in BAG_SEEDS]
    out = {NEARFAR: bag[0], BAG: np.mean(bag, axis=0)}
    model = fit_lattice(X, lattice_labels(S.y, ph), S.w, tr_pre, seed + rep)
    X_te = X[te_pre]
    out[LATTICE] = lattice_decision(proba(model, X_te), ph[te_pre])
    X_te[:, ph_col] = ph_shift[te_pre]
    out[LAT_SHIFT] = lattice_decision(proba(model, X_te), ph_shift[te_pre])
    return out


def run_cv(S, C, NF, X_ctrl, X_ph, ph, ph_shift, repeats, folds, seed, n_inner, cache, ref_cache, say):
    oof = {p: {v: np.zeros((repeats, len(S.y))) for v in KEYS} for p in "US"}
    started, first, checked = time.time(), None, 0
    for rep, fold_sets in fold_stream(S, repeats, folds, seed):
        for proto in "US":
            fold = fold_sets[proto]
            for k in range(folds):
                te_pre = (fold == k)[S.rec]
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                chunk = ab.load_chunk(path, KEYS, int(te_pre.sum()))
                cached = chunk is not None
                if chunk is None:
                    t0 = time.time()
                    chunk = fold_predictions(S, C, NF, X_ctrl, X_ph, ph, ph_shift, fold, k, proto, rep, seed,
                                             n_inner)
                    ab.save_chunk(path, chunk)
                    if first is None:
                        first = time.time() - t0
                        say(f"  timing: one outer fold (score fits + 3 regressors + lattice classifier) took "
                            f"{first:.0f} s; {2 * folds * repeats} folds are about "
                            f"{2 * folds * repeats * first / 60:.0f} min")
                ref = ref_cache / f"r{rep}_{proto}_f{k}.npz" if ref_cache else None
                if ref is not None and ref.exists():
                    with np.load(ref) as z:
                        diff = float(np.abs(z[NEARFAR] - chunk[NEARFAR]).max())
                    if diff > REPRO_TOL:
                        raise SystemExit(f"reproduction check failed: n2_phase_nearfar fold r{rep} {proto} f{k} "
                                         f"differs from SO-026's by {diff:.2e} s")
                    checked += 1
                for v in KEYS:
                    oof[proto][v][rep][te_pre] = chunk[v]
                say(f"  repeat {rep + 1}/{repeats} protocol {proto} fold {k + 1}/{folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
    if checked:
        say(f"CHECK: {checked} n2_phase_nearfar folds equal SO-026's saved folds to {REPRO_TOL:g} s -> OK")
    return oof, first


# ------------------------------------------------------------------ evaluation
def evaluate(S, oof, repeats, ph, table_seeds, seed):
    """Per-recording W-bMAE, per-bin parts and [0,40) bias for every variant, shape (repeats, n_rec)."""
    names = KEYS + [v + TAB for v in (NEARFAR, BAG, LATTICE)]
    pr = {v: {p: np.zeros((repeats, S.n_rec)) for p in "US"} for v in names}
    pb = {v: {p: np.zeros((repeats, 4, S.n_rec)) for p in "US"} for v in names}
    bias = {v: 0.0 for v in names}
    held = {"U": np.ones(len(S.y), bool), "S": S.eligible[S.rec]}

    def add(v, rep, preds, wgt):
        for p in "US":
            err = S.scorer.coef * np.abs(preds[p] - S.y)
            pr[v][p][rep] += wgt * np.bincount(S.rec, weights=err, minlength=S.n_rec)
            for b in range(4):
                pb[v][p][rep, b] += wgt * np.bincount(S.rec, weights=err * (S.bin_idx == b), minlength=S.n_rec)
        bias[v] += wgt / repeats * float(np.mean([(preds[p] - S.y)[held[p] & (S.bin_idx == 0)].mean()
                                                  for p in "US"]))

    for rep in range(repeats):
        for v in KEYS:
            add(v, rep, {p: oof[p][v][rep] for p in "US"}, 1.0)
        for s in range(table_seeds):
            fw = (np.random.default_rng([seed, 27, s]).permutation(S.n_sub) % t27.N_CROSS)[S.subject_idx][S.rec]
            for v in (NEARFAR, BAG, LATTICE):
                out = t27.recalibrate(S, {p: oof[p][v][rep] for p in "US"}, True, fw, ph, ph)
                add(v + TAB, rep, out, 1.0 / table_seeds)
    return names, pr, pb, bias


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-028")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--screen", action="store_true", help="stage 1: repeat 1 only")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 2 folds, 2 inner folds, 100 bootstrap draws, 2 table seeds, "
                        "every 8th training window, at most 10 trees; output in C:\\bch\\tests\\SO-028")
    args = parser.parse_args()
    table_seeds = TABLE_SEEDS
    if args.screen:
        args.repeats = 1
    if args.test:
        args.repeats, args.folds, args.inner, args.boot, table_seeds = 1, 2, 2, 100, 2
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-028"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.post.exists():
        raise SystemExit(f"{args.post} not found: run `python scripts\\so021_extract_postonset.py` first")
    full = (args.folds, args.seed, args.inner) == (5, 33, 5) and not args.test
    suffix = "-screen" if args.screen else ""
    stage = "test" if args.test else "screen" if args.screen else "full"
    if stage == "full" and not (args.out / "summary-screen.json").exists():
        raise SystemExit("run the screen first (python scripts\\run.py so028 --screen): it picks the candidate")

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
    C = s21.build_combined(S, extra_names, e["feat"], P)
    NF = s25.nearfar_inputs(C)

    onset = S.sessions["n2_onset"].to_numpy(float)
    r30 = np.mod(onset, EPOCH_S)
    on_grid = np.isclose(r30, 0) | np.isclose(r30, EPOCH_S)
    X_ph = s26.phase_of(S.t)
    ph = X_ph[:, 0].astype(float)
    shift = np.random.default_rng([args.seed, 28]).integers(1, 6, S.n_rec) * WIN_S  # 5..25 s per recording
    ph_shift = np.mod(-S.t + shift[S.rec], EPOCH_S)
    lab = lattice_labels(S.y, ph)
    exact = np.isclose(lattice_values(ph)[np.arange(len(ph)), lab], S.y)

    say(f"SO-028  lattice classifier and seed-bagging vs near/far + table ({stage} run)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} windows; {args.repeats} x {args.folds}-fold CV per "
        f"protocol, {args.inner} inner folds; {N_LAT + 1} lattice classes")
    say(f"CHECK: the lattice holds the true target exactly in {100 * exact[on_grid[S.rec]].mean():.1f}% of on-grid "
        f"windows ({100 * exact[~on_grid[S.rec]].mean():.1f}% off the grid)")
    if not args.test and exact[on_grid[S.rec]].mean() < 0.999:
        raise SystemExit("lattice check failed")

    ref_cache = None
    if full:
        X_ph_shift26 = s26.phase_of(S.t, (np.random.default_rng([args.seed, 26]).integers(1, 6, S.n_rec)
                                          * WIN_S)[S.rec])
        ref_cache = ab.RESUME_ROOT / ("so026_" + s26.resume_key(S, C, NF, X_ph_shift26, args.folds, args.seed,
                                                                args.inner))
        if not ref_cache.exists():
            say(f"(SO-026's resume cache {ref_cache.name} is gone: the fold-by-fold check is skipped)")
            ref_cache = None
    h = hashlib.blake2b(digest_size=8)
    h.update(s21.resume_key(S, C, args.folds, args.seed, args.inner).encode())
    h.update(repr((KEYS, N_LAT, BAG_SEEDS, sorted(LAT_PARAMS.items()), s25.NEAR_S, s25.FAR_S,
                   ab.FAST["step"], ab.FAST["iter_cap"])).encode())
    for arr in (NF["lab"], NF["cw"], ph_shift):
        h.update(np.ascontiguousarray(arr).data)
    cache = ab.RESUME_ROOT / ("so028_" + h.hexdigest())
    cache.mkdir(parents=True, exist_ok=True)
    say(f"\nresume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds already saved "
        "(re-run the same command after a freeze to continue; stage 2 reuses stage 1)")
    oof, first = run_cv(S, C, NF, X_ctrl, X_ph, ph, ph_shift, args.repeats, args.folds, args.seed, args.inner,
                        cache, ref_cache, say)
    names, pr, pb, bias = evaluate(S, oof, args.repeats, ph, table_seeds, args.seed)
    all_reps = list(range(args.repeats))

    def macro(v, reps, sel=None):
        sel = np.ones(S.n_rec, bool) if sel is None else sel
        u = float(pr[v]["U"][reps].mean(0)[sel].mean())
        s = float(pr[v]["S"][reps].mean(0)[S.eligible & sel].mean())
        return dict(unseen=u, seen=s, macro=(u + s) / 2)

    summary: dict = {"stage": stage, "fold_seconds": first, "sealed_offset": SEALED_OFFSET, "absolute": {}}
    if full:
        ref = json.loads((REPO.parent / "experiments" / "results" / "SO-026" / "summary-screen.json").read_text())
        r = ref["absolute"][NEARFAR]["macro"]
        got = macro(NEARFAR, [0])["macro"]
        ok = abs(got - r) < REPRO_TOL
        summary["reproduction_ok"] = ok
        say(f"REPRODUCTION n2_phase_nearfar repeat-1 macro: {got:.4f} vs {r:.4f} (SO-026 screen) -> "
            f"{'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit("reproduction check failed")

    say("\nW-bMAE in seconds (lower is better), all repeats of this run; projected sealed = macro - "
        f"{SEALED_OFFSET:.2f}")
    say(f"  {'variant':26s} {'unseen':>8s} {'seen':>8s} {'macro':>8s} {'sealed?':>8s}")
    for v in names:
        a = macro(v, all_reps)
        summary["absolute"][v] = a
        tag = " *" if v in CANDIDATES else ("  (comparator)" if v == COMPARATOR else "")
        say(f"  {v:26s} {a['unseen']:8.2f} {a['seen']:8.2f} {a['macro']:8.2f} {a['macro'] - SEALED_OFFSET:8.2f}{tag}")
    say("  * pre-registered candidates")
    say("\nPer repeat, macro")
    summary["per_repeat"] = []
    for r in all_reps:
        row = {v: macro(v, [r])["macro"] for v in [COMPARATOR] + CANDIDATES}
        summary["per_repeat"].append(row)
        say(f"  repeat {r + 1}: " + "  ".join(f"{v} {x:.2f}" for v, x in row.items()))

    boot = ab.make_boot(S, args.boot, args.seed)
    mean = {v: {p: pr[v][p].mean(0) for p in "US"} for v in names}

    def gain(new, old, m=1):
        return boot(mean[old]["U"] - mean[new]["U"], mean[old]["S"] - mean[new]["S"], m=m)

    say("\nGain (s; positive = better), 95% sleeper-level bootstrap CI; candidates also family-wise (3)")
    say(f"  {'comparison':44s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    gains = {}
    for new, old in [(c, COMPARATOR) for c in CANDIDATES] + [(BAG, NEARFAR), (LATTICE, NEARFAR),
                                                              (LAT_SHIFT, LATTICE)]:
        g = gain(new, old, m=3 if new in CANDIDATES else 1)
        gains[f"{new} vs {old}"] = g
        say(f"  {(new + ' vs ' + old)[:44]:44s} {ab.fmt(g)}")
        if new in CANDIDATES:
            say(f"  {'  (family-wise)':44s} {ab.fmt(g, 'ci_fw')}")
    summary["gain"] = gains

    say("\nSubsets, macro")
    summary["subsets"] = {}
    for label, sel in (("on-grid", on_grid), ("off-grid", ~on_grid), ("test split", S.is_test)):
        row = {v: macro(v, all_reps, sel)["macro"] for v in [COMPARATOR] + CANDIDATES}
        summary["subsets"][label] = row
        say(f"  {label:10s} ({int(sel.sum()):3d} recs): " + "  ".join(f"{v} {x:.2f}" for v, x in row.items()))

    say("\nMacro W-bMAE split by true-time bin (rows add up to the totals); [0,40) mean signed error")
    say(f"  {'variant':26s} " + " ".join(f"{b:>10s}" for b in s21.BIN_LABELS) + "   [0,40) bias")
    summary["bin_wbmae"], summary["near_bias"] = {}, bias
    for v in names:
        bw = [float(np.mean([pb[v]["U"][:, b].mean(0).mean(), pb[v]["S"][:, b].mean(0)[S.eligible].mean()]))
              for b in range(4)]
        summary["bin_wbmae"][v] = bw
        say(f"  {v:26s} " + " ".join(f"{x:10.2f}" for x in bw) + f"   {bias[v]:+8.1f}")

    if args.screen or args.test:
        sm = {c: macro(c, [0])["macro"] for c in CANDIDATES}
        pick = min(sm, key=sm.get)
        ok = sm[pick] <= SCREEN_MAX
        summary["pick"], summary["rule"] = pick, {"screen": bool(ok)}
        say(f"\nSTAGE 1 screen (repeat 1): best candidate {pick} {sm[pick]:.2f} (need <= {SCREEN_MAX}; projected "
            f"sealed {sm[pick] - SEALED_OFFSET:.2f})")
        say(f"  -> {'CONTINUE to stage 2 with ' + pick if ok else 'STOP: no clean path below 40 from this design'}")
    else:
        pick = json.loads((args.out / "summary-screen.json").read_text())["pick"]
        fresh = [r for r in all_reps if r > 0]
        a, f = macro(pick, all_reps)["macro"], macro(pick, fresh)["macro"]
        g = gains[f"{pick} vs {COMPARATOR}"]
        checks = {
            f"1 {pick} 3-repeat macro <= {FULL_MAX} ({a:.2f}; projected sealed {a - SEALED_OFFSET:.2f})": a <= FULL_MAX,
            f"2 repeats 2-3 alone <= {FRESH_MAX} ({f:.2f})": f <= FRESH_MAX,
            "3 gain over near/far + table: family-wise macro interval above 0": g["macro"]["ci_fw"][0] > 0,
            "4 neither protocol hurt (interval not entirely below 0)": g["unseen"]["ci"][1] >= 0
            and g["seen"]["ci"][1] >= 0,
        }
        say(f"\nDecision rule (SO-028 record), candidate fixed by the screen: {pick}")
        for k, okk in checks.items():
            say(f"  {'PASS' if okk else 'FAIL'}  {k}")
        verdict = all(checks.values())
        summary["pick"], summary["rule"], summary["candidate"] = pick, {k: bool(v) for k, v in checks.items()}, verdict
        say(f"  -> {'CANDIDATE: package ' + pick if verdict else 'NOT a candidate: do not upload'}")

    (args.out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    (args.out / f"report{suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / f"oof_predictions{suffix}.npz", rec=S.rec, t=S.t, y=S.y,
                        **{f"{p}_{v}_r{r + 1}": oof[p][v][r].astype(np.float32)
                           for p in "US" for v in KEYS for r in all_reps})
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post,
                                      "seed": args.seed}, name=f"provenance{suffix}.json")
    print(f"outputs: {args.out}")
    if not args.screen and not args.test:
        shutil.rmtree(cache, ignore_errors=True)  # the screen keeps its folds for stage 2


if __name__ == "__main__":
    main()
