"""SO-020: does a latent-onset Bayesian filter beat independent per-window predictions?

All windows of a recording are evidence about one fixed number, the onset time, and the target
falls by exactly one 5 s step per window. The SO-016 model (`eeg_time_extra`) predicts each window
separately from the window plus fixed EMAs. Here a classifier gives, per window, the probability of
8 remaining-time classes, and a filter over the remaining time r combines the windows:

    state     m = whole windows remaining after this one (r in [5m, 5m + 5)), m = 0 .. M
    prior     smoothed training distribution of the number of windows per recording, raised to gamma
    update    posterior(m) <- shift-down(posterior)(m) x (p(class(m) | x_t) / p(class))^alpha
              (shift-down = time passes; eps mixes in a jitter of one window either way)
    decision  weighted median of the posterior with the metric's per-window weights omega(r)

Variants (the record SO-020 has the rationale and the decision rule):

    eeg_time_extra   control (SO-016 regressor, 227 columns)
    post_single      classifier on the 225 EEG columns, prior(t) x likelihood of the current window only
    filter           the same classifier with the full filter: the primary comparison
    filter_raw       classifier on the 53 instantaneous columns only, full filter: secondary

``alpha``, ``eps`` and ``gamma`` are chosen from a pre-declared grid by cross-fitting: for the outer
fold k they minimise the mean W-bMAE of that protocol on the recordings of the other folds (their
class probabilities are out-of-fold), and are applied to fold k. The harness (setup, control, folds,
bootstrap, resume cache) is imported from SO-015.

Usage (after so016_extract_features.py), from 2026-competition:
    python scripts/run.py so020 --test        # tiny settings, scratch output; also times one classifier fit
    python scripts/run.py so020               # CPU only; estimate 2-4 h; crash-safe (re-run the same command)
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
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, EDGES, REPO, WIN_S, default_data_dir  # noqa: E402
from so008_countdown_experiment import EARLY_ONSET_S, causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so012_seen_unseen import seen_folds  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402

CLASS_EDGES = np.array([20.0, 40.0, 65.0, 90.0, 200.0, 350.0, 600.0])  # 8 classes; y = 600 is the last
N_CLASS = len(CLASS_EDGES) + 1
CLF_PARAMS = dict(loss="log_loss", learning_rate=0.1, max_iter=100, max_leaf_nodes=15,
                  min_samples_leaf=300, l2_regularization=1.0, max_features=0.5, early_stopping=False)
CLF_STRIDE = 2            # every second training window (neighbouring windows are near-duplicates)
P_FLOOR = 1e-3            # floor on class probabilities, so no cell is ruled out by one window
ALPHAS = (0.2, 0.4, 0.6, 0.8, 1.0)
EPSS = (0.0, 0.02)
GAMMAS = (1.0, 0.5)
PRIOR_SD = 6.0            # cells (30 s) of Gaussian smoothing of the onset distribution
PRIOR_FLOOR = 0.02        # share of a uniform component in the prior (support for unusual lengths)
GRID_MARGIN = 12          # extra cells beyond the longest recording
VARIANTS = {"post_single": dict(src="full", memory=False),
            "filter": dict(src="full", memory=True),
            "filter_raw": dict(src="raw", memory=True)}
CONTROL = "eeg_time_extra"


# ------------------------------------------------------------------ the filter
def shift_down(p: np.ndarray, eps: float) -> np.ndarray:
    """Time passes: one window less remains. ``eps`` of the mass jitters by one window either way."""
    s = np.zeros_like(p)
    s[:, :-1] = p[:, 1:]
    if eps > 0:
        s2 = np.zeros_like(p)
        s2[:, :-2] = p[:, 2:]
        s = (1 - eps) * s + 0.5 * eps * p + 0.5 * eps * s2
    return s


def normalise(p: np.ndarray) -> np.ndarray:
    z = p.sum(1, keepdims=True)
    out = p / np.where(z > 0, z, 1.0)
    out[z[:, 0] <= 0, :] = 0.0
    out[z[:, 0] <= 0, 0] = 1.0  # a finished stream (all mass shifted out): park it at m = 0
    return out


def onset_prior(counts: np.ndarray, m_cells: int) -> np.ndarray:
    """Smoothed distribution of the number of windows per recording, on the cell grid."""
    hist = np.bincount(counts[counts > 0], minlength=m_cells)[:m_cells].astype(float)
    x = np.arange(m_cells)
    kern = np.exp(-0.5 * ((x[:, None] - x[None, :]) / PRIOR_SD) ** 2)
    smooth = kern @ hist
    smooth /= smooth.sum()
    return (1 - PRIOR_FLOOR) * smooth + PRIOR_FLOOR / m_cells


def run_filter(lr: np.ndarray, p0: np.ndarray, omega_cell: np.ndarray, cell_class: np.ndarray,
               alpha: float, eps: float, gamma: float, memory: bool) -> np.ndarray:
    """Point predictions for a batch of streams. ``lr`` is (B, K, N_CLASS) likelihood ratios.

    Step k reads only ``lr[:, k]`` and the state left by earlier steps (no look-ahead)."""
    b, k_max, _ = lr.shape
    base = p0 ** gamma
    base = base / base.sum()
    state = np.tile(base, (b, 1))
    pred = np.zeros((b, k_max))
    for k in range(k_max):
        state = normalise(shift_down(state, eps if memory else 0.0))
        like = lr[:, k, :] ** alpha
        cur = normalise(state * like[:, cell_class])
        if memory:
            state = cur
        cum = np.cumsum(cur * omega_cell, axis=1)
        idx = np.minimum((cum < 0.5 * cum[:, -1:]).sum(1), len(p0) - 1)
        pred[:, k] = np.minimum(WIN_S * idx + 0.5 * WIN_S, CAP_S)
    return pred


# ------------------------------------------------------------------ helpers
def fold_stream(S, repeats: int, folds: int, seed: int):
    """The fold assignments of ``ab.cv_scores`` (same random streams, same order), per repeat."""
    rng_u = np.random.default_rng(seed)
    rng_s = np.random.default_rng([seed, 12])
    for rep in range(repeats):
        fold_of_subject = np.empty(S.n_sub, int)
        fold_of_subject[rng_u.permutation(S.n_sub)] = np.arange(S.n_sub) % folds
        yield rep, {"U": fold_of_subject[S.subject_idx],
                    "S": seen_folds(S.subject_idx, S.eligible, folds, rng_s)}


def clf_fit_proba(X, cls, train, test, seed):
    params = dict(CLF_PARAMS)
    if ab.FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], ab.FAST["iter_cap"])
    idx = np.flatnonzero(train)[:: CLF_STRIDE * ab.FAST["step"]]
    model = HistGradientBoostingClassifier(**params, random_state=seed)
    model.fit(X[idx], cls[idx])
    out = np.zeros((int(test.sum()), N_CLASS))
    out[:, model.classes_] = model.predict_proba(X[test])
    out = np.clip(out, P_FLOOR, None)
    return (out / out.sum(1, keepdims=True)).astype(np.float32)


def resume_key(S, X_full, X_raw, repeats, folds, seed) -> str:
    h = hashlib.blake2b(digest_size=8)
    h.update(repr((repeats, folds, seed, sorted(CLF_PARAMS.items()), CLF_STRIDE, CLASS_EDGES.tolist(),
                   ab.FAST["step"], ab.FAST["iter_cap"])).encode())
    for arr in (S.y, S.rec, S.subject_idx, X_full, X_raw):
        h.update(np.ascontiguousarray(arr).data)
    return h.hexdigest()


def padded(S, kk, k_max, values, fill=0.0):
    out = np.full((S.n_rec, k_max), fill, dtype=np.float64)
    out[S.rec, kk] = values
    return out


def grid_for(memory: bool):
    return [(a, e, g) for a in ALPHAS for e in (EPSS if memory else (0.0,)) for g in GAMMAS]


# ------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-020")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check (a few minutes): 1 repeat x 2 folds, 100 bootstrap draws, every 8th "
                        "training window, at most 10 trees; output in C:\\bch\\tests\\SO-020, uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.boot = 1, 2, 100
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-020"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, "
              "it is not a result.", flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t), \
        "extra-feature cache does not match the windows (rebuild with so016_extract_features.py --force)"
    extra_names = [str(s) for s in e["names"]]
    X_blk, _, _ = causal_features(S.rec, S.t, e["feat"], extra_names)
    n_base, n_extra = len(S.base_names), len(extra_names)
    X_ctrl = np.concatenate([S.X_eeg, S.X_time, X_blk], axis=1)
    X_full = np.concatenate([S.X_eeg, X_blk], axis=1)                       # no time columns
    X_raw = np.concatenate([S.X_eeg[:, :n_base], X_blk[:, :n_extra]], axis=1)  # instantaneous columns
    assert (X_ctrl.shape[1], X_full.shape[1], X_raw.shape[1]) == (227, 225, 53), \
        (X_ctrl.shape[1], X_full.shape[1], X_raw.shape[1])
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    # window geometry: stream position k (0-based), padded matrices
    kk = np.rint(S.t / WIN_S).astype(int) - 1
    counts = np.bincount(S.rec, minlength=S.n_rec)
    k_max = int(counts.max())
    assert kk.min() == 0 and kk.max() == k_max - 1
    m_cells = k_max + GRID_MARGIN
    cell_center = WIN_S * np.arange(m_cells) + 0.5 * WIN_S
    cell_class = np.digitize(np.minimum(cell_center, CAP_S), CLASS_EDGES)
    cell_bin = np.digitize(np.minimum(cell_center, CAP_S), EDGES[1:-1])
    cls = np.digitize(S.y, CLASS_EDGES)
    y_pad = padded(S, kk, k_max, S.y)
    coef_pad = padded(S, kk, k_max, S.w)
    valid = padded(S, kk, k_max, 1.0) > 0
    bin_pad = padded(S, kk, k_max, S.bin_idx).astype(int)
    say("SO-020  latent-onset Bayesian filter vs independent per-window predictions")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} windows; {args.repeats} x {args.folds}-fold CV per "
        f"protocol; {N_CLASS} classes, {m_cells} cells; inputs: full {X_full.shape[1]} cols, raw {X_raw.shape[1]} cols; "
        f"class shares " + " ".join(f"{100 * float((cls == c).mean()):.1f}%" for c in range(N_CLASS)))

    # ---- control (SO-015 harness: also the best constant) --------------------------------
    res = ab.cv_scores(S, {CONTROL: X_ctrl}, args.repeats, args.folds, args.seed, say)
    mean = {p: dict(d) for p, d in res.mean.items()}
    bins = {p: dict(d) for p, d in res.bins.items()}
    parity: dict = {}
    ref_file = REPO.parent / "experiments" / "results" / "SO-016" / "summary.json"
    if ref_file.exists() and (args.repeats, args.folds, args.seed) == (3, 5, 33):
        ref = json.loads(ref_file.read_text())["absolute"][CONTROL]
        u, s = float(mean["U"][CONTROL].mean()), float(mean["S"][CONTROL][S.eligible].mean())
        for label, got, want in [("unseen", u, ref["unseen"]), ("seen", s, ref["seen"]),
                                 ("macro", (u + s) / 2, ref["macro"])]:
            parity[label] = abs(got - want) < 1e-6
            say(f"PARITY control {label}: {got:.4f} vs {want:.4f} (SO-016) -> {'OK' if parity[label] else 'MISMATCH'}")
        if not all(parity.values()):
            raise SystemExit("parity of the control with SO-016 failed")
    else:
        say("(parity check skipped: it needs the default 3 repeats x 5 folds, seed 33)")

    # ---- out-of-fold class probabilities (resume cache per fold) -------------------------
    cache = ab.RESUME_ROOT / ("so020_" + resume_key(S, X_full, X_raw, args.repeats, args.folds, args.seed))
    cache.mkdir(parents=True, exist_ok=True)
    say(f"classifier resume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} of "
        f"{args.repeats * 2 * args.folds} folds already saved")
    started, timed = time.time(), False
    probs: dict = {}
    for rep, fold_sets in fold_stream(S, args.repeats, args.folds, args.seed):
        for proto in "US":
            fold = fold_sets[proto]
            oof = {k: np.zeros((len(S.y), N_CLASS), np.float32) for k in ("full", "raw", "pi")}
            for k in range(args.folds):
                te_rec = fold == k
                tr_w, te_w = (~te_rec)[S.rec], te_rec[S.rec]
                n_te = int(te_w.sum())
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                chunk = ab.load_chunk(path, ["p_full", "p_raw", "pi"], n_te)
                cached = chunk is not None
                if chunk is None:
                    t0 = time.time()
                    pi = np.maximum(np.bincount(cls[tr_w], minlength=N_CLASS) / tr_w.sum(), 1e-6)
                    chunk = {"p_full": clf_fit_proba(X_full, cls, tr_w, te_w, args.seed + rep),
                             "p_raw": clf_fit_proba(X_raw, cls, tr_w, te_w, args.seed + rep),
                             "pi": np.tile(pi.astype(np.float32), (n_te, 1))}
                    ab.save_chunk(path, chunk)
                    if not timed:
                        say(f"  timing: two classifier fits + predictions took {time.time() - t0:.1f} s "
                            "(replaces the record's cost estimate)")
                        timed = True
                oof["full"][te_w], oof["raw"][te_w], oof["pi"][te_w] = chunk["p_full"], chunk["p_raw"], chunk["pi"]
                say(f"  repeat {rep + 1}/{args.repeats} protocol {proto} fold {k + 1}/{args.folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
            probs[rep, proto] = (fold, oof)

    # ---- diagnostics of the single-window probabilities (repeat 0, protocol U) -------------
    fold0, oof0 = probs[0, "U"]
    p_true = oof0["full"][np.arange(len(cls)), cls]
    ll = float(-np.log(p_true).mean())
    ll_prior = float(-np.log(np.bincount(cls, minlength=N_CLASS)[cls] / len(cls)).mean())
    near = oof0["full"][:, :2].sum(1)
    which = np.minimum((near * 10).astype(int), 9)
    reliability = [(float(near[which == i].mean()), float((S.y[which == i] < 40).mean()), int((which == i).sum()))
                   for i in range(10) if (which == i).any()]
    say(f"\nSingle-window classifier (repeat 0, unseen protocol): log loss {ll:.3f} (class-frequency baseline "
        f"{ll_prior:.3f})")
    say("  reliability of P(remaining < 40 s): predicted vs observed share (windows)")
    for pm, om, n in reliability:
        say(f"    predicted {pm:.2f}  observed {om:.2f}  ({n})")

    # ---- causality check ----------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    tr_rec0 = fold0 != 0
    p0_chk = onset_prior(counts[tr_rec0], m_cells)
    omega_chk = np.array([S.w[tr_rec0[S.rec] & (S.bin_idx == b)].mean() for b in range(4)])[cell_bin]
    lr_chk_all = np.ones((S.n_rec, k_max, N_CLASS))
    lr_chk_all[S.rec, kk] = oof0["full"] / oof0["pi"]
    pick = rng.choice(np.flatnonzero(counts >= 40), size=12, replace=False)
    k0 = 20
    for memory in (True, False):
        a = run_filter(lr_chk_all[pick], p0_chk, omega_chk, cell_class, 0.6, 0.02, 0.5, memory)
        garbage = lr_chk_all[pick].copy()
        garbage[:, k0:] = rng.uniform(0.01, 10.0, garbage[:, k0:].shape)
        b = run_filter(garbage, p0_chk, omega_chk, cell_class, 0.6, 0.02, 0.5, memory)
        if not np.array_equal(a[:, :k0], b[:, :k0]):
            raise SystemExit("causality check failed: a prediction depends on later windows")
    say("\nCAUSALITY check: predictions of the first 20 windows do not change when later windows are replaced -> OK")

    # ---- filter evaluation with cross-fitted hyperparameters ------------------------------
    sc = {p: {v: np.zeros((args.repeats, S.n_rec)) for v in VARIANTS} for p in "US"}
    bin_err = {p: {v: np.zeros(4) for v in VARIANTS} for p in "US"}
    chosen: dict = {v: [] for v in VARIANTS}
    for (rep, proto), (fold, oof) in probs.items():
        held_rec = np.ones(S.n_rec, bool) if proto == "U" else S.eligible
        lr_pad = {}
        for src in ("full", "raw"):
            lr_pad[src] = np.ones((S.n_rec, k_max, N_CLASS))
            lr_pad[src][S.rec, kk] = oof[src] / np.maximum(oof["pi"], 1e-6)
        fold_prior = {}
        for k in range(args.folds):
            tr_rec = fold != k
            tr_w = tr_rec[S.rec]
            omega_bin = np.array([S.w[tr_w & (S.bin_idx == b)].mean() for b in range(4)])
            fold_prior[k] = (onset_prior(counts[tr_rec], m_cells), omega_bin[cell_bin])
        for v, spec in VARIANTS.items():
            grid = grid_for(spec["memory"])
            preds = np.zeros((len(grid), S.n_rec, k_max), np.float32)
            score = np.zeros((len(grid), S.n_rec))
            for gi, (alpha, eps, gamma) in enumerate(grid):
                for k in range(args.folds):
                    recs = np.flatnonzero((fold == k) & held_rec & (counts > 0))
                    if len(recs) == 0:
                        continue
                    p0, omega_cell = fold_prior[k]
                    km = int(counts[recs].max())
                    pr = run_filter(lr_pad[spec["src"]][recs, :km], p0, omega_cell, cell_class,
                                    alpha, eps, gamma, spec["memory"])
                    preds[gi, recs, :km] = pr
                    score[gi, recs] = (coef_pad[recs, :km] * np.abs(pr - y_pad[recs, :km]) * valid[recs, :km]).sum(1)
            final = np.zeros((S.n_rec, k_max))
            for k in range(args.folds):
                recs = np.flatnonzero((fold == k) & held_rec & (counts > 0))
                if len(recs) == 0:
                    continue
                others = held_rec & (fold != k) & (fold >= 0) & (counts > 0)
                best = int(np.argmin(score[:, others].mean(1)))
                final[recs] = preds[best, recs]
                sc[proto][v][rep, recs] = score[best, recs]
                chosen[v].append(dict(repeat=rep, protocol=proto, fold=k, alpha=grid[best][0],
                                      eps=grid[best][1], gamma=grid[best][2]))
            err = np.abs(final - y_pad)
            for b in range(4):
                m = valid & (bin_pad == b) & held_rec[:, None]
                bin_err[proto][v][b] += err[m].mean() / args.repeats
        say(f"  filter evaluation repeat {rep + 1}/{args.repeats} protocol {proto} done "
            f"({time.time() - started:.0f} s)")
    for p in "US":
        for v in VARIANTS:
            mean[p][v] = sc[p][v].mean(0)
            bins[p][v] = bin_err[p][v]

    # ---- report -------------------------------------------------------------------------
    boot = ab.make_boot(S, args.boot, args.seed)
    variants = [CONTROL] + list(VARIANTS)
    cols = {CONTROL: 227, "post_single": 225, "filter": 225, "filter_raw": 53}
    summary: dict = {"parity": parity, "absolute": {}, "gain_over_constant": {}, "gain_over_control": {},
                     "gain_over_post_single": {}, "bin_mae": {}, "early": {}, "selected": {},
                     "single_window": dict(log_loss=ll, log_loss_class_frequencies=ll_prior,
                                           reliability=reliability)}
    say("\nW-bMAE in seconds (lower is better)")
    say(f"  {'variant':18s} {'cols':>5s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    for v in ["constant"] + variants:
        u, s = float(mean["U"][v].mean()), float(mean["S"][v][S.eligible].mean())
        summary["absolute"][v] = dict(unseen=u, seen=s, macro=(u + s) / 2)
        summary["bin_mae"][v] = {p: [float(x) for x in bins[p][v]] for p in "US"}
        say(f"  {v:18s} {cols.get(v, 0):5d} {u:8.2f} {s:8.2f} {(u + s) / 2:8.2f}")

    say("\nGain over the best constant (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'variant':18s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    for v in variants:
        r = boot(mean["U"]["constant"] - mean["U"][v], mean["S"]["constant"] - mean["S"][v])
        summary["gain_over_constant"][v] = r
        say(f"  {v:18s} {ab.fmt(r)}")
    say(f"\nGain over the control `{CONTROL}` (s; positive = the change helps). `filter_raw`: family-wise "
        "macro interval (2 comparisons) in the last column.")
    say(f"  {'variant':18s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}   macro, family-wise CI")
    for v in VARIANTS:
        m = 2 if v == "filter_raw" else 1
        r = boot(mean["U"][CONTROL] - mean["U"][v], mean["S"][CONTROL] - mean["S"][v], m)
        summary["gain_over_control"][v] = r
        extra = f"   [{r['macro']['ci_fw'][0]:+6.2f},{r['macro']['ci_fw'][1]:+6.2f}]" if m > 1 else ""
        say(f"  {v:18s} {ab.fmt(r)}{extra}")
    say("\nMechanism: gain of the filter over `post_single` (s; positive = filtering helps)")
    for v in ("filter", "filter_raw"):
        r = boot(mean["U"]["post_single"] - mean["U"][v], mean["S"]["post_single"] - mean["S"][v])
        summary["gain_over_post_single"][v] = r
        say(f"  {v:18s} {ab.fmt(r)}")

    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): W-bMAE change vs the control (s; positive = worse)")
    for v in VARIANTS:
        d_u = float((mean["U"][v] - mean["U"][CONTROL])[S.early].mean())
        d_s = float((mean["S"][v] - mean["S"][CONTROL])[S.early & S.eligible].mean())
        summary["early"][v] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
        say(f"  {v:18s} unseen {d_u:+6.2f}  seen {d_s:+6.2f}  mean {(d_u + d_s) / 2:+6.2f}")

    say("\nMAE per true-time bin (s), mean of the two protocols")
    say(f"  {'variant':18s} " + " ".join(f"{b:>10s}" for b in ["[0,40)", "[40,90)", "[90,300)", "[300,600]"]))
    for v in ["constant"] + variants:
        bm = np.mean([summary["bin_mae"][v][p] for p in "US"], axis=0)
        say(f"  {v:18s} " + " ".join(f"{x:10.1f}" for x in bm))

    say("\nSelected hyperparameters (number of outer folds that chose each value; 2 protocols x repeats x folds)")
    for v in VARIANTS:
        sel = chosen[v]
        summary["selected"][v] = sel
        for key, values in (("alpha", ALPHAS), ("eps", EPSS if VARIANTS[v]["memory"] else (0.0,)), ("gamma", GAMMAS)):
            say(f"  {v:12s} {key:6s} " + "  ".join(f"{x}: {sum(1 for c in sel if c[key] == x)}" for x in values))

    v = "filter"
    gc, gm = summary["gain_over_control"][v], summary["gain_over_post_single"][v]
    b = summary["bin_mae"]
    near_gain = [np.mean([b[CONTROL][p][i] - b[v][p][i] for p in "US"]) for i in (0, 1)]
    checks = {
        "1 macro gain over control, CI above 0 and gain >= 0.5 s": gc["macro"]["ci"][0] > 0 and gc["macro"]["gain"] >= 0.5,
        "2 mechanism: macro gain over post_single, CI above 0": gm["macro"]["ci"][0] > 0,
        "3 neither group hurt (CI not entirely below 0)": gc["seen"]["ci"][1] >= 0 and gc["unseen"]["ci"][1] >= 0,
        "4 error in [0,40) and [40,90) not worse by more than 0.2 s": all(x > -0.2 for x in near_gain),
        "5 early-onset loss not more than 20 s worse": summary["early"][v]["mean"] <= 20.0,
    }
    say(f"\nDecision rule on {v} (SO-020 record; check 6, streaming cost <= 8 ms per window, is measured at packaging)")
    say(f"  bin gains (s) [0,40) {near_gain[0]:+.2f}, [40,90) {near_gain[1]:+.2f}")
    for k, ok in checks.items():
        say(f"  {'PASS' if ok else 'FAIL'}  {k}")
    summary["rule"] = {k: bool(ok) for k, ok in checks.items()}

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "seed": args.seed})
    say(f"outputs: {args.out}")
    ab.clear_resume(res)
    shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
