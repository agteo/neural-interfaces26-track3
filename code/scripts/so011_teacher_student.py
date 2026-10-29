"""SO-011: does a non-causal teacher improve the causal countdown student?

The SO-008 EEG model (``base``) is worse than a constant in the last 90 s before N2.
A *teacher* is trained on the same causal features plus non-causal ones (backward-in-time
exponential averages of the band-power features, i.e. what the EEG does in the following
minutes). It is used in training only. A *student* with the causal features alone is then
trained on ``(1 - lam) * y_true + lam * y_teacher``, with everything else identical to
SO-008 (features, per-window weights that make the loss exactly the metric, hyperparameters,
folds, seeds):

    base           SO-008: trained on the true countdown
    student_l050   lam = 0.5
    student_l100   lam = 1.0 (trained on the teacher's predictions only)

Leakage control: the teacher's labels for the training windows are out-of-fold. Inside each
outer training fold an inner subject-grouped CV (``INNER_FOLDS`` folds) produces them, so
neither teacher nor student ever sees the outer test fold, and the teacher never labels
windows it was fitted on. The inner folds use their own random generator, so the outer
fold assignment is exactly SO-008's (the ``base`` CV score must reproduce 50.4278).

Gate (SO-011 record): the teacher's own out-of-fold grouped-CV W-bMAE must beat ``base``
by at least 5 s, otherwise there is nothing to distill. Caveat, also in the record: a
recording's windows end at N2 onset, so any non-causal teacher implicitly knows where the
recording ends and can be near-oracle in the last bins. The gate is therefore a necessary
check, not evidence of usefulness; only the causal student's CV result decides.

Usage (after so008_extract_features.py), from 2026-competition, .venv active:
    python scripts/run.py so011 --test           # about a few minutes, tiny settings
    python scripts/run.py so011                  # ~40-60 min, CPU only (estimate)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
from benchmark_utils.metrics import binned_mae  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import (CAP_S, EDGES, REPO, WIN_S, Scorer,  # noqa: E402
                                   build_windows, default_data_dir, load_sessions)
from so007_bootstrap_time_only import cluster_bootstrap  # noqa: E402
from so008_countdown_experiment import (HALF_LIVES_S, causal_features,  # noqa: E402
                                        ema_nan)
from so008_extract_features import default_feature_path  # noqa: E402

PARAMS = dict(loss="absolute_error", learning_rate=0.06, max_iter=150, max_leaf_nodes=15,
              min_samples_leaf=300, l2_regularization=1.0, max_features=0.5,
              early_stopping=False)  # the SO-008 settings (SO-010 `base`)
LAMBDAS = {"student_l050": 0.5, "student_l100": 1.0}
INNER_FOLDS = 3
GATE_S = 5.0
EARLY_ONSET_S = 180.0
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"

# Quick `--test` mode shrinks the training cost only (every `step`-th training window,
# at most `iter_cap` trees); the real run uses the full settings.
FAST = {"step": 1, "iter_cap": None}


def fit_predict(X, y, w, train, test, seed):
    params = dict(PARAMS)
    if FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], FAST["iter_cap"])
    idx = np.flatnonzero(train)[:: FAST["step"]]
    model = HistGradientBoostingRegressor(**params, random_state=seed)
    model.fit(X[idx], y[idx], sample_weight=w[idx] / w[idx].mean())
    return np.clip(model.predict(X[test]), 0.0, CAP_S)


def teacher_features(X, rec, feat):
    """Causal matrix plus non-causal context: forward (future-looking) EMAs of every feature."""
    alphas = [1 - 0.5 ** (WIN_S / hl) for hl in HALF_LIVES_S]
    fwd = [np.full_like(feat, np.nan) for _ in alphas]
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(rec)) + 1, [len(rec)]])
    for s, e in zip(bounds[:-1], bounds[1:]):
        for k, a in enumerate(alphas):
            fwd[k][s:e] = ema_nan(feat[s:e][::-1], a)[::-1]
    n_f = feat.shape[1]
    back0 = X[:, n_f:2 * n_f]  # the backward EMA with the first half-life, from the causal matrix
    return np.concatenate([X] + fwd + [fwd[0] - back0], axis=1).astype(np.float32)


def teacher_oof(XT, y, w, rec, subject_idx, train_rec, seed, inner_rng):
    """Out-of-fold teacher predictions for the windows of the `train_rec` recordings."""
    subs = np.unique(subject_idx[train_rec])
    fold_of_subject = np.full(subject_idx.max() + 1, -1, int)
    fold_of_subject[subs[inner_rng.permutation(len(subs))]] = np.arange(len(subs)) % INNER_FOLDS
    fold = fold_of_subject[subject_idx]
    pred = np.zeros(len(y))
    for j in range(INNER_FOLDS):
        tr = train_rec & (fold != j)
        te = train_rec & (fold == j)
        pred[te[rec]] = fit_predict(XT, y, w, tr[rec], te[rec], seed)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--out", type=Path,
                        default=REPO.parent / "experiments" / "results" / "SO-011")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true",
                        help="run even if scripts differ from the committed copy (test runs only)")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 3 folds, 300 bootstrap draws, every 4th training "
                        "window, at most 30 trees; output in C:\\bch\\tests\\SO-011 (never in "
                        "experiments/results), uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.boot = 1, 3, 300
        FAST.update(step=4, iter_cap=30)
        args.out = TEST_ROOT / "SO-011"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, "
              "it is not a result.", flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)

    sessions = load_sessions(args.data)
    n_rec = len(sessions)
    win = build_windows(sessions)
    rec, t, y = win["rec"], win["t"], win["y"]
    z = np.load(args.features, allow_pickle=False)
    assert np.array_equal(z["rec"], rec) and np.allclose(z["t"], t) and np.allclose(z["y"], y)
    X, _, _ = causal_features(rec, t, z["feat"], [str(s) for s in z["names"]])
    XT = teacher_features(X, rec, z["feat"])
    scorer = Scorer(win, n_rec)
    w = scorer.coef
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    early = onset <= EARLY_ONSET_S
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    subj_names = np.array(sorted(sessions["subject"].unique()))
    subject_idx = np.searchsorted(subj_names, sessions["subject"].to_numpy())
    grid = np.arange(0.0, CAP_S + 1.0)
    sweep = np.stack([scorer.per_recording(np.full_like(y, c)) for c in grid])
    bin_idx = np.digitize(y, EDGES[1:-1])
    rng = np.random.default_rng(args.seed)  # outer folds: exactly SO-008's stream
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    students = list(LAMBDAS)
    names = ["base", "teacher"] + students
    say("SO-011  teacher-student distillation (EEG-only boosting, SO-008 features and folds)")
    say(f"{n_rec} recordings / {len(subj_names)} subjects / {len(y)} windows / {X.shape[1]} causal "
        f"features, {XT.shape[1]} teacher features; {args.repeats} x {args.folds}-fold grouped CV, "
        f"{INNER_FOLDS} inner folds; early-onset recordings: {int(early.sum())}")

    scores = {v: np.zeros((args.repeats, n_rec)) for v in names + ["constant"]}
    pooled_pred: dict[str, np.ndarray] = {}
    started = time.time()
    for rep in range(args.repeats):
        order = rng.permutation(len(subj_names))
        fold_of_subject = np.empty(len(subj_names), int)
        fold_of_subject[order] = np.arange(len(subj_names)) % args.folds
        fold = fold_of_subject[subject_idx]
        oof = {v: np.zeros(len(y)) for v in names}
        oof_const = np.zeros(len(y))
        for k in range(args.folds):
            tr_rec, te_rec = fold != k, fold == k
            tr_w, te_w = tr_rec[rec], te_rec[rec]
            oof_const[te_w] = grid[sweep[:, tr_rec].mean(1).argmin()]
            oof["base"][te_w] = fit_predict(X, y, w, tr_w, te_w, args.seed + rep)
            oof["teacher"][te_w] = fit_predict(XT, y, w, tr_w, te_w, args.seed + rep)
            inner_rng = np.random.default_rng([args.seed, rep, k])
            y_teacher = teacher_oof(XT, y, w, rec, subject_idx, tr_rec, args.seed + rep, inner_rng)
            for v, lam in LAMBDAS.items():
                y_mix = np.clip((1.0 - lam) * y + lam * y_teacher, 0.0, CAP_S)
                oof[v][te_w] = fit_predict(X, y_mix, w, tr_w, te_w, args.seed + rep)
            print(f"  repeat {rep + 1}/{args.repeats} fold {k + 1}/{args.folds} "
                  f"({time.time() - started:.0f} s)", flush=True)
        scores["constant"][rep] = scorer.per_recording(oof_const)
        for v in names:
            scores[v][rep] = scorer.per_recording(oof[v])
        if rep == 0:
            pooled_pred = {"constant": oof_const, **oof}
    mean_scores = {v: s.mean(0) for v, s in scores.items()}

    ref_file = REPO.parent / "experiments" / "results" / "SO-008" / "summary.json"
    parity = None
    if ref_file.exists() and (args.repeats, args.folds, args.seed) == (3, 5, 33):
        ref = json.loads(ref_file.read_text())["cv"]["hgb_eeg"]["wbmae"]
        got = float(mean_scores["base"].mean())
        parity = abs(got - ref) < 1e-6
        say(f"\nPARITY: base CV W-bMAE {got:.4f} vs SO-008 EEG-only {ref:.4f} -> "
            f"{'OK' if parity else 'MISMATCH'}")
        if not parity:
            raise SystemExit("parity with SO-008 failed: folds, seeds or data path differ")
    else:
        say("\n(parity check with SO-008 skipped: it needs the default 3 repeats x 5 folds, seed 33)")

    const_score = mean_scores["constant"]
    summary: dict = {"cv": {}, "official": {}, "parity_with_so008": parity}
    say("\nSubject-grouped CV over all recordings (W-bMAE in s; D = gain over the constant, "
        "Dbase = gain over `base`; 95% CI from a subject-level bootstrap)")
    say(f"  {'variant':13s} {'W-bMAE':>7s} {'D':>7s} {'Dbase':>7s} {'95% CI of Dbase':>17s} {'D early':>8s}")
    for v in names:
        d_const = const_score - mean_scores[v]
        d_base = mean_scores["base"] - mean_scores[v]
        b = cluster_bootstrap(d_base, subject_idx, args.boot, rng) if v != "base" else None
        row = dict(wbmae=float(mean_scores[v].mean()), d_vs_constant=float(d_const.mean()),
                   d_vs_base=float(d_base.mean()),
                   ci_vs_base=[b["ci_low"], b["ci_high"]] if b else None,
                   d_early_vs_constant=float(d_const[early].mean()),
                   d_early_vs_base=float(d_base[early].mean()))
        summary["cv"][v] = row
        ci = f"[{b['ci_low']:+6.2f},{b['ci_high']:+6.2f}]" if b else f"{'(control)':>17s}"
        say(f"  {v:13s} {row['wbmae']:7.2f} {row['d_vs_constant']:+7.2f} {row['d_vs_base']:+7.2f} "
            f"{ci:>17s} {row['d_early_vs_constant']:+8.1f}")

    say("\nMAE per true-time bin on out-of-fold windows (repeat 0); the hypothesis is about the first two")
    say(f"  {'variant':13s} {'0-40':>7s} {'40-90':>7s} {'90-300':>7s} {'300-600':>8s}")
    summary["per_bin_mae"] = {}
    for v in ["constant"] + names:
        p = pooled_pred[v]
        per_bin = [float(np.abs(p - y)[bin_idx == b].mean()) for b in range(4)]
        summary["per_bin_mae"][v] = per_bin
        say(f"  {v:13s} " + " ".join(f"{x:7.1f}" for x in per_bin[:3]) + f" {per_bin[3]:8.1f}")

    gate = summary["cv"]["teacher"]["d_vs_base"]
    summary["gate"] = dict(teacher_gain_over_base=gate, threshold=GATE_S, passed=bool(gate >= GATE_S))
    say(f"\nGATE: the teacher beats base by {gate:+.2f} s (needs >= {GATE_S:.0f} s) -> "
        f"{'passed' if gate >= GATE_S else 'FAILED: nothing to distill'}")
    say("  (the teacher sees the future and the recording ends at N2 onset, so a large teacher gain in the "
        "0-40 s bin is expected and says little; the student decides)")

    say("\nOfficial split: fitted on the 500 train recordings, scored on the 40 test recordings")
    tr_w, te_w = is_train[rec], is_test[rec]
    c_train = grid[sweep[:, is_train].mean(1).argmin()]
    off = {"base": np.zeros(len(y)), "teacher": np.zeros(len(y))}
    off["base"][te_w] = fit_predict(X, y, w, tr_w, te_w, args.seed)
    off["teacher"][te_w] = fit_predict(XT, y, w, tr_w, te_w, args.seed)
    y_teacher = teacher_oof(XT, y, w, rec, subject_idx, is_train, args.seed,
                            np.random.default_rng([args.seed, 999]))
    for v, lam in LAMBDAS.items():
        off[v] = np.zeros(len(y))
        y_mix = np.clip((1.0 - lam) * y + lam * y_teacher, 0.0, CAP_S)
        off[v][te_w] = fit_predict(X, y_mix, w, tr_w, te_w, args.seed)
    off_base = scorer.per_recording(off["base"])[is_test]
    say(f"  constant {c_train:.0f} s: {sweep[int(c_train)][is_test].mean():.2f}")
    say(f"  {'variant':13s} {'W-bMAE':>7s} {'Dbase':>7s} {'95% CI':>17s} {'bMAE':>7s} {'MAE':>7s}")
    for v in names:
        sc = scorer.per_recording(off[v])[is_test]
        b = (cluster_bootstrap(off_base - sc, subject_idx[is_test], args.boot, rng)
             if v != "base" else None)
        p_te = off[v][te_w]
        row = dict(wbmae=float(sc.mean()), d_vs_base=float((off_base - sc).mean()),
                   ci=[b["ci_low"], b["ci_high"]] if b else None,
                   bmae=binned_mae(y[te_w], p_te, EDGES), mae=float(np.abs(p_te - y[te_w]).mean()))
        summary["official"][v] = row
        ci = f"[{b['ci_low']:+6.1f},{b['ci_high']:+6.1f}]" if b else f"{'(control)':>17s}"
        say(f"  {v:13s} {row['wbmae']:7.2f} {row['d_vs_base']:+7.2f} {ci:>17s} "
            f"{row['bmae']:7.1f} {row['mae']:7.1f}")

    say("\nDecision rule (SO-011 record): the gate must pass; adopt a student only if (a) the CI of Dbase "
        "excludes 0 on the positive side, (b) MAE improves in the 0-40 and 40-90 s bins, "
        "(c) early-onset loss is not >20 s worse than base")
    base_bins = summary["per_bin_mae"]["base"]
    summary["decision"] = {}
    for v in students:
        ci = summary["cv"][v]["ci_vs_base"]
        a = ci is not None and ci[0] > 0
        bins = summary["per_bin_mae"][v]
        bb = bins[0] < base_bins[0] and bins[1] < base_bins[1]
        c = summary["cv"][v]["d_early_vs_base"] > -20.0
        ok = bool(summary["gate"]["passed"] and a and bb and c)
        summary["decision"][v] = dict(gate=summary["gate"]["passed"], a_ci_excludes_zero=bool(a),
                                      b_near_onset_bins_improve=bool(bb), c_early_onset_ok=bool(c), adopt=ok)
        say(f"  {v:13s} (a) {'yes' if a else 'no ':3s}  (b) {'yes' if bb else 'no ':3s}  "
            f"(c) {'yes' if c else 'no ':3s}  -> {'ADOPT' if ok else 'do not adopt'}")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        make_figure(args.out / "distillation.png", summary, names, students)
        say(f"figure: {args.out / 'distillation.png'}")
    except Exception as error:
        say(f"figure skipped ({error!r})")
    write_provenance(args.out, extra={"features": args.features, "seed": args.seed})
    say(f"outputs: {args.out}")


def make_figure(path, summary, names, students) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, muted, grid_c = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    blue, orange, aqua, magenta, grey = "#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", muted
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=surface)
    for ax in axes:
        ax.set_facecolor(surface)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=ink2, labelsize=9)
        ax.grid(axis="y", color=grid_c, linewidth=0.8)
        ax.set_axisbelow(True)

    ax = axes[0]
    keys = ["constant"] + names
    cols = dict(zip(keys, [grey, blue, aqua, orange, magenta]))
    for key in keys:
        vals = summary["per_bin_mae"][key]
        ax.plot(range(4), vals, color=cols[key], linewidth=2, marker="o", markersize=6,
                markeredgecolor=surface, markeredgewidth=1.2, label=key)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0-40", "40-90", "90-300", "300-600"], color=ink2, fontsize=9)
    ax.set_title("Error by true time to N2 (out-of-fold)", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("true seconds to first N2 (the first two bins carry 79% of the score)",
                  color=ink2, fontsize=9)
    ax.set_ylabel("mean absolute error, seconds", color=ink2, fontsize=9)
    ax.legend(frameon=False, labelcolor=ink2, fontsize=8.5)

    ax = axes[1]
    ys = np.arange(len(students))[::-1]
    for y_pos, v in zip(ys, students):
        cv, off = summary["cv"][v], summary["official"][v]
        ax.plot(cv["ci_vs_base"], [y_pos + 0.12] * 2, color=blue, linewidth=2.2)
        ax.scatter([cv["d_vs_base"]], [y_pos + 0.12], color=blue, s=34, zorder=3,
                   edgecolor=surface, linewidth=1.2)
        ax.plot(off["ci"], [y_pos - 0.12] * 2, color=orange, linewidth=2.2)
        ax.scatter([off["d_vs_base"]], [y_pos - 0.12], color=orange, s=34, zorder=3,
                   edgecolor=surface, linewidth=1.2)
    ax.axvline(0, color=muted, linewidth=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(students, color=ink2, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=grid_c, linewidth=0.8)
    ax.set_title("Student gain over the SO-008 model (W-bMAE seconds)", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("right of 0 = better than `base`; 95% intervals", color=ink2, fontsize=9)
    ax.scatter([], [], color=blue, s=34, label="grouped CV, 540 recordings")
    ax.scatter([], [], color=orange, s=34, label="official split, 40 test")
    ax.legend(frameon=False, labelcolor=ink2, fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=surface, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
