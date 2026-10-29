"""SO-010: is the weak last-90-seconds precision a capacity / regularisation problem?

The SO-008 EEG model is worse than a constant in the last 90 s before N2 (the part
of the score that matters most). Its boosting settings were never tuned, so this
varies only the capacity/regularisation, with everything else identical to SO-008
(features, per-window weights that make the loss exactly the metric, folds, seeds):

    base        SO-008: 150 trees, 15 leaves, lr 0.06, min 300 samples per leaf
    small_leaf  min 60 samples per leaf
    deeper      31 leaves, min 100 samples per leaf
    longer      400 trees at lr 0.03

Protocol: the same as SO-008 (3 repeats x 5-fold subject-grouped CV over all 540
recordings with the same fold assignment, the official 500/40 split, per-recording
paired differences, subject-level cluster bootstrap, early-onset recordings reported
separately). The ``base`` CV score must reproduce SO-008's EEG-only number exactly:
that is the parity check that the folds, seeds and data path are unchanged.

Usage (after so008_extract_features.py), from 2026-competition, .venv active:
    python scripts/run.py so010                  # ~25-40 min, CPU only
    python scripts/run.py so010 --repeats 1 --folds 3 --boot 300 --out <scratch>   # quick check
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
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402

COMMON = dict(loss="absolute_error", l2_regularization=1.0, max_features=0.5,
              early_stopping=False)
VARIANTS = {
    "base": dict(learning_rate=0.06, max_iter=150, max_leaf_nodes=15, min_samples_leaf=300),
    "small_leaf": dict(learning_rate=0.06, max_iter=150, max_leaf_nodes=15, min_samples_leaf=60),
    "deeper": dict(learning_rate=0.06, max_iter=150, max_leaf_nodes=31, min_samples_leaf=100),
    "longer": dict(learning_rate=0.03, max_iter=400, max_leaf_nodes=15, min_samples_leaf=300),
}
EARLY_ONSET_S = 180.0
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"


# Quick `--test` mode shrinks the training cost only (every `step`-th training window,
# at most `iter_cap` trees); the real run uses the full settings.
FAST = {"step": 1, "iter_cap": None}


def fit_predict(params, X, y, w, train, test, seed):
    params = dict(params)
    if FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], FAST["iter_cap"])
    idx = np.flatnonzero(train)[:: FAST["step"]]
    model = HistGradientBoostingRegressor(**COMMON, **params, random_state=seed)
    model.fit(X[idx], y[idx], sample_weight=w[idx] / w[idx].mean())
    return np.clip(model.predict(X[test]), 0.0, CAP_S)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--out", type=Path,
                        default=REPO.parent / "experiments" / "results" / "SO-010")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true",
                        help="run even if scripts differ from the committed copy (test runs only)")
    parser.add_argument("--test", action="store_true",
                        help="quick check (about a minute): 1 repeat x 3 folds, 300 bootstrap draws, "
                        "every 4th training window, at most 30 trees; output in C:\\bch\\tests\\SO-010 "
                        "(never in experiments/results), uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.boot = 1, 3, 300
        FAST.update(step=4, iter_cap=30)  # every 4th training window, at most 30 trees
        args.out = TEST_ROOT / "SO-010"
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
    scorer = Scorer(win, n_rec)
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    early = onset <= EARLY_ONSET_S
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    subj_names = np.array(sorted(sessions["subject"].unique()))
    subject_idx = np.searchsorted(subj_names, sessions["subject"].to_numpy())
    grid = np.arange(0.0, CAP_S + 1.0)
    sweep = np.stack([scorer.per_recording(np.full_like(y, c)) for c in grid])
    bin_idx = np.digitize(y, EDGES[1:-1])
    rng = np.random.default_rng(args.seed)  # first use: fold assignment, as in SO-008
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    say("SO-010  capacity / regularisation check (EEG-only boosting, SO-008 features and folds)")
    say(f"{n_rec} recordings / {len(subj_names)} subjects / {len(y)} windows / {X.shape[1]} features; "
        f"{args.repeats} x {args.folds}-fold subject-grouped CV; {len(VARIANTS)} variants; "
        f"early-onset recordings: {int(early.sum())}")

    names = list(VARIANTS)
    scores = {v: np.zeros((args.repeats, n_rec)) for v in names + ["constant"]}
    fit_seconds = {v: [] for v in names}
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
            for v in names:
                t0 = time.perf_counter()
                oof[v][te_w] = fit_predict(VARIANTS[v], X, y, scorer.coef, tr_w, te_w,
                                           args.seed + rep)
                fit_seconds[v].append(time.perf_counter() - t0)
            print(f"  repeat {rep + 1}/{args.repeats} fold {k + 1}/{args.folds} "
                  f"({time.time() - started:.0f} s)", flush=True)
        scores["constant"][rep] = scorer.per_recording(oof_const)
        for v in names:
            scores[v][rep] = scorer.per_recording(oof[v])
        if rep == 0:
            pooled_pred = {"constant": oof_const, **oof}
    mean_scores = {v: s.mean(0) for v, s in scores.items()}

    # parity with SO-008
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
    say(f"  {'variant':11s} {'W-bMAE':>7s} {'D':>7s} {'Dbase':>7s} {'95% CI of Dbase':>17s} "
        f"{'D early':>8s} {'fit s':>6s}")
    for v in names:
        d_const = const_score - mean_scores[v]
        d_base = mean_scores["base"] - mean_scores[v]
        b = cluster_bootstrap(d_base, subject_idx, args.boot, rng) if v != "base" else None
        row = dict(wbmae=float(mean_scores[v].mean()), d_vs_constant=float(d_const.mean()),
                   d_vs_base=float(d_base.mean()),
                   ci_vs_base=[b["ci_low"], b["ci_high"]] if b else None,
                   d_early_vs_constant=float(d_const[early].mean()),
                   d_early_vs_base=float(d_base[early].mean()),
                   fit_seconds_mean=float(np.mean(fit_seconds[v])))
        summary["cv"][v] = row
        ci = f"[{b['ci_low']:+6.2f},{b['ci_high']:+6.2f}]" if b else f"{'(control)':>17s}"
        say(f"  {v:11s} {row['wbmae']:7.2f} {row['d_vs_constant']:+7.2f} {row['d_vs_base']:+7.2f} "
            f"{ci:>17s} {row['d_early_vs_constant']:+8.1f} {row['fit_seconds_mean']:6.0f}")

    say("\nMAE per true-time bin on out-of-fold windows (repeat 0); the hypothesis is about the first two")
    say(f"  {'variant':11s} {'0-40':>7s} {'40-90':>7s} {'90-300':>7s} {'300-600':>8s}")
    summary["per_bin_mae"] = {}
    for v in ["constant"] + names:
        p = pooled_pred[v]
        per_bin = [float(np.abs(p - y)[bin_idx == b].mean()) for b in range(4)]
        summary["per_bin_mae"][v] = per_bin
        say(f"  {v:11s} " + " ".join(f"{x:7.1f}" for x in per_bin[:3]) + f" {per_bin[3]:8.1f}")

    say("\nOfficial split: fitted on the 500 train recordings, scored on the 40 test recordings")
    tr_w, te_w = is_train[rec], is_test[rec]
    c_train = grid[sweep[:, is_train].mean(1).argmin()]
    off = {}
    for v in names:
        p = np.zeros(len(y))
        p[te_w] = fit_predict(VARIANTS[v], X, y, scorer.coef, tr_w, te_w, args.seed)
        off[v] = p
    off_base = scorer.per_recording(off["base"])[is_test]
    say(f"  constant {c_train:.0f} s: {sweep[int(c_train)][is_test].mean():.2f}")
    say(f"  {'variant':11s} {'W-bMAE':>7s} {'Dbase':>7s} {'95% CI':>17s} {'bMAE':>7s} {'MAE':>7s}")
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
        say(f"  {v:11s} {row['wbmae']:7.2f} {row['d_vs_base']:+7.2f} {ci:>17s} "
            f"{row['bmae']:7.1f} {row['mae']:7.1f}")

    # decision rule from the record
    say("\nDecision rule (SO-010 record): adopt a variant only if (a) the CI of Dbase excludes 0, "
        "(b) MAE improves in the 0-40 and 40-90 s bins, (c) early-onset loss is not >20 s worse than base")
    base_bins = summary["per_bin_mae"]["base"]
    summary["decision"] = {}
    for v in names[1:]:
        ci = summary["cv"][v]["ci_vs_base"]
        a = ci is not None and (ci[0] > 0)
        bins = summary["per_bin_mae"][v]
        bb = bins[0] < base_bins[0] and bins[1] < base_bins[1]
        c = summary["cv"][v]["d_early_vs_base"] > -20.0
        summary["decision"][v] = dict(a_ci_excludes_zero=bool(a), b_near_onset_bins_improve=bool(bb),
                                      c_early_onset_ok=bool(c), adopt=bool(a and bb and c))
        say(f"  {v:11s} (a) {'yes' if a else 'no ':3s}  (b) {'yes' if bb else 'no ':3s}  "
            f"(c) {'yes' if c else 'no ':3s}  -> {'ADOPT' if a and bb and c else 'do not adopt'}")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        make_figure(args.out / "capacity.png", summary, names)
        say(f"figure: {args.out / 'capacity.png'}")
    except Exception as error:
        say(f"figure skipped ({error!r})")
    write_provenance(args.out, extra={"features": args.features, "seed": args.seed})
    say(f"outputs: {args.out}")


def make_figure(path, summary, names) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, muted, grid_c = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    blue, orange, aqua, magenta = "#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"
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
    labels = ["constant 35 s"] + names
    cols = [muted, blue, orange, aqua, magenta]
    ends = []
    for key, col in zip(["constant"] + names, cols):
        vals = summary["per_bin_mae"][key]
        ax.plot(range(4), vals, color=col, linewidth=2, marker="o", markersize=6,
                markeredgecolor=surface, markeredgewidth=1.2)
        ends.append([vals[-1], vals[-1], labels[(["constant"] + names).index(key)]])
    ends.sort(key=lambda e: e[1])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 30.0)
    for y_label, y_true, label in ends:
        ax.plot([3.0, 3.12], [y_true, y_label], color=muted, linewidth=0.8)
        ax.text(3.15, y_label, label, color=ink2, fontsize=8.5, va="center")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0-40", "40-90", "90-300", "300-600"], color=ink2, fontsize=9)
    ax.set_xlim(-0.2, 4.4)
    ax.set_title("Error by true time to N2 (out-of-fold)", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("true seconds to first N2 (the first two bins carry 79% of the score)",
                  color=ink2, fontsize=9)
    ax.set_ylabel("mean absolute error, seconds", color=ink2, fontsize=9)

    ax = axes[1]
    rows = names[1:]
    ys = np.arange(len(rows))[::-1]
    for y_pos, v in zip(ys, rows):
        cv, off = summary["cv"][v], summary["official"][v]
        ax.plot(cv["ci_vs_base"], [y_pos + 0.12] * 2, color=blue, linewidth=2.2)
        ax.scatter([cv["d_vs_base"]], [y_pos + 0.12], color=blue, s=34, zorder=3,
                   edgecolor=surface, linewidth=1.2)
        ax.plot(off["ci"], [y_pos - 0.12] * 2, color=orange, linewidth=2.2)
        ax.scatter([off["d_vs_base"]], [y_pos - 0.12], color=orange, s=34, zorder=3,
                   edgecolor=surface, linewidth=1.2)
    ax.axvline(0, color=muted, linewidth=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(rows, color=ink2, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=grid_c, linewidth=0.8)
    ax.set_title("Gain over the SO-008 settings (W-bMAE seconds)", loc="left", color=ink, fontsize=11)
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
