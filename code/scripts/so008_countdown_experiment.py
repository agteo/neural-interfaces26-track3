"""SO-008: a countdown predictor for time to the first N2 epoch.

Idea. The target counts down by 5 s per window (600 -> 0). A single-window
regressor has no reason to do that, so the reference networks collapse to a
constant. Here the model predicts the remaining time from CAUSAL features, then
the prediction is turned into an onset-time estimate tau_hat = t + prediction,
smoothed over time, and converted back (``clip(tau_hat - t, 0, 600)``), so the
output falls by 5 s per window between updates.

Models (the same gradient-boosted regressor, loss = weighted absolute error with
per-window weights that make it EXACTLY the competition's per-recording W-bMAE):
  * hgb_time      : elapsed time only (control for the machinery);
  * hgb_eeg       : EEG features only, no elapsed time;
  * hgb_eeg_time  : both.
Each also gets the countdown post-processing at three smoothing strengths.
Baselines: best constant, and the 30 s time-only table of SO-007.

EEG features (so008_extract_features.py) are per-window log band powers; this script
adds only BACKWARD-looking context: exponential moving averages (half-lives 30 s
and 120 s) and the difference to the recording's own first-minute baseline. No
feature uses a later window or the recording length.

Evaluation matches SO-007: subject-grouped K-fold over all 540 recordings
(repeated), the official 500/40 split, per-recording paired differences against
the best constant, a subject-level cluster bootstrap, and a separate look at
the recordings whose N2 comes within 3 minutes (where the time-only table failed).

Usage (after so008_extract_features.py), from 2026-competition, .venv active:
    python scripts/so008_countdown_experiment.py
Outputs: ../experiments/results/SO-008/{report.txt, summary.json, countdown.png}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingRegressor

# benchmark_utils lives at the repo root (so005_explore_targets also adds it).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_utils.metrics import binned_mae  # noqa: E402
from so007_bootstrap_time_only import cluster_bootstrap
from so005_explore_targets import (CAP_S, EDGES, REPO, WIN_S, Scorer, build_windows, default_data_dir,
                             load_sessions, time_only_table)
from so008_extract_features import default_feature_path

ALPHAS = (0.3, 0.1, 0.03)  # countdown smoothing of the onset estimate (1 = none)
HALF_LIVES_S = (30.0, 120.0)
BASELINE_WINDOWS = 12  # first minute
EARLY_ONSET_S = 180.0


# ----------------------------------------------------------------- features
def ema_nan(x: np.ndarray, a: float) -> np.ndarray:
    """Causal exponential moving average per column, skipping NaN."""
    out = np.full_like(x, np.nan)
    cur = np.full(x.shape[1], np.nan, dtype=x.dtype)
    for i in range(len(x)):
        xi = x[i]
        ok = ~np.isnan(xi)
        first = ok & np.isnan(cur)
        cur = np.where(first, xi, cur)
        cur = np.where(ok & ~first, (1 - a) * cur + a * xi, cur)
        out[i] = cur
    return out


def causal_features(rec: np.ndarray, t: np.ndarray, feat: np.ndarray, names: list[str]):
    """Backward-looking context features. Returns (eeg_matrix, time_matrix, eeg_names)."""
    agg = [i for i, n in enumerate(names) if n.startswith(("mean_", "lr_")) or n == "amp_logstd"]
    alphas = [1 - 0.5 ** (WIN_S / hl) for hl in HALF_LIVES_S]
    n = len(rec)
    ema = [np.full_like(feat, np.nan) for _ in alphas]
    rel_base = np.full((n, len(agg)), np.nan, dtype=feat.dtype)
    trend = np.full((n, len(agg)), np.nan, dtype=feat.dtype)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(rec)) + 1, [n]])
    for s, e in zip(bounds[:-1], bounds[1:]):
        x = feat[s:e]
        for k, a in enumerate(alphas):
            ema[k][s:e] = ema_nan(x, a)
        xa = x[:, agg]
        valid = ~np.isnan(xa)
        cs = np.cumsum(np.where(valid, xa, 0.0), axis=0)
        cc = np.cumsum(valid, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            run_mean = np.where(cc > 0, cs / np.maximum(cc, 1), np.nan)
        base = run_mean[np.minimum(np.arange(e - s), BASELINE_WINDOWS - 1)]
        rel_base[s:e] = ema[0][s:e][:, agg] - base
        trend[s:e] = ema[0][s:e][:, agg] - ema[1][s:e][:, agg]
    eeg = np.concatenate([feat, ema[0], ema[1], rel_base, trend], axis=1)
    eeg_names = (list(names) + [f"{nm}_ema{int(hl)}" for hl in HALF_LIVES_S for nm in names]
                 + [f"{names[i]}_minus_baseline" for i in agg]
                 + [f"{names[i]}_ema30_minus_ema120" for i in agg])
    time_mat = np.stack([t, np.log(t)], axis=1).astype(np.float32)
    return eeg.astype(np.float32), time_mat, eeg_names


def countdown(rec: np.ndarray, t: np.ndarray, p_raw: np.ndarray, alpha: float) -> np.ndarray:
    """Smooth the onset estimate tau = t + p over time (causal) and convert back."""
    if alpha >= 1.0:
        return np.clip(p_raw, 0.0, CAP_S)
    tau = t + p_raw
    out = np.empty_like(tau)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(rec)) + 1, [len(rec)]])
    for s, e in zip(bounds[:-1], bounds[1:]):
        smooth, _ = lfilter([alpha], [1.0, -(1.0 - alpha)], tau[s:e], zi=[(1 - alpha) * tau[s]])
        out[s:e] = smooth
    return np.clip(out - t, 0.0, CAP_S)


def fit_predict(X, y, w, train, test, seed):
    model = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.06, max_iter=150, max_leaf_nodes=15,
        min_samples_leaf=300, l2_regularization=1.0, max_features=0.5,
        early_stopping=False, random_state=seed)
    model.fit(X[train], y[train], sample_weight=w[train] / w[train].mean())
    return np.clip(model.predict(X[test]), 0.0, CAP_S)


# --------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--out", type=Path,
                        default=REPO.parent / "experiments" / "results" / "SO-008")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--figure-only", action="store_true",
                        help="re-render countdown.png from the saved summary.json / "
                        "oof_repeat0.npz of an earlier run (no refitting)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sessions = load_sessions(args.data)
    n_rec = len(sessions)
    win = build_windows(sessions)
    rec, t, y = win["rec"], win["t"], win["y"]
    z = np.load(args.features, allow_pickle=False)
    assert np.array_equal(z["rec"], rec) and np.allclose(z["t"], t) and np.allclose(z["y"], y), \
        "feature file does not match the current window construction"
    names = [str(s) for s in z["names"]]
    scorer = Scorer(win, n_rec)
    X_eeg, X_time, eeg_names = causal_features(rec, t, z["feat"], names)
    feature_sets = {"hgb_time": X_time[:, :1], "hgb_eeg": X_eeg,
                    "hgb_eeg_time": np.concatenate([X_eeg, X_time], axis=1)}
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    subj_names = np.array(sorted(sessions["subject"].unique()))
    subject_idx = np.searchsorted(subj_names, sessions["subject"].to_numpy())
    early = onset <= EARLY_ONSET_S
    grid = np.arange(0.0, CAP_S + 1.0)
    sweep = np.stack([scorer.per_recording(np.full_like(y, c)) for c in grid])
    n_buckets = int(((t - WIN_S) // 30.0).max()) + 1
    bucket = ((t - WIN_S) // 30.0).astype(int)
    rng = np.random.default_rng(args.seed)
    lines: list[str] = []

    if args.figure_only:
        summary = json.loads((args.out / "summary.json").read_text())
        saved = np.load(args.out / "oof_repeat0.npz")
        preds_saved = {k: saved[k] for k in saved.files}
        make_figure(args.out / "countdown.png", summary, list(summary["cv"]), summary["best_cd"],
                    preds_saved, rec, t, y, sessions, onset, is_test)
        print(f"figure: {args.out / 'countdown.png'}")
        return

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    say("SO-008  countdown predictor (weighted-L1 gradient boosting on causal EEG band-power features)")
    say(f"{n_rec} recordings / {len(subj_names)} subjects / {len(y)} windows; "
        f"{X_eeg.shape[1]} EEG features (+ elapsed time); {args.repeats} x {args.folds}-fold "
        f"subject-grouped CV; early-onset (<= {EARLY_ONSET_S:.0f} s) recordings: {int(early.sum())}")

    variants = ["constant", "time_table"]
    for m in feature_sets:
        variants += [m] + [f"{m}+cd{a:g}" for a in ALPHAS]
    scores = {v: np.zeros((args.repeats, n_rec)) for v in variants}
    preds0: dict[str, np.ndarray] = {}
    started = time.time()
    for rep in range(args.repeats):
        order = rng.permutation(len(subj_names))
        fold_of_subject = np.empty(len(subj_names), int)
        fold_of_subject[order] = np.arange(len(subj_names)) % args.folds
        fold = fold_of_subject[subject_idx]
        oof = {m: np.zeros(len(y)) for m in feature_sets}
        oof_const = np.zeros(len(y))
        oof_table = np.zeros(len(y))
        for k in range(args.folds):
            tr_rec, te_rec = fold != k, fold == k
            tr_w, te_w = tr_rec[rec], te_rec[rec]
            c_k = grid[sweep[:, tr_rec].mean(1).argmin()]
            oof_const[te_w] = c_k
            oof_table[te_w] = time_only_table(scorer, tr_rec, n_buckets)[bucket[te_w]]
            for m, X in feature_sets.items():
                oof[m][te_w] = fit_predict(X, y, scorer.coef, tr_w, te_w, args.seed + rep)
            print(f"  repeat {rep + 1}/{args.repeats} fold {k + 1}/{args.folds} "
                  f"({time.time() - started:.0f} s)", flush=True)
        scores["constant"][rep] = scorer.per_recording(oof_const)
        scores["time_table"][rep] = scorer.per_recording(oof_table)
        for m in feature_sets:
            scores[m][rep] = scorer.per_recording(oof[m])
            for a in ALPHAS:
                scores[f"{m}+cd{a:g}"][rep] = scorer.per_recording(countdown(rec, t, oof[m], a))
        if rep == 0:
            preds0 = {"constant": oof_const, "time_table": oof_table, **oof}
            for m in feature_sets:
                for a in ALPHAS:
                    preds0[f"{m}+cd{a:g}"] = countdown(rec, t, oof[m], a)

    mean_scores = {v: s.mean(0) for v, s in scores.items()}
    const_score = mean_scores["constant"]
    say("")
    say("Subject-grouped CV over all recordings (W-bMAE in s, lower is better; D = gain over the best "
        "constant, 95% CI from a subject-level bootstrap)")
    say(f"  {'variant':24s} {'W-bMAE':>7s} {'D':>7s} {'95% CI':>16s} {'P(D>0)':>7s} {'improved':>9s} "
        f"{'D early':>8s} {'D others':>9s}")
    summary: dict = {"cv": {}, "official": {}}
    for v in variants:
        d = const_score - mean_scores[v]
        b = cluster_bootstrap(d, subject_idx, args.boot, rng)
        entry = dict(wbmae=float(mean_scores[v].mean()), d=b["mean"], ci=[b["ci_low"], b["ci_high"]],
                     p_better=b["p_better"], improved=b["share_recordings_improved"],
                     d_early=float(d[early].mean()), d_others=float(d[~early].mean()))
        summary["cv"][v] = entry
        say(f"  {v:24s} {entry['wbmae']:7.2f} {entry['d']:+7.2f} "
            f"[{entry['ci'][0]:+6.2f},{entry['ci'][1]:+6.2f}] {entry['p_better']:7.3f} "
            f"{100 * entry['improved']:8.0f}% {entry['d_early']:+8.1f} {entry['d_others']:+9.1f}")

    # pooled diagnostics on repeat-0 out-of-fold predictions
    say("")
    say("Pooled diagnostics on out-of-fold windows (repeat 0): MAE per true-time bin, and correlation")
    bin_idx = np.digitize(y, EDGES[1:-1])
    best_cd = min((v for v in variants if "+cd" in v), key=lambda v: summary["cv"][v]["wbmae"])
    show = ["constant", "time_table", "hgb_eeg", "hgb_eeg_time", best_cd]
    say(f"  {'variant':24s} " + " ".join(f"{f'bin{b}':>8s}" for b in range(4)) + f" {'bMAE':>8s} {'MAE':>8s} {'corr':>7s}")
    summary["pooled"] = {}
    for v in show:
        p = preds0[v]
        per_bin = [float(np.abs(p - y)[bin_idx == b].mean()) for b in range(4)]
        corr = float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 0 else float("nan")
        row = dict(per_bin_mae=per_bin, bmae=binned_mae(y, p, EDGES),
                   mae=float(np.abs(p - y).mean()), corr=corr)
        summary["pooled"][v] = row
        say(f"  {v:24s} " + " ".join(f"{x:8.1f}" for x in per_bin)
            + f" {row['bmae']:8.1f} {row['mae']:8.1f} {corr:7.3f}")
    say("  (bins: [0,40) [40,90) [90,300) [300,600] seconds to onset)")

    # official split
    say("")
    say("Official split: fitted on the 500 train recordings, scored on the 40 test recordings")
    tr_w, te_w = is_train[rec], is_test[rec]
    c_train = grid[sweep[:, is_train].mean(1).argmin()]
    off_pred = {"constant": np.where(te_w, c_train, 0.0),
                "time_table": np.where(te_w, time_only_table(scorer, is_train, n_buckets)[bucket], 0.0)}
    for m, X in feature_sets.items():
        p = np.zeros(len(y))
        p[te_w] = fit_predict(X, y, scorer.coef, tr_w, te_w, args.seed)
        off_pred[m] = p
        for a in ALPHAS:
            off_pred[f"{m}+cd{a:g}"] = np.where(te_w, countdown(rec, t, p, a), 0.0)
    off_const = scorer.per_recording(off_pred["constant"])[is_test]
    say(f"  {'variant':24s} {'W-bMAE':>7s} {'D':>7s} {'95% CI':>16s} {'bMAE':>7s} {'MAE':>7s}")
    for v in variants:
        sc = scorer.per_recording(off_pred[v])[is_test]
        b = cluster_bootstrap(off_const - sc, subject_idx[is_test], args.boot, rng)
        p_te = off_pred[v][te_w]
        row = dict(wbmae=float(sc.mean()), d=b["mean"], ci=[b["ci_low"], b["ci_high"]],
                   bmae=binned_mae(y[te_w], p_te, EDGES), mae=float(np.abs(p_te - y[te_w]).mean()))
        summary["official"][v] = row
        say(f"  {v:24s} {row['wbmae']:7.2f} {row['d']:+7.2f} [{row['ci'][0]:+6.1f},{row['ci'][1]:+6.1f}] "
            f"{row['bmae']:7.1f} {row['mae']:7.1f}")
    say("  (reference: organizers' W-bMAE-aware CTNet / REVE experiments reported 57.2 / 55.9 on this test set)")

    summary["best_cd"] = best_cd
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Out-of-fold predictions of repeat 0 (not tracked by git): lets --figure-only re-render.
    np.savez_compressed(args.out / "oof_repeat0.npz",
                        **{k: v.astype(np.float32) for k, v in preds0.items()})
    try:
        make_figure(args.out / "countdown.png", summary, variants, best_cd, preds0, rec, t, y,
                    sessions, onset, is_test)
        say(f"figure: {args.out / 'countdown.png'}")
    except Exception as error:
        say(f"figure skipped ({error!r})")
    say(f"best countdown variant (by CV W-bMAE): {best_cd}")
    say(f"outputs: {args.out}")


def make_figure(path, summary, variants, best_cd, preds0, rec, t, y, sessions, onset, is_test):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, muted, grid_c = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), facecolor=surface,
                             gridspec_kw=dict(width_ratios=[1.25, 1, 1.15]))
    for ax in axes:
        ax.set_facecolor(surface)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(muted)
        ax.tick_params(colors=ink2, labelsize=9)
        ax.grid(axis="x", color=grid_c, linewidth=0.8)
        ax.set_axisbelow(True)

    def pretty(key: str) -> str:
        base, _, cd = key.partition("+cd")
        text = {"time_table": "time-only table", "hgb_time": "boosting: time only",
                "hgb_eeg": "boosting: EEG only", "hgb_eeg_time": "boosting: EEG + time",
                "constant": "constant 35 s"}[base]
        return f"{text} + countdown (a={cd})" if cd else text

    ax = axes[0]
    rows = ["time_table", "hgb_time", "hgb_eeg", "hgb_eeg_time", best_cd]
    labels = [pretty(r) for r in rows]
    ys = np.arange(len(rows))[::-1]
    for y_pos, key in zip(ys, rows):
        cv, off = summary["cv"][key], summary["official"][key]
        ax.plot(cv["ci"], [y_pos + 0.13] * 2, color=blue, linewidth=2.2)
        ax.scatter([cv["d"]], [y_pos + 0.13], color=blue, s=34, zorder=3, edgecolor=surface, linewidth=1.2)
        ax.plot(off["ci"], [y_pos - 0.13] * 2, color=orange, linewidth=2.2)
        ax.scatter([off["d"]], [y_pos - 0.13], color=orange, s=34, zorder=3, edgecolor=surface, linewidth=1.2)
    ax.axvline(0, color=muted, linewidth=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, color=ink2, fontsize=9)
    ax.set_title("Gain over the best constant (seconds of W-bMAE)", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("right of 0 = better than a constant 35 s; 95% intervals", color=ink2, fontsize=9)
    ax.scatter([], [], color=blue, s=34, label="grouped CV, 540 recordings")
    ax.scatter([], [], color=orange, s=34, label="official split, 40 test")
    ax.legend(frameon=False, labelcolor=ink2, fontsize=8.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=2)

    ax = axes[1]
    show = ["constant", "time_table", "hgb_eeg", best_cd]
    cols = [muted, aqua, blue, orange]
    ends = []
    for key, col in zip(show, cols):
        vals = summary["pooled"][key]["per_bin_mae"]
        ax.plot(range(4), vals, color=col, linewidth=2, marker="o", markersize=6,
                markeredgecolor=surface, markeredgewidth=1.2)
        ends.append([vals[-1], vals[-1], pretty(key)])  # [label y, true y, text]
    # Direct labels at the right end, nudged apart so close lines do not collide,
    # each joined to its line end by a thin leader.
    ends.sort(key=lambda e: e[1])
    gap = 34.0
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y_label, y_true, label in ends:
        ax.plot([3.0, 3.12], [y_true, y_label], color=muted, linewidth=0.8)
        ax.text(3.15, y_label, label, color=ink2, fontsize=8.5, va="center")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0-40", "40-90", "90-300", "300-600"], color=ink2, fontsize=9)
    ax.set_xlim(-0.2, 4.6)
    ax.set_title("Error by true time to N2 (out-of-fold)", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("true seconds to first N2   (the first bin carries 53% of the score)", color=ink2, fontsize=9)
    ax.set_ylabel("mean absolute error, seconds", color=ink2, fontsize=9)
    ax.grid(axis="y", color=grid_c, linewidth=0.8)
    ax.grid(axis="x", visible=False)

    ax = axes[2]
    cand = np.flatnonzero(is_test & (onset >= 540) & (onset <= 900))
    r = int(cand[len(cand) // 2]) if len(cand) else int(np.flatnonzero(is_test)[0])
    sel = rec == r
    ax.plot(t[sel], y[sel], color=ink, linewidth=2.2, label="truth")
    ax.plot(t[sel], preds0[best_cd.split("+")[0]][sel], color=blue, linewidth=1.0, alpha=0.9,
            label="raw model output")
    ax.plot(t[sel], preds0[best_cd][sel], color=orange, linewidth=2.2, label="after countdown smoothing")
    ax.plot(t[sel], preds0["constant"][sel], color=muted, linewidth=1.2, linestyle=(0, (4, 3)),
            label="constant 35 s")
    ax.set_title(f"One recording (onset {onset[r]:.0f} s): truth vs predictions", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("seconds since the stream started", color=ink2, fontsize=9)
    ax.set_ylabel("seconds to first N2", color=ink2, fontsize=9)
    ax.grid(axis="y", color=grid_c, linewidth=0.8)
    ax.legend(frameon=False, labelcolor=ink2, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=surface, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
