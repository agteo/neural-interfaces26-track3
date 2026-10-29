"""SO-007: is the time-only predictor really better than the best constant?

SO-005 found a disagreement: a lookup of predicted latency by elapsed time
(no EEG) beat the best constant by about 4 s in subject-grouped CV, but not on
the 40 official test recordings. This script decides how much to believe each.

Method (paired, so shared difficulty cancels):
  * per-recording W-bMAE of both predictors on the SAME recordings; the
    difference D = constant - time_only (positive = time-only is better);
  * out-of-fold predictions: each recording is scored by a predictor fitted
    without any recording of its subject (repeated subject-grouped K-fold, new
    fold assignment each repeat; per-recording D is averaged over repeats);
  * a CLUSTER bootstrap over subjects (recordings of one person are
    correlated): resample subjects with replacement, average D, 95% interval
    and the share of resamples with D > 0;
  * the same on the official split: fit on the 500 train recordings, score the
    40 test recordings;
  * robustness to the one free choice, the elapsed-time bucket width.

No EEG is loaded. Same windows, targets and metric as so005_explore_targets.py (which
reproduces the published constant score of 60.7).

Usage (from 2026-competition, .venv active):
    python scripts/so007_bootstrap_time_only.py
Outputs: ../experiments/results/SO-007/{report.txt, bootstrap.json, bootstrap.png}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from so005_explore_targets import (CAP_S, REPO, WIN_S, Scorer, build_windows, default_data_dir,
                             load_sessions, time_only_table)

BUCKETS_S = (15.0, 30.0, 60.0, 120.0)
MAIN_BUCKET_S = 30.0


def cluster_bootstrap(diff: np.ndarray, subject_idx: np.ndarray, n_boot: int,
                      rng: np.random.Generator) -> dict:
    """Mean of ``diff`` with a subject-level (cluster) bootstrap interval."""
    n_subj = int(subject_idx.max()) + 1
    sums = np.bincount(subject_idx, weights=diff, minlength=n_subj)
    counts = np.bincount(subject_idx, minlength=n_subj).astype(float)
    keep = counts > 0
    sums, counts = sums[keep], counts[keep]
    draws = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(mean=float(diff.mean()), ci_low=float(lo), ci_high=float(hi),
                p_better=float((boot > 0).mean()), n_recordings=int(len(diff)),
                n_subjects=int(len(sums)),
                share_recordings_improved=float((diff > 0).mean()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--out", type=Path,
                        default=REPO.parent / "experiments" / "results" / "SO-007")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sessions = load_sessions(args.data)
    n_rec = len(sessions)
    win = build_windows(sessions)
    scorer = Scorer(win, n_rec)
    y = win["y"]
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    subj_names = np.array(sorted(sessions["subject"].unique()))
    subject_idx = np.searchsorted(subj_names, sessions["subject"].to_numpy())
    grid = np.arange(0.0, CAP_S + 1.0)
    sweep = np.stack([scorer.per_recording(np.full_like(y, c)) for c in grid])  # (C, R)
    rng = np.random.default_rng(args.seed)

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    say("SO-007  paired bootstrap: time-only predictor vs best constant (W-bMAE, s; D>0 = time-only better)")
    say(f"{n_rec} recordings, {len(subj_names)} subjects; {args.repeats} x {args.folds}-fold "
        f"subject-grouped CV; {args.boot} cluster-bootstrap resamples over subjects")
    result: dict = {"cv": {}, "official": {}}

    per_rec_main = None
    for bucket_s in BUCKETS_S:
        n_buckets = int(((scorer.t - WIN_S) // bucket_s).max()) + 1
        bucket = ((scorer.t - WIN_S) // bucket_s).astype(int)
        d_sum = np.zeros(n_rec)
        const_sum = np.zeros(n_rec)
        time_sum = np.zeros(n_rec)
        for rep in range(args.repeats):
            order = rng.permutation(len(subj_names))
            fold_of_subject = np.empty(len(subj_names), int)
            fold_of_subject[order] = np.arange(len(subj_names)) % args.folds
            fold = fold_of_subject[subject_idx]
            for k in range(args.folds):
                tr, te = fold != k, fold == k
                c_k = int(grid[sweep[:, tr].mean(1).argmin()])
                table = time_only_table(scorer, tr, n_buckets, bucket_s)
                time_scores = scorer.per_recording(table[bucket])
                const_sum[te] += sweep[c_k][te]
                time_sum[te] += time_scores[te]
        const_oof, time_oof = const_sum / args.repeats, time_sum / args.repeats
        d = const_oof - time_oof
        stats = cluster_bootstrap(d, subject_idx, args.boot, rng)
        stats.update(const_oof_mean=float(const_oof.mean()), time_oof_mean=float(time_oof.mean()),
                     on_official_test_recordings=float(d[is_test].mean()))
        result["cv"][f"{bucket_s:.0f}s"] = stats
        if bucket_s == MAIN_BUCKET_S:
            per_rec_main = d
        say(f"  CV, {bucket_s:5.0f} s buckets: constant {stats['const_oof_mean']:.2f}  "
            f"time-only {stats['time_oof_mean']:.2f}  D = {stats['mean']:+.2f} "
            f"[95% CI {stats['ci_low']:+.2f}, {stats['ci_high']:+.2f}]  "
            f"P(D>0) = {stats['p_better']:.3f}  improved {100 * stats['share_recordings_improved']:.0f}% of recordings")
        say(f"      (same out-of-fold D restricted to the 40 official test recordings: "
            f"{stats['on_official_test_recordings']:+.2f})")

    say("")
    say("Official split: fitted on the 500 train recordings, scored on the 40 test recordings")
    c_train = int(grid[sweep[:, is_train].mean(1).argmin()])
    for bucket_s in BUCKETS_S:
        n_buckets = int(((scorer.t - WIN_S) // bucket_s).max()) + 1
        bucket = ((scorer.t - WIN_S) // bucket_s).astype(int)
        table = time_only_table(scorer, is_train, n_buckets, bucket_s)
        d = (sweep[c_train] - scorer.per_recording(table[bucket]))[is_test]
        stats = cluster_bootstrap(d, subject_idx[is_test], args.boot, rng)
        stats.update(constant=float(sweep[c_train][is_test].mean()),
                     time_only=float(scorer.per_recording(table[bucket])[is_test].mean()))
        result["official"][f"{bucket_s:.0f}s"] = stats
        say(f"  {bucket_s:5.0f} s buckets: constant({c_train} s) {stats['constant']:.2f}  "
            f"time-only {stats['time_only']:.2f}  D = {stats['mean']:+.2f} "
            f"[95% CI {stats['ci_low']:+.2f}, {stats['ci_high']:+.2f}]  P(D>0) = {stats['p_better']:.3f}")

    # Are the 40 test recordings simply different? Compare the CV D on test vs the rest.
    d_test, d_rest = per_rec_main[is_test], per_rec_main[~is_test]
    say("")
    se_test = d_test.std(ddof=1) / np.sqrt(len(d_test))
    say(f"Out-of-fold D (30 s buckets): test recordings {d_test.mean():+.2f} "
        f"(sd {d_test.std(ddof=1):.1f}, n={len(d_test)}, standard error {se_test:.1f}) vs the "
        f"other 500 {d_rest.mean():+.2f} (sd {d_rest.std(ddof=1):.1f}, "
        f"standard error {d_rest.std(ddof=1) / np.sqrt(len(d_rest)):.1f}).")
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    order = np.argsort(per_rec_main)
    say("")
    say("Recordings where time-only does worst / best vs the constant (out-of-fold D, 30 s buckets):")
    say("  worst: " + "; ".join(
        f"onset {onset[i]:.0f} s -> D {per_rec_main[i]:+.0f} ({sessions['split'].iloc[i]})"
        for i in order[:6]))
    say("  best:  " + "; ".join(
        f"onset {onset[i]:.0f} s -> D {per_rec_main[i]:+.0f} ({sessions['split'].iloc[i]})"
        for i in order[::-1][:6]))
    short = onset <= 180
    say(f"  recordings with onset <= 180 s: {int(short.sum())} ({int((short & is_test).sum())} in test); "
        f"mean D {per_rec_main[short].mean():+.1f} there vs {per_rec_main[~short].mean():+.1f} elsewhere")
    result["test_vs_rest"] = dict(test_mean=float(d_test.mean()), rest_mean=float(d_rest.mean()),
                                  test_sd=float(d_test.std(ddof=1)),
                                  rest_sd=float(d_rest.std(ddof=1)),
                                  test_se=float(se_test),
                                  short_onset_n=int(short.sum()),
                                  short_onset_mean_d=float(per_rec_main[short].mean()),
                                  other_mean_d=float(per_rec_main[~short].mean()))

    (args.out / "bootstrap.json").write_text(json.dumps(result, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        make_figure(args.out / "bootstrap.png", per_rec_main, is_test, result)
        say(f"figure: {args.out / 'bootstrap.png'}")
    except Exception as error:
        say(f"figure skipped ({error!r})")
    say(f"outputs: {args.out}")


def make_figure(path, d, is_test, result) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, muted, grid_c = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    blue, orange = "#2a78d6", "#eb6834"
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=surface,
                             gridspec_kw=dict(width_ratios=[1.15, 1]))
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
    lim = float(np.percentile(np.abs(d), 99))
    bins = np.linspace(-lim, lim, 41)
    ax.hist(np.clip(d[~is_test], -lim, lim), bins=bins, color=blue, rwidth=0.85,
            weights=np.full((~is_test).sum(), 1 / (~is_test).sum()), label="500 train recordings")
    ax.hist(np.clip(d[is_test], -lim, lim), bins=bins, color=orange, alpha=0.7, rwidth=0.5,
            weights=np.full(is_test.sum(), 1 / is_test.sum()), label="40 test recordings")
    ax.axvline(0, color=muted, linewidth=1.2)
    ax.set_title("Per-recording gain of time-only over best constant\n(out-of-fold, 30 s buckets)",
                 loc="left", color=ink, fontsize=11)
    ax.set_xlabel(f"W-bMAE improvement, seconds (right of 0 = time-only better; values "
                  f"beyond +/-{lim:.0f} s are pooled in the end bins)", color=ink2, fontsize=9)
    ax.set_ylabel("share of recordings", color=ink2, fontsize=9)
    ax.legend(frameon=False, labelcolor=ink2, fontsize=9, loc="upper left")

    ax = axes[1]
    labels = list(result["cv"].keys())
    ys = np.arange(len(labels))[::-1]
    for y_pos, key in zip(ys, labels):
        s = result["cv"][key]
        ax.plot([s["ci_low"], s["ci_high"]], [y_pos + 0.12] * 2, color=blue, linewidth=2.2)
        ax.scatter([s["mean"]], [y_pos + 0.12], color=blue, s=34, zorder=3,
                   edgecolor=surface, linewidth=1.2)
        o = result["official"][key]
        ax.plot([o["ci_low"], o["ci_high"]], [y_pos - 0.12] * 2, color=orange, linewidth=2.2)
        ax.scatter([o["mean"]], [y_pos - 0.12], color=orange, s=34, zorder=3,
                   edgecolor=surface, linewidth=1.2)
    ax.axvline(0, color=muted, linewidth=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{k} buckets" for k in labels], color=ink2)
    ax.set_title("Mean gain with 95% interval (subject-level bootstrap)", loc="left",
                 color=ink, fontsize=11)
    ax.set_xlabel("W-bMAE improvement, seconds", color=ink2, fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=grid_c, linewidth=0.8)
    ax.scatter([], [], color=blue, s=34, label="CV over all 540 recordings")
    ax.scatter([], [], color=orange, s=34, label="official split (40 test)")
    ax.legend(frameon=False, labelcolor=ink2, fontsize=9, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=2)

    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=surface, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
