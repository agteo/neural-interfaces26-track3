"""SO-005: what does the sleep-onset target look like, and what do no-EEG
predictors score under the competition metric?

No EEG is loaded. Everything comes from the dataset's per-participant
``sub-*_sessions.tsv`` files (split, ``n2_onset``, QC flags). Windows are
rebuilt exactly as the task defines them: contiguous 5 s windows from the start
of a recording until its first N2 epoch; for the window ending at ``t`` the
target is ``clip(n2_onset - t, 0, 600)``.

``recording_duration`` is documented as TARGET LEAKAGE (every recording ends
300 s after N2). It is never used as a predictor here, only (through
``n2_onset``) to build evaluation targets.

Scoring uses the organizers' own ``benchmark_utils.metrics`` functions
(``binned_mae`` + ``group_scores``). For speed, sweeps use an exactly
equivalent per-window weighted form (W-bMAE of a recording is a fixed weighted
mean of its absolute errors); the script asserts both agree before reporting.

Predictors compared (all causal, none looks at EEG):
  * best global constant (fitted on train recordings);
  * "time-only": a lookup of predicted latency by elapsed time since the start
    of the stream (the window counter), fitted on train recordings;
  * ORACLE per-recording constant (diagnostic only; uses the recording's own
    targets, so it is NOT a valid model).

Usage (from 2026-competition, .venv active):
    python scripts/so005_explore_targets.py
Outputs go to ../experiments/results/SO-005/ (summary.json, constant_sweep.csv,
report.txt, explore.png).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from benchmark_utils.metrics import binned_mae, group_scores  # noqa: E402

WIN_S = 5.0
CAP_S = 600.0
EDGES = np.array([0.0, 40.0, 90.0, 300.0, 600.0])
WEIGHTS = np.array([10.0, 5.0, 3.0, 1.0])
BIN_NAMES = ["[0,40)", "[40,90)", "[90,300)", "[300,600]"]
BUCKET_S = 30.0  # elapsed-time bucket for the time-only predictor
REFERENCE = {"constant (organizers)": 60.7, "EEGNet (organizers)": 60.6,
             "EEGNet (SO-001, this machine)": 60.20}


def default_data_dir() -> Path:
    home = os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")
    return Path(home) / "neural_compet" / "Interaxon2026Muse" / "download" / "nm000287"


def load_sessions(root: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(root.glob("sub-*/sub-*_sessions.tsv")):
        frame = pd.read_csv(path, sep="\t")
        frame["subject"] = path.parent.name
        frames.append(frame)
    if not frames:
        raise SystemExit(f"No sessions.tsv files under {root}")
    sessions = pd.concat(frames, ignore_index=True)
    sessions["recording"] = sessions["subject"] + "_" + sessions["session_id"]
    return sessions


def build_windows(sessions: pd.DataFrame) -> dict[str, np.ndarray]:
    rec_ids, ends, targets = [], [], []
    for rec, onset in enumerate(sessions["n2_onset"].to_numpy(dtype=float)):
        n = int(np.floor(onset / WIN_S + 1e-9))
        if n <= 0:
            continue
        t = WIN_S * np.arange(1, n + 1)
        rec_ids.append(np.full(n, rec))
        ends.append(t)
        targets.append(np.clip(onset - t, 0.0, CAP_S))
    return dict(rec=np.concatenate(rec_ids), t=np.concatenate(ends),
                y=np.concatenate(targets))


def window_weights(rec: np.ndarray, y: np.ndarray, n_rec: int) -> np.ndarray:
    """Per-window coefficients so that W-bMAE(rec) = sum(coef * abs_err)."""
    bin_idx = np.digitize(y, EDGES[1:-1])  # [lo,hi) bins, 600 -> last bin
    key = rec * len(WEIGHTS) + bin_idx
    counts = np.bincount(key, minlength=n_rec * len(WEIGHTS)).reshape(n_rec, -1)
    nonempty_w = (counts > 0) * WEIGHTS[None, :]
    rec_w = nonempty_w.sum(axis=1)
    return WEIGHTS[bin_idx] / (counts[rec, bin_idx] * rec_w[rec])


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, 0.5 * cum[-1])])


class Scorer:
    def __init__(self, win: dict[str, np.ndarray], n_rec: int):
        self.rec, self.y, self.t = win["rec"], win["y"], win["t"]
        self.n_rec = n_rec
        self.coef = window_weights(self.rec, self.y, n_rec)

    def per_recording(self, pred: np.ndarray) -> np.ndarray:
        err = np.abs(pred - self.y)
        return np.bincount(self.rec, weights=self.coef * err, minlength=self.n_rec)

    def official(self, pred: np.ndarray, rec_mask: np.ndarray) -> float:
        """The organizers' own computation, restricted to some recordings."""
        keep = rec_mask[self.rec]
        fn = functools.partial(binned_mae, bin_edges=EDGES, bin_weights=WEIGHTS)
        return float(group_scores(fn, self.y[keep], pred[keep], self.rec[keep]).mean())


def time_only_table(scorer: Scorer, rec_mask: np.ndarray, n_buckets: int,
                    bucket_s: float = BUCKET_S) -> np.ndarray:
    bucket = ((scorer.t - WIN_S) // bucket_s).astype(int)
    keep = rec_mask[scorer.rec]
    table = np.full(n_buckets, np.nan)
    for b in range(n_buckets):
        sel = keep & (bucket == b)
        if sel.any():
            table[b] = weighted_median(scorer.y[sel], scorer.coef[sel])
    # Forward-fill buckets with no training window.
    last = np.nan
    for b in range(n_buckets):
        if np.isnan(table[b]):
            table[b] = last
        else:
            last = table[b]
    first_valid = table[~np.isnan(table)][0]
    return np.where(np.isnan(table), first_valid, table)


def describe(x: np.ndarray) -> dict[str, float]:
    q = np.percentile(x, [0, 5, 25, 50, 75, 95, 100])
    return dict(n=int(len(x)), mean=float(x.mean()), min=float(q[0]), p5=float(q[1]),
                p25=float(q[2]), median=float(q[3]), p75=float(q[4]),
                p95=float(q[5]), max=float(q[6]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--out", type=Path,
                        default=REPO.parent / "experiments" / "results" / "SO-005")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=33)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sessions = load_sessions(args.data)
    n_rec = len(sessions)
    win = build_windows(sessions)
    scorer = Scorer(win, n_rec)
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    lines: list[str] = []
    out: dict = {}

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    # ---- 1. data overview ------------------------------------------------
    say("SO-005  Muse sleep-onset targets and no-EEG baselines")
    say(f"data: {args.data}")
    say(f"recordings: {n_rec} (train {int(is_train.sum())}, test {int(is_test.sum())}); "
        f"subjects: {sessions['subject'].nunique()}")
    test_subj = set(sessions.loc[is_test, "subject"])
    train_subj = set(sessions.loc[is_train, "subject"])
    say(f"test subjects also in train: {len(test_subj & train_subj)}/{len(test_subj)}")
    per_subject = sessions.groupby("subject").size()
    say(f"recordings per subject: median {per_subject.median():.0f}, "
        f"min {per_subject.min()}, max {per_subject.max()}")
    n_windows = np.bincount(win["rec"], minlength=n_rec)
    say(f"windows: {len(win['y'])} total; per recording median {int(np.median(n_windows))}, "
        f"min {n_windows.min()}, max {n_windows.max()}")
    out["n_recordings"] = n_rec
    out["n_windows"] = int(len(win["y"]))
    out["onset_s"] = {name: describe(onset[mask]) for name, mask in
                      [("all", np.ones(n_rec, bool)), ("train", is_train), ("test", is_test)]}
    say("")
    say("N2 onset time in seconds (the stream length before the first N2 epoch):")
    for name in ("all", "train", "test"):
        d = out["onset_s"][name]
        say(f"  {name:5s} n={d['n']:3d}  min {d['min']:6.0f}  p5 {d['p5']:6.0f}  p25 {d['p25']:6.0f}  "
            f"median {d['median']:6.0f}  p75 {d['p75']:6.0f}  p95 {d['p95']:6.0f}  max {d['max']:6.0f}")
    share_capped = float((onset >= CAP_S + WIN_S).mean())
    say(f"recordings whose onset is >= {CAP_S + WIN_S:.0f} s (have capped-at-600 windows): "
        f"{100 * share_capped:.1f}%")
    out["share_recordings_with_capped_windows"] = share_capped
    for col in ("qc_50hz_peak_channels", "qc_60hz_peak_channels", "qc_large_amplitude_channels"):
        if col in sessions:
            say(f"QC {col} > 0: {100 * float((sessions[col] > 0).mean()):.1f}% of recordings")

    y = win["y"]
    bin_idx = np.digitize(y, EDGES[1:-1])
    pooled_share = np.bincount(bin_idx, minlength=4) / len(y)
    counts = np.bincount(win["rec"] * 4 + bin_idx, minlength=n_rec * 4).reshape(n_rec, 4)
    per_rec_share = (counts / np.maximum(counts.sum(1, keepdims=True), 1)).mean(0)
    eff = np.bincount(bin_idx, weights=scorer.coef, minlength=4)
    eff = eff / eff.sum()
    say("")
    say("Share of windows by true time-to-onset bin, and the share of the score each bin carries:")
    say(f"  {'bin':10s} {'pooled windows':>15s} {'mean per recording':>19s} {'weight in score':>16s}")
    for b in range(4):
        say(f"  {BIN_NAMES[b]:10s} {100 * pooled_share[b]:14.1f}% {100 * per_rec_share[b]:18.1f}% "
            f"{100 * eff[b]:15.1f}%")
    say(f"target: mean {y.mean():.0f} s, median {np.median(y):.0f} s, "
        f"windows at the 600 s cap {100 * float((y >= CAP_S).mean()):.1f}%")
    out["bins"] = dict(names=BIN_NAMES, pooled_share=pooled_share.tolist(),
                       per_recording_share=per_rec_share.tolist(),
                       score_weight_share=eff.tolist())
    out["target"] = dict(mean=float(y.mean()), median=float(np.median(y)),
                         cap_share=float((y >= CAP_S).mean()))

    # ---- 2. metric sanity: fast form == organizers' code ------------------
    for c in (0.0, 35.0, 120.0, 600.0):
        pred = np.full_like(y, c)
        fast = scorer.per_recording(pred)[is_test].mean()
        official = scorer.official(pred, is_test)
        assert np.isclose(fast, official, atol=1e-6), (c, fast, official)
    say("")
    say("check: fast W-bMAE == benchmark_utils.metrics (binned_mae/group_scores) on the test set: OK")

    # ---- 3. constant sweep -----------------------------------------------
    grid = np.arange(0.0, CAP_S + 1.0, 1.0)
    sweep = np.stack([scorer.per_recording(np.full_like(y, c)) for c in grid])  # (C, R)
    train_curve, test_curve, all_curve = (sweep[:, is_train].mean(1),
                                          sweep[:, is_test].mean(1), sweep.mean(1))
    c_train = float(grid[train_curve.argmin()])
    c_test_oracle = float(grid[test_curve.argmin()])
    say("")
    say("Best single constant prediction (W-bMAE, seconds; lower is better)")
    say(f"  fitted on train recordings: c = {c_train:.0f} s  -> train {train_curve.min():.2f}, "
        f"TEST {test_curve[int(c_train)]:.2f}")
    say(f"  best on test (oracle choice): c = {c_test_oracle:.0f} s -> test {test_curve.min():.2f}")
    say(f"  organizers' constant 35 s     -> test {test_curve[35]:.2f}  (published 60.7)")
    say(f"  c = 0 s -> test {test_curve[0]:.2f};  c = 120 s -> {test_curve[120]:.2f};  "
        f"c = 300 s -> {test_curve[300]:.2f};  c = 600 s -> {test_curve[600]:.2f}")
    say("")
    say("Same constants under the other metrics on the test windows (pooled over windows):")
    say(f"  {'constant':>10s} {'W-bMAE':>8s} {'bMAE':>8s} {'MAE':>8s}")
    keep = is_test[win["rec"]]
    for name, c in (("0 s", 0.0), (f"{c_train:.0f} s (best)", c_train), ("35 s", 35.0),
                    ("300 s", 300.0), ("600 s", 600.0), (f"{y.mean():.0f} s (mean)", float(y.mean()))):
        pred = np.full(int(keep.sum()), c)
        w = scorer.per_recording(np.full_like(y, c))[is_test].mean()
        say(f"  {name:>10s} {w:8.2f} {binned_mae(y[keep], pred, EDGES):8.2f} "
            f"{np.abs(pred - y[keep]).mean():8.2f}")
    say("  (for comparison, SO-001 EEGNet on the test set: W-bMAE 60.20, bMAE 167.93, MAE 330.39)")
    out["constant"] = dict(best_train_c=c_train, train_wbmae=float(train_curve.min()),
                           test_wbmae_at_train_c=float(test_curve[int(c_train)]),
                           best_test_c=c_test_oracle, best_test_wbmae=float(test_curve.min()),
                           test_wbmae_c35=float(test_curve[35]))
    pd.DataFrame(dict(constant_s=grid, train_wbmae=train_curve, test_wbmae=test_curve,
                      all_wbmae=all_curve)).to_csv(args.out / "constant_sweep.csv", index=False)

    # ---- 4. time-only predictor -----------------------------------------
    n_buckets = int(((scorer.t - WIN_S) // BUCKET_S).max()) + 1
    bucket = ((scorer.t - WIN_S) // BUCKET_S).astype(int)
    table = time_only_table(scorer, is_train, n_buckets)
    time_test = scorer.per_recording(table[bucket])[is_test].mean()
    time_train = scorer.per_recording(table[bucket])[is_train].mean()
    say("")
    say(f"Time-only predictor (latency looked up by elapsed time, {BUCKET_S:.0f} s buckets, "
        "fitted on train)")
    say(f"  train {time_train:.2f}   TEST {time_test:.2f}   "
        f"(best constant on test: {test_curve[int(c_train)]:.2f})")
    say("  elapsed (s)  predicted latency (s)   share of windows")
    share_t = np.bincount(bucket, minlength=n_buckets) / len(bucket)
    for b in range(0, n_buckets, max(1, n_buckets // 12)):
        say(f"  {b * BUCKET_S:9.0f}  {table[b]:21.0f}   {100 * share_t[b]:15.1f}%")

    # ---- 5. subject-grouped cross-validation (unseen-sleeper proxy) -------
    rng = np.random.default_rng(args.seed)
    subjects = np.array(sorted(sessions["subject"].unique()))
    rng.shuffle(subjects)
    fold_of_subject = {s: i % args.folds for i, s in enumerate(subjects)}
    fold = sessions["subject"].map(fold_of_subject).to_numpy()
    const_scores, time_scores, oracle_scores = [], [], []
    for k in range(args.folds):
        tr, te = fold != k, fold == k
        c_k = float(grid[sweep[:, tr].mean(1).argmin()])
        const_scores.append(float(sweep[int(c_k)][te].mean()))
        tab_k = time_only_table(scorer, tr, n_buckets)
        time_scores.append(float(scorer.per_recording(tab_k[bucket])[te].mean()))
    # ORACLE: each recording's own best constant (not a valid model).
    own_best = np.zeros(n_rec)
    for r in range(n_rec):
        sel = win["rec"] == r
        own_best[r] = scorer.per_recording(np.full_like(y, weighted_median(y[sel], scorer.coef[sel])))[r]
    say("")
    say(f"Subject-grouped {args.folds}-fold CV over all {n_rec} recordings "
        "(held-out subjects = unseen sleepers; mean +/- std over folds)")
    say(f"  best global constant : {np.mean(const_scores):6.2f} +/- {np.std(const_scores):.2f}")
    say(f"  time-only lookup     : {np.mean(time_scores):6.2f} +/- {np.std(time_scores):.2f}")
    say(f"  ORACLE per-recording constant (uses the answer; headroom diagnostic only): "
        f"{own_best.mean():6.2f}")
    out["cv"] = dict(folds=args.folds, constant=const_scores, time_only=time_scores,
                     oracle_per_recording_constant=float(own_best.mean()))
    out["time_only"] = dict(train=float(time_train), test=float(time_test),
                            bucket_s=BUCKET_S, table=table.tolist())
    spread = scorer.per_recording(np.full_like(y, c_train))[is_test]
    say("")
    say(f"Per-recording W-bMAE of the best constant on test: median {np.median(spread):.1f}, "
        f"p10 {np.percentile(spread, 10):.1f}, p90 {np.percentile(spread, 90):.1f}, "
        f"max {spread.max():.1f}")
    out["per_recording_test_spread"] = dict(
        median=float(np.median(spread)), p10=float(np.percentile(spread, 10)),
        p90=float(np.percentile(spread, 90)), max=float(spread.max()))

    (args.out / "summary.json").write_text(json.dumps(out, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- 6. figure --------------------------------------------------------
    try:
        make_figure(args.out / "explore.png", sessions, is_train, is_test, onset, grid,
                    train_curve, test_curve, c_train, table, share_t, test_curve[int(c_train)])
        say(f"figure: {args.out / 'explore.png'}")
    except Exception as error:  # plotting must never lose the numbers
        say(f"figure skipped ({error!r})")
    say(f"outputs: {args.out}")


def make_figure(path, sessions, is_train, is_test, onset, grid, train_curve, test_curve,
                c_train, table, share_t, test_at_train_c) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, muted, grid_c = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    blue, orange = "#2a78d6", "#eb6834"  # validated pair (CVD dE >= 24)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor=surface)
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
    bins = np.arange(0, np.ceil(onset.max() / 120) * 120 + 120, 120)
    ax.hist(onset[is_train], bins=bins, weights=np.full(is_train.sum(), 1 / is_train.sum()),
            color=blue, alpha=0.9, rwidth=0.82, label=f"train (n={int(is_train.sum())})")
    ax.hist(onset[is_test], bins=bins, weights=np.full(is_test.sum(), 1 / is_test.sum()),
            color=orange, alpha=0.65, rwidth=0.45, label=f"test (n={int(is_test.sum())})")
    ax.set_title("Time to first N2 (stream length)", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("n2_onset, seconds from the start of the recording", color=ink2, fontsize=9)
    ax.set_ylabel("share of recordings", color=ink2, fontsize=9)
    ax.legend(frameon=False, labelcolor=ink2, fontsize=9)

    ax = axes[1]
    ax.plot(grid, train_curve, color=blue, linewidth=2, label="train recordings")
    ax.plot(grid, test_curve, color=orange, linewidth=2, label="test recordings (40)")
    zoom = 300  # the minimum is invisible on the full 0-600 range
    ax.axhline(60.2, color=muted, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.text(zoom - 4, 60.2 + 3, "trained EEGNet (SO-001): 60.2", color=ink2, fontsize=9,
            ha="right", va="bottom")
    ax.scatter([c_train], [test_at_train_c], s=36, color=orange, zorder=3,
               edgecolor=surface, linewidth=1.5)
    ax.annotate(f"best constant = {c_train:.0f} s\nscores {test_at_train_c:.1f} on test",
                (c_train, test_at_train_c), xytext=(c_train + 45, test_at_train_c + 70),
                color=ink, fontsize=9, arrowprops=dict(arrowstyle="-", color=muted))
    ax.set_title("W-bMAE of ONE constant prediction", loc="left", color=ink, fontsize=11)
    ax.set_xlabel(f"the constant, seconds (zoomed to 0-{zoom}; it keeps rising to 600)",
                  color=ink2, fontsize=9)
    ax.set_ylabel("W-bMAE, seconds (lower is better)", color=ink2, fontsize=9)
    ax.legend(frameon=False, labelcolor=ink2, fontsize=9, loc="upper left")
    ax.set_xlim(-5, zoom)
    in_view = grid <= zoom
    lo = min(train_curve.min(), test_curve.min())
    ax.set_ylim(max(0, lo - 12), max(train_curve[in_view].max(), test_curve[in_view].max()) + 10)

    ax = axes[2]
    x = np.arange(len(table)) * BUCKET_S
    ax.plot(x, table, color=blue, linewidth=2, drawstyle="steps-post")
    ax.axhline(c_train, color=muted, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.text(x[-1], c_train + 70, f"dashed: best constant, {c_train:.0f} s", color=ink2,
            fontsize=9, ha="right", va="bottom")
    ax.set_title("Time-only predictor: latency by elapsed time", loc="left", color=ink, fontsize=11)
    ax.set_xlabel("seconds since the stream started", color=ink2, fontsize=9)
    ax.set_ylabel("predicted seconds to N2", color=ink2, fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=surface)
    plt.close(fig)


if __name__ == "__main__":
    main()
