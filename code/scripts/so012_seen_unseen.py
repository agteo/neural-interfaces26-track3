"""SO-012: what does the sealed seen/unseen macro-average look like for our model?

The sealed ranking metric is the macro-average of W-bMAE on seen sleepers (new
recordings from people present in the public training data) and unseen sleepers. SO-008 to
SO-011 used subject-grouped CV, which measures only the unseen half. This evaluates the
SO-008 models (``eeg`` = EEG only, ``eeg_time`` = EEG + time; identical features, weights,
hyperparameters and seed) under two protocols:

    U (unseen)  SO-008's own protocol: 3 repeats x 5-fold subject-grouped CV, same fold stream
    S (seen)    3 repeats x 5-fold recording-grouped CV on the sleepers with >= 2 recordings;
                a sleeper's recordings go to different folds, so every held-out recording has
                another recording of the same sleeper in training. Single-recording sleepers
                are always in training.

Macro = (U + S) / 2, for the models, the best constant and the gain over the constant. The
subject-level cluster bootstrap resamples sleepers and recomputes everything, including the
seen-minus-unseen gain gap. Parity: the U scores must equal SO-008's stored values.

Usage (after so008_extract_features.py), from 2026-competition, .venv active:
    python scripts/run.py so012 --test           # about a few minutes, tiny settings
    python scripts/run.py so012                  # ~30-40 min, CPU only (estimate)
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
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import (CAP_S, REPO, Scorer, build_windows,  # noqa: E402
                                   default_data_dir, load_sessions)
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402

PARAMS = dict(loss="absolute_error", learning_rate=0.06, max_iter=150, max_leaf_nodes=15,
              min_samples_leaf=300, l2_regularization=1.0, max_features=0.5,
              early_stopping=False)  # the SO-008 settings
SO008_KEYS = {"eeg": "hgb_eeg", "eeg_time": "hgb_eeg_time"}
SO009_OFFICIAL_EEG = 57.4037  # SO-008 offline = SO-009 replay, EEG only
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


def seen_folds(subject_idx, eligible, folds, rng):
    """Recording-level folds in which a sleeper's recordings land in different folds."""
    fold = np.full(len(subject_idx), -1, int)
    counter = 0
    for s in rng.permutation(np.unique(subject_idx[eligible])):
        recs = rng.permutation(np.flatnonzero(eligible & (subject_idx == s)))
        for j, r in enumerate(recs):
            fold[r] = (counter + j) % folds
        counter += len(recs)
    return fold


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--out", type=Path,
                        default=REPO.parent / "experiments" / "results" / "SO-012")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true",
                        help="run even if scripts differ from the committed copy (test runs only)")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 3 folds, 300 bootstrap draws, every 4th training "
                        "window, at most 30 trees; output in C:\\bch\\tests\\SO-012 (never in "
                        "experiments/results), uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.boot = 1, 3, 300
        FAST.update(step=4, iter_cap=30)
        args.out = TEST_ROOT / "SO-012"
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
    X_eeg, X_time, _ = causal_features(rec, t, z["feat"], [str(s) for s in z["names"]])
    mats = {"eeg": X_eeg, "eeg_time": np.concatenate([X_eeg, X_time], axis=1)}
    scorer = Scorer(win, n_rec)
    w = scorer.coef
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    subj_names = np.array(sorted(sessions["subject"].unique()))
    subject_idx = np.searchsorted(subj_names, sessions["subject"].to_numpy())
    n_sub = len(subj_names)
    per_subject = np.bincount(subject_idx, minlength=n_sub)
    eligible = per_subject[subject_idx] >= 2  # sleepers with at least 2 recordings
    grid = np.arange(0.0, CAP_S + 1.0)
    sweep = np.stack([scorer.per_recording(np.full_like(y, c)) for c in grid])
    rng_u = np.random.default_rng(args.seed)       # exactly SO-008's fold stream
    rng_s = np.random.default_rng([args.seed, 12])  # seen-protocol folds
    rng_b = np.random.default_rng([args.seed, 13])  # bootstrap
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    names = list(mats)
    say("SO-012  seen / unseen sleepers (SO-008 boosting models; sealed-style macro-average)")
    say(f"{n_rec} recordings / {n_sub} subjects / {len(y)} windows; {args.repeats} x {args.folds}-fold CV "
        f"per protocol; recordings of sleepers with >= 2 recordings (held out in the seen protocol): "
        f"{int(eligible.sum())} from {int((per_subject >= 2).sum())} sleepers")

    sc = {p: {v: np.zeros((args.repeats, n_rec)) for v in names + ["constant"]} for p in "US"}
    started = time.time()
    for rep in range(args.repeats):
        fold_of_subject = np.empty(n_sub, int)
        fold_of_subject[rng_u.permutation(n_sub)] = np.arange(n_sub) % args.folds
        folds = {"U": fold_of_subject[subject_idx],
                 "S": seen_folds(subject_idx, eligible, args.folds, rng_s)}
        for proto in "US":
            fold = folds[proto]
            oof = {v: np.zeros(len(y)) for v in names + ["constant"]}
            for k in range(args.folds):
                te_rec = fold == k          # held-out recordings (S: only eligible ones carry a fold)
                tr_rec = ~te_rec
                tr_w, te_w = tr_rec[rec], te_rec[rec]
                oof["constant"][te_w] = grid[sweep[:, tr_rec].mean(1).argmin()]
                for v in names:
                    oof[v][te_w] = fit_predict(mats[v], y, w, tr_w, te_w, args.seed + rep)
                print(f"  repeat {rep + 1}/{args.repeats} protocol {proto} fold {k + 1}/{args.folds} "
                      f"({time.time() - started:.0f} s)", flush=True)
            for v in names + ["constant"]:
                sc[proto][v][rep] = scorer.per_recording(oof[v])
    mean = {p: {v: s.mean(0) for v, s in d.items()} for p, d in sc.items()}

    # parity of the unseen protocol with SO-008
    ref_file = REPO.parent / "experiments" / "results" / "SO-008" / "summary.json"
    parity = {}
    if ref_file.exists() and (args.repeats, args.folds, args.seed) == (3, 5, 33):
        ref = json.loads(ref_file.read_text())["cv"]
        for v in names:
            got = float(mean["U"][v].mean())
            ok = abs(got - ref[SO008_KEYS[v]]["wbmae"]) < 1e-6
            parity[v] = ok
            say(f"PARITY (unseen protocol) {v}: {got:.4f} vs SO-008 {ref[SO008_KEYS[v]]['wbmae']:.4f} -> "
                f"{'OK' if ok else 'MISMATCH'}")
        if not all(parity.values()):
            raise SystemExit("parity with SO-008 failed: folds, seeds or data path differ")
    else:
        say("(parity check with SO-008 skipped: it needs the default 3 repeats x 5 folds, seed 33)")

    # per-subject sums for the cluster bootstrap (resample sleepers, recompute all means)
    n_all = np.bincount(subject_idx, minlength=n_sub).astype(float)
    n_seen = np.bincount(subject_idx, weights=eligible.astype(float), minlength=n_sub)
    draws = rng_b.integers(0, n_sub, (args.boot, n_sub))
    cnt = np.stack([np.bincount(row, minlength=n_sub) for row in draws]).astype(float)

    def boot(d_u, d_s):
        """Point estimates and bootstrap 95% CIs of the gains (d_* are per-recording differences)."""
        s_u = np.bincount(subject_idx, weights=d_u, minlength=n_sub)
        s_s = np.bincount(subject_idx, weights=d_s * eligible, minlength=n_sub)
        g_u = float(d_u.mean())
        g_s = float(d_s[eligible].mean())
        b_u, b_s = cnt @ s_u / (cnt @ n_all), cnt @ s_s / (cnt @ n_seen)
        out = {}
        for key, point, draw in [("unseen", g_u, b_u), ("seen", g_s, b_s),
                                 ("macro", (g_u + g_s) / 2, (b_u + b_s) / 2),
                                 ("gap_seen_minus_unseen", g_s - g_u, b_s - b_u)]:
            lo, hi = np.percentile(draw, [2.5, 97.5])
            out[key] = dict(gain=float(point), ci=[float(lo), float(hi)])
        return out

    c_u, c_s = mean["U"]["constant"], mean["S"]["constant"]
    summary: dict = {"parity_with_so008": parity, "n_seen_recordings": int(eligible.sum()),
                     "absolute": {}, "gain_over_constant": {}}
    say("\nW-bMAE in seconds (lower is better); seen = recording-grouped CV, unseen = subject-grouped CV")
    say(f"  {'model':10s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    for v in ["constant"] + names:
        u, s = float(mean["U"][v].mean()), float(mean["S"][v][eligible].mean())
        summary["absolute"][v] = dict(unseen=u, seen=s, macro=(u + s) / 2)
        say(f"  {v:10s} {u:8.2f} {s:8.2f} {(u + s) / 2:8.2f}")

    say("\nGain over the best constant (s; positive = better), 95% CI from a sleeper-level bootstrap")
    say(f"  {'model':10s} {'unseen':>22s} {'seen':>22s} {'macro':>22s} {'seen - unseen':>22s}")
    for v in names:
        res = boot(c_u - mean["U"][v], c_s - mean["S"][v])
        summary["gain_over_constant"][v] = res
        cells = [f"{res[k]['gain']:+6.2f} [{res[k]['ci'][0]:+6.2f},{res[k]['ci'][1]:+6.2f}]"
                 for k in ("unseen", "seen", "macro", "gap_seen_minus_unseen")]
        say(f"  {v:10s} " + " ".join(f"{c:>22s}" for c in cells))
    cmp = boot(mean["U"]["eeg"] - mean["U"]["eeg_time"], mean["S"]["eeg"] - mean["S"]["eeg_time"])
    summary["eeg_time_over_eeg"] = cmp
    say("\n`eeg_time` gain over `eeg` (s): " + ", ".join(
        f"{k} {cmp[k]['gain']:+.2f} [{cmp[k]['ci'][0]:+.2f},{cmp[k]['ci'][1]:+.2f}]"
        for k in ("unseen", "seen", "macro")))

    say("\nOfficial split (500 train / 40 test; every test sleeper is seen): W-bMAE on the 40 test recordings")
    tr_w, te_w = is_train[rec], is_test[rec]
    c_train = grid[sweep[:, is_train].mean(1).argmin()]
    say(f"  constant {c_train:.0f} s: {sweep[int(c_train)][is_test].mean():.2f}")
    summary["official"] = {}
    for v in names:
        p = np.zeros(len(y))
        p[te_w] = fit_predict(mats[v], y, w, tr_w, te_w, args.seed)
        score = float(scorer.per_recording(p)[is_test].mean())
        summary["official"][v] = score
        note = ""
        if v == "eeg" and not args.test:
            note = (f"  (SO-008/SO-009: {SO009_OFFICIAL_EEG}; "
                    f"{'OK' if abs(score - SO009_OFFICIAL_EEG) < 5e-4 else 'MISMATCH'})")
        say(f"  {v:10s} {score:.4f}{note}")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        make_figure(args.out / "seen_unseen.png", summary, names)
        say(f"figure: {args.out / 'seen_unseen.png'}")
    except Exception as error:
        say(f"figure skipped ({error!r})")
    write_provenance(args.out, extra={"features": args.features, "seed": args.seed})
    say(f"outputs: {args.out}")


def make_figure(path, summary, names) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, muted, grid_c = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
    blue, orange = "#2a78d6", "#eb6834"
    groups = ["unseen", "seen", "macro"]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), facecolor=surface)
    ax.set_facecolor(surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=ink2, labelsize=9)
    ax.grid(axis="y", color=grid_c, linewidth=0.8)
    ax.set_axisbelow(True)
    for j, (v, col) in enumerate(zip(names, [blue, orange])):
        res = summary["gain_over_constant"][v]
        xs = np.arange(len(groups)) + (j - 0.5) * 0.18
        gains = np.array([res[g]["gain"] for g in groups])
        lo = gains - np.array([res[g]["ci"][0] for g in groups])
        hi = np.array([res[g]["ci"][1] for g in groups]) - gains
        ax.errorbar(xs, gains, yerr=[lo, hi], fmt="o", color=col, markersize=7, capsize=4,
                    linewidth=2, markeredgecolor=surface, label=v)
    ax.axhline(0, color=muted, linewidth=1.2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, color=ink2, fontsize=10)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylabel("gain over the best constant, seconds", color=ink2, fontsize=9)
    ax.set_title("Seen / unseen sleepers (sealed ranking = macro-average)", loc="left",
                 color=ink, fontsize=11)
    ax.legend(frameon=False, labelcolor=ink2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=surface, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
