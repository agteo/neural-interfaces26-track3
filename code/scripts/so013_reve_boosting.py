"""SO-013 step 2: do frozen REVE embeddings add information to the SO-008 boosting model?

Same evaluation as SO-012 (unseen = 3 x 5-fold subject-grouped CV on SO-008's fold stream;
seen = recording-grouped CV with a sleeper's recordings in different folds; macro-average;
sleeper-level cluster bootstrap), three variants with identical boosting settings:

    eeg_time        control: the 105 SO-008 causal features + the two time features
    reve_only       the REVE columns only
    eeg_time_reve   the control's inputs + the REVE columns

REVE columns (fixed in the SO-013 record): inside every training fold, PCA to 32 components
is fitted on the training windows' 512-d embeddings only; the components of every window,
plus their causal EMAs at the SO-008 half-lives (30 s and 120 s, per recording, no future
windows), give 3 x 32 = 96 columns.

The rule is printed at the end (checks 1-4; check 5, feasibility, is measured by the
extraction script and read from ``provenance-extract.json``). Parity: the control's unseen,
seen and macro scores must equal SO-008 / SO-012.

Usage (after so008_extract_features.py and so013_extract_reve.py), from 2026-competition:
    python scripts/run.py so013 --test        # tiny settings, scratch output
    python scripts/run.py so013               # CPU only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import (CAP_S, EDGES, REPO, WIN_S, Scorer,  # noqa: E402
                                   build_windows, default_data_dir, load_sessions)
from so008_countdown_experiment import (EARLY_ONSET_S, HALF_LIVES_S, causal_features,  # noqa: E402
                                         ema_nan)
from so008_extract_features import default_feature_path  # noqa: E402
from so012_seen_unseen import PARAMS, seen_folds  # noqa: E402
from so013_extract_reve import default_reve_path  # noqa: E402

N_COMP = 32
VARIANTS = ["eeg_time", "reve_only", "eeg_time_reve"]
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"
FAST = {"step": 1, "iter_cap": None}  # `--test` shrinks the training cost only


def fit_predict(X, y, w, train, test, seed):
    params = dict(PARAMS)
    if FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], FAST["iter_cap"])
    idx = np.flatnonzero(train)[:: FAST["step"]]
    model = HistGradientBoostingRegressor(**params, random_state=seed)
    model.fit(X[idx], y[idx], sample_weight=w[idx] / w[idx].mean())
    return np.clip(model.predict(X[test]), 0.0, CAP_S)


def reve_columns(emb, rec, train_windows, seed):
    """PCA (fitted on the training windows only) + causal EMAs per recording -> (N, 96)."""
    pca = PCA(n_components=N_COMP, svd_solver="randomized", random_state=seed)
    pca.fit(emb[train_windows])
    z = pca.transform(emb).astype(np.float32)
    alphas = [1 - 0.5 ** (WIN_S / hl) for hl in HALF_LIVES_S]
    ema = [np.full_like(z, np.nan) for _ in alphas]
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(rec)) + 1, [len(rec)]])
    for s, e in zip(bounds[:-1], bounds[1:]):
        for k, a in enumerate(alphas):
            ema[k][s:e] = ema_nan(z[s:e], a)
    return np.concatenate([z] + ema, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--embeddings", type=Path, default=default_reve_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-013")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 3 folds, 300 bootstrap draws, every 4th training "
                        "window, at most 30 trees; output in C:\\bch\\tests\\SO-013, uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.boot = 1, 3, 300
        FAST.update(step=4, iter_cap=30)
        args.out = TEST_ROOT / "SO-013"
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
    e = np.load(args.embeddings, allow_pickle=False)
    assert np.array_equal(e["rec"], rec) and np.allclose(e["t"], t), \
        "embedding cache does not match the windows (rebuild with so013_extract_reve.py --force)"
    emb = e["emb"].astype(np.float32)
    assert np.isfinite(emb).all()
    X_eeg, X_time, _ = causal_features(rec, t, z["feat"], [str(s) for s in z["names"]])
    X_ctrl = np.concatenate([X_eeg, X_time], axis=1)
    scorer = Scorer(win, n_rec)
    w = scorer.coef
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    early = onset <= EARLY_ONSET_S
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    subj_names = np.array(sorted(sessions["subject"].unique()))
    subject_idx = np.searchsorted(subj_names, sessions["subject"].to_numpy())
    n_sub = len(subj_names)
    per_subject = np.bincount(subject_idx, minlength=n_sub)
    eligible = per_subject[subject_idx] >= 2
    bin_idx = np.digitize(y, EDGES[1:-1])
    grid = np.arange(0.0, CAP_S + 1.0)
    sweep = np.stack([scorer.per_recording(np.full_like(y, c)) for c in grid])
    rng_u = np.random.default_rng(args.seed)        # SO-008 / SO-012 fold stream
    rng_s = np.random.default_rng([args.seed, 12])  # SO-012 seen-protocol folds
    rng_b = np.random.default_rng([args.seed, 13])  # bootstrap
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    def inputs(variant, cols):
        return {"eeg_time": X_ctrl, "reve_only": cols,
                "eeg_time_reve": np.concatenate([X_ctrl, cols], axis=1)}[variant]

    names = VARIANTS
    say("SO-013  frozen REVE embeddings (PCA 32 + causal EMAs) added to the SO-008 EEG + time model")
    say(f"{n_rec} recordings / {n_sub} subjects / {len(y)} windows; {args.repeats} x {args.folds}-fold CV per "
        f"protocol; embeddings {emb.shape}")

    keys = names + ["constant"]
    sc = {p: {v: np.zeros((args.repeats, n_rec)) for v in keys} for p in "US"}
    bin_err = {p: {v: np.zeros(4) for v in keys} for p in "US"}  # summed over repeats
    started = time.time()
    for rep in range(args.repeats):
        fold_of_subject = np.empty(n_sub, int)
        fold_of_subject[rng_u.permutation(n_sub)] = np.arange(n_sub) % args.folds
        folds = {"U": fold_of_subject[subject_idx],
                 "S": seen_folds(subject_idx, eligible, args.folds, rng_s)}
        for proto in "US":
            fold = folds[proto]
            oof = {v: np.zeros(len(y)) for v in keys}
            for k in range(args.folds):
                te_rec = fold == k
                tr_rec = ~te_rec
                tr_w, te_w = tr_rec[rec], te_rec[rec]
                oof["constant"][te_w] = grid[sweep[:, tr_rec].mean(1).argmin()]
                cols = reve_columns(emb, rec, tr_w, args.seed + rep)
                for v in names:
                    oof[v][te_w] = fit_predict(inputs(v, cols), y, w, tr_w, te_w, args.seed + rep)
                print(f"  repeat {rep + 1}/{args.repeats} protocol {proto} fold {k + 1}/{args.folds} "
                      f"({time.time() - started:.0f} s)", flush=True)
            held = np.ones(len(y), bool) if proto == "U" else eligible[rec]
            for v in keys:
                sc[proto][v][rep] = scorer.per_recording(oof[v])
                err = np.abs(oof[v] - y)
                bin_err[proto][v] += np.array([err[held & (bin_idx == b)].mean() for b in range(4)])
    mean = {p: {v: s.mean(0) for v, s in d.items()} for p, d in sc.items()}
    bins = {p: {v: b / args.repeats for v, b in d.items()} for p, d in bin_err.items()}

    # parity of the control with SO-008 (unseen) and SO-012 (seen, macro)
    parity: dict = {}
    ref8 = REPO.parent / "experiments" / "results" / "SO-008" / "summary.json"
    ref12 = REPO.parent / "experiments" / "results" / "SO-012" / "summary.json"
    u_c, s_c = float(mean["U"]["eeg_time"].mean()), float(mean["S"]["eeg_time"][eligible].mean())
    if ref8.exists() and ref12.exists() and (args.repeats, args.folds, args.seed) == (3, 5, 33):
        r8 = json.loads(ref8.read_text())["cv"]["hgb_eeg_time"]["wbmae"]
        r12 = json.loads(ref12.read_text())["absolute"]["eeg_time"]
        for label, got, ref in [("unseen", u_c, r8), ("unseen (SO-012)", u_c, r12["unseen"]),
                                ("seen", s_c, r12["seen"]), ("macro", (u_c + s_c) / 2, r12["macro"])]:
            parity[label] = abs(got - ref) < 1e-6
            say(f"PARITY control {label}: {got:.4f} vs {ref:.4f} -> {'OK' if parity[label] else 'MISMATCH'}")
        if not all(parity.values()):
            raise SystemExit("parity of the control with SO-008 / SO-012 failed")
    else:
        say("(parity check skipped: it needs the default 3 repeats x 5 folds, seed 33)")

    n_all = per_subject.astype(float)
    n_seen = np.bincount(subject_idx, weights=eligible.astype(float), minlength=n_sub)
    draws = rng_b.integers(0, n_sub, (args.boot, n_sub))
    cnt = np.stack([np.bincount(row, minlength=n_sub) for row in draws]).astype(float)

    def boot(d_u, d_s):
        s_u = np.bincount(subject_idx, weights=d_u, minlength=n_sub)
        s_s = np.bincount(subject_idx, weights=d_s * eligible, minlength=n_sub)
        g_u, g_s = float(d_u.mean()), float(d_s[eligible].mean())
        b_u, b_s = cnt @ s_u / (cnt @ n_all), cnt @ s_s / (cnt @ n_seen)
        out = {}
        for key, point, draw in [("unseen", g_u, b_u), ("seen", g_s, b_s),
                                 ("macro", (g_u + g_s) / 2, (b_u + b_s) / 2)]:
            lo, hi = np.percentile(draw, [2.5, 97.5])
            out[key] = dict(gain=float(point), ci=[float(lo), float(hi)])
        return out

    def cells(res):
        return " ".join(f"{res[k]['gain']:+6.2f} [{res[k]['ci'][0]:+6.2f},{res[k]['ci'][1]:+6.2f}]".rjust(22)
                        for k in ("unseen", "seen", "macro"))

    summary: dict = {"parity": parity, "absolute": {}, "gain_over_constant": {},
                     "gain_over_control": {}, "bin_mae": {}, "early": {}}
    say("\nW-bMAE in seconds (lower is better)")
    say(f"  {'model':14s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    for v in ["constant"] + names:
        u, s = float(mean["U"][v].mean()), float(mean["S"][v][eligible].mean())
        summary["absolute"][v] = dict(unseen=u, seen=s, macro=(u + s) / 2)
        say(f"  {v:14s} {u:8.2f} {s:8.2f} {(u + s) / 2:8.2f}")
    c_u, c_s = mean["U"]["constant"], mean["S"]["constant"]
    say("\nGain over the best constant (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'model':14s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    for v in names:
        res = boot(c_u - mean["U"][v], c_s - mean["S"][v])
        summary["gain_over_constant"][v] = res
        say(f"  {v:14s} {cells(res)}")
    say("\nGain over the control `eeg_time` (s; positive = REVE variant better)")
    say(f"  {'model':14s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    for v in names[1:]:
        res = boot(mean["U"]["eeg_time"] - mean["U"][v], mean["S"]["eeg_time"] - mean["S"][v])
        summary["gain_over_control"][v] = res
        say(f"  {v:14s} {cells(res)}")

    say("\nMean absolute error per true-time bin (s), averaged over repeats; U = unseen, S = seen")
    say(f"  {'model':14s} {'prot':>4s} " + " ".join(f"{b:>10s}" for b in ["[0,40)", "[40,90)", "[90,300)", "[300,600]"]))
    for v in ["constant"] + names:
        summary["bin_mae"][v] = {p: [float(x) for x in bins[p][v]] for p in "US"}
        for p in "US":
            say(f"  {v:14s} {p:>4s} " + " ".join(f"{x:10.1f}" for x in bins[p][v]))

    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): W-bMAE change vs the control (s; positive = worse)")
    for v in names[1:]:
        d_u = float((mean["U"][v] - mean["U"]["eeg_time"])[early].mean())
        d_s = float((mean["S"][v] - mean["S"]["eeg_time"])[early & eligible].mean())
        summary["early"][v] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
        say(f"  {v:14s} unseen {d_u:+6.2f}  seen {d_s:+6.2f}  mean {(d_u + d_s) / 2:+6.2f}")

    say("\nOfficial split (500 train / 40 test; sanity check only)")
    tr_w, te_w = is_train[rec], is_test[rec]
    cols = reve_columns(emb, rec, tr_w, args.seed)
    summary["official"] = {}
    for v in names:
        p = np.zeros(len(y))
        p[te_w] = fit_predict(inputs(v, cols), y, w, tr_w, te_w, args.seed)
        summary["official"][v] = float(scorer.per_recording(p)[is_test].mean())
        say(f"  {v:14s} {summary['official'][v]:.4f}")

    say("\nDecision rule (SO-013 record; check 5, feasibility, comes from provenance-extract.json)")
    rule: dict = {}
    for v in ["eeg_time_reve", "reve_only"]:
        gc = summary["gain_over_control"][v]
        b = summary["bin_mae"]
        near = [np.mean([b["eeg_time"][p][i] - b[v][p][i] for p in "US"]) for i in (0, 1)]
        checks = {
            "1 macro gain over control, CI above 0": gc["macro"]["ci"][0] > 0,
            "2 neither group hurt (CI not entirely below 0)":
                gc["seen"]["ci"][1] >= 0 and gc["unseen"]["ci"][1] >= 0,
            "3 error in [0,40) and [40,90) improves": all(x > 0 for x in near),
            "4 early-onset loss not more than 20 s worse": summary["early"][v]["mean"] <= 20.0,
        }
        rule[v] = {k: bool(ok) for k, ok in checks.items()}
        say(f"  {v}: bin gains (s) [0,40) {near[0]:+.2f}, [40,90) {near[1]:+.2f}")
        for k, ok in checks.items():
            say(f"    {'PASS' if ok else 'FAIL'}  {k}")
    ro = summary["gain_over_constant"]["reve_only"]["macro"]
    say(f"  reve_only macro gain over the constant: {ro['gain']:+.2f} [{ro['ci'][0]:+.2f},{ro['ci'][1]:+.2f}]"
        f" ({'REVE columns carry signal alone' if ro['ci'][0] > 0 else 'no better than a constant: REVE uninformative here, stop'})")
    summary["rule"] = rule

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"features": args.features, "embeddings": args.embeddings,
                                      "seed": args.seed, "n_components": N_COMP})
    say(f"outputs: {args.out}")


if __name__ == "__main__":
    main()
