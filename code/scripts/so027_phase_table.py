"""SO-027: the 30 s epoch phase as a cross-fitted recalibration table on saved out-of-fold predictions.

No model is trained. The script reads SO-026's repeat-1 out-of-fold predictions
(``experiments/results/SO-026/oof_predictions-screen.npz``) and replaces each window's prediction by the
coef-weighted median of the true target in its cell, where a cell is (prediction bin, phase), and the table is fit
on other sleepers (5 sleeper folds; the unseen and seen protocols' predictions pooled when fitting). The design is
fixed in experiments/configs/SO-027.md before the run:

- prediction bins: edges 5, 10, ..., 85 (5 s), 90, 105, ..., 165 (15 s), 180, 210, 240, 270 (30 s), 300, 400;
- phase = (-t) mod 30 in six 5 s steps;
- a cell with fewer than 40 fitting windows keeps the model's prediction;
- 5 cross-fit seeds; each recording's W-bMAE is averaged over the seeds before the bootstrap.

    python scripts/run.py so027            # the result (a few minutes)
    python scripts/run.py so027 --test     # 100 bootstrap draws, 2 cross-fit seeds, scratch output

It also writes the package table (``table.json``): the same design fit once on all of the control's out-of-fold
predictions, for SO-028 / packaging.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so015_feature_ablation as ab  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, REPO, default_data_dir  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so021_post_onset import BIN_LABELS  # noqa: E402

CONTROL, PHASE, NEARFAR = "post_n2score", "n2_phase", "n2_phase_nearfar"
EPOCH_S = 30.0
PRED_EDGES = np.r_[np.arange(5, 90, 5), np.arange(90, 180, 15), np.arange(180, 300, 30), 300, 400].astype(float)
PHASE_STEP = 5.0
N_PHASE = int(EPOCH_S / PHASE_STEP)
MIN_CELL = 40
N_CROSS = 5
SO026_CONTROL_MACRO = 44.5288   # SO-021 screen / SO-023 repeat 1 / SO-026 screen
REPRO_TOL = 1e-3                # the saved predictions are float32
MIN_GAIN, MIN_LOW = 1.0, 0.5


def phase_of(t: np.ndarray, shift: np.ndarray | float = 0.0) -> np.ndarray:
    return np.mod(-t + shift, EPOCH_S)


def cells(pred: np.ndarray, phase: np.ndarray | None) -> np.ndarray:
    """Cell id: prediction bin x phase step (phase None = prediction bin only)."""
    b = np.digitize(pred, PRED_EDGES) * N_PHASE
    if phase is None:
        return b
    return b + np.minimum(np.floor(phase / PHASE_STEP + 1e-9).astype(int), N_PHASE - 1)


def wmedian(v: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def fit_table(cell: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict[int, tuple[float, int]]:
    tab = {}
    for c in np.unique(cell):
        m = cell == c
        if m.sum() >= MIN_CELL:
            tab[int(c)] = (wmedian(y[m], w[m]), int(m.sum()))
    return tab


def apply_table(tab: dict, pred: np.ndarray, cell: np.ndarray) -> np.ndarray:
    out = pred.copy()
    for c, (v, _) in tab.items():
        out[cell == c] = v
    return out


def snap(pred: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Parameter-free: the nearest value with the right phase (the on-grid lattice)."""
    return np.clip(phase + EPOCH_S * np.round((pred - phase) / EPOCH_S), 0.0, CAP_S)


def recalibrate(S, base: dict, use_phase: bool, fold_w: np.ndarray, ph_fit: np.ndarray, ph_app: np.ndarray) -> dict:
    """Cross-fitted table: fit on the other sleeper folds (U and eligible-S predictions pooled), apply to fold j."""
    elig_w = S.eligible[S.rec]
    pf = lambda p, ph: cells(p, ph if use_phase else None)  # noqa: E731
    fit_cell = np.r_[pf(base["U"], ph_fit), pf(base["S"], ph_fit)[elig_w]]
    fit_y = np.r_[S.y, S.y[elig_w]]
    fit_w = np.r_[S.scorer.coef, S.scorer.coef[elig_w]]
    fit_fold = np.r_[fold_w, fold_w[elig_w]]
    out = {p: base[p].copy() for p in "US"}
    app_cell = {p: pf(base[p], ph_app) for p in "US"}
    for j in range(N_CROSS):
        m = fit_fold != j
        tab = fit_table(fit_cell[m], fit_y[m], fit_w[m])
        for p in "US":
            a = fold_w == j
            if p == "S":
                a &= elig_w
            out[p][a] = apply_table(tab, base[p][a], app_cell[p][a])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--oof", type=Path,
                        default=REPO.parent / "experiments" / "results" / "SO-026" / "oof_predictions-screen.npz")
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-027")
    parser.add_argument("--seeds", type=int, default=5, help="cross-fit seeds (sleeper fold assignments)")
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 2 cross-fit seeds, 100 bootstrap draws; output in C:\\bch\\tests\\SO-027")
    args = parser.parse_args()
    if args.test:
        args.seeds, args.boot = 2, 100
        args.out = ab.TEST_ROOT / "SO-027"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.oof.exists():
        raise SystemExit(f"{args.oof} not found: it is SO-026's screen output (python scripts\\run.py so026 --screen)")

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    S = ab.load_setup(args.data, args.features)
    z = np.load(args.oof, allow_pickle=False)
    assert np.array_equal(z["rec"], S.rec) and np.allclose(z["t"], S.t) and np.allclose(z["y"], S.y), \
        "SO-026 predictions do not match the setup"
    base = {v: {p: z[f"{p}_{v}_r1"].astype(float) for p in "US"} for v in (CONTROL, PHASE, NEARFAR)}
    coef, rec, y = S.scorer.coef, S.rec, S.y
    onset = S.sessions["n2_onset"].to_numpy(float)
    r30 = np.mod(onset, EPOCH_S)
    on_grid = np.isclose(r30, 0) | np.isclose(r30, EPOCH_S)
    ph = phase_of(S.t)
    shift = np.random.default_rng([args.seed, 27]).integers(1, 6, S.n_rec) * 5.0  # 5..25 s per recording
    ph_wrong = phase_of(S.t, shift[rec])
    elig_w = S.eligible[rec]

    def perrec(pred: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        wt = coef * np.abs(pred - y) * (1.0 if extra is None else extra)
        return np.bincount(rec, weights=wt, minlength=S.n_rec)

    def macro(pr: dict, sel: np.ndarray | None = None) -> dict:
        sel = np.ones(S.n_rec, bool) if sel is None else sel
        u, s = float(pr["U"][sel].mean()), float(pr["S"][S.eligible & sel].mean())
        return dict(unseen=u, seen=s, macro=(u + s) / 2)

    say(f"SO-027  phase recalibration table on SO-026's repeat-1 out-of-fold predictions"
        f"{' (TEST)' if args.test else ''}")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(y)} windows; {N_CROSS} sleeper folds x {args.seeds} "
        f"cross-fit seeds; {len(PRED_EDGES) + 1} prediction bins x {N_PHASE} phases, min {MIN_CELL} windows per cell")
    say(f"onsets on the 30 s grid: {int(on_grid.sum())} / {S.n_rec}")

    # Variants: name -> (base key, kind, apply phase)
    variants = {
        "control": (CONTROL, "none", None),
        "control + bins only": (CONTROL, "bins", ph),
        "control + snap": (CONTROL, "snap", ph),
        "control + table": (CONTROL, "table", ph),                       # primary
        "control + table, wrong phase": (CONTROL, "table", ph_wrong),    # sealed-grid downside
        "n2_phase": (PHASE, "none", None),
        "n2_phase + table": (PHASE, "table", ph),
        "n2_phase_nearfar": (NEARFAR, "none", None),
        "n2_phase_nearfar + table": (NEARFAR, "table", ph),              # secondary
    }
    PRIMARY, SECONDARY, WRONG = "control + table", "n2_phase_nearfar + table", "control + table, wrong phase"
    pr = {k: {p: np.zeros(S.n_rec) for p in "US"} for k in variants}
    pr_bin = {k: {p: np.zeros((4, S.n_rec)) for p in "US"} for k in variants}
    near_bias = {k: 0.0 for k in variants}
    per_seed = {k: [] for k in variants}
    for s in range(args.seeds):
        fold_w = (np.random.default_rng([args.seed, 27, s]).permutation(S.n_sub) % N_CROSS)[S.subject_idx][rec]
        for k, (v, kind, ph_app) in variants.items():
            b = base[v]
            if kind == "none":
                out = b
            elif kind == "snap":
                out = {p: snap(b[p], ph_app) for p in "US"}
            else:
                out = recalibrate(S, b, kind == "table", fold_w, ph, ph_app)
            one = {p: perrec(out[p]) for p in "US"}
            per_seed[k].append(macro(one)["macro"])
            for p in "US":
                pr[k][p] += one[p] / args.seeds
                for bi in range(4):
                    pr_bin[k][p][bi] += perrec(out[p], S.bin_idx == bi) / args.seeds
            held = {"U": np.ones(len(y), bool), "S": elig_w}
            near_bias[k] += float(np.mean([(out[p] - y)[held[p] & (S.bin_idx == 0)].mean() for p in "US"])) / args.seeds

    got = macro(pr["control"])["macro"]
    ok = abs(got - SO026_CONTROL_MACRO) < REPRO_TOL
    say(f"REPRODUCTION control macro: {got:.4f} vs {SO026_CONTROL_MACRO} (SO-026 screen) -> {'OK' if ok else 'MISMATCH'}")
    if not ok and not args.test:
        raise SystemExit("the saved control predictions do not reproduce SO-026's control")

    summary: dict = {"design": dict(pred_edges=PRED_EDGES.tolist(), phase_step=PHASE_STEP, min_cell=MIN_CELL,
                                    n_cross=N_CROSS, seeds=args.seeds), "reproduction_ok": bool(ok),
                     "absolute": {}, "per_seed": per_seed}
    say("\nW-bMAE in seconds (lower is better); each recording averaged over the cross-fit seeds")
    say(f"  {'variant':32s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}   macro over seeds (min-max)")
    for k in variants:
        a = macro(pr[k])
        summary["absolute"][k] = a
        rng_txt = "" if variants[k][1] in ("none", "snap") else f"{min(per_seed[k]):.2f}-{max(per_seed[k]):.2f}"
        say(f"  {k:32s} {a['unseen']:8.2f} {a['seen']:8.2f} {a['macro']:8.2f}   {rng_txt}")

    boot = ab.make_boot(S, args.boot, args.seed)
    say("\nGain (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'comparison':44s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    gains = {}
    comps = [(PRIMARY, "control"), ("control + bins only", "control"), ("control + snap", "control"),
             (PRIMARY, "control + bins only"), (WRONG, "control"), ("n2_phase + table", "control"),
             (SECONDARY, "control"), (SECONDARY, PRIMARY)]
    for new, old in comps:
        g = boot(pr[old]["U"] - pr[new]["U"], pr[old]["S"] - pr[new]["S"])
        gains[f"{new} vs {old}"] = g
        say(f"  {(new + ' vs ' + old)[:44]:44s} {ab.fmt(g)}")
    summary["gain"] = gains

    say("\nSubsets, macro (control -> control + table; wrong phase)")
    summary["subsets"] = {}
    for label, sel in (("on-grid", on_grid), ("off-grid", ~on_grid), ("train split", ~S.is_test),
                       ("test split", S.is_test)):
        c, t_, w_ = (macro(pr[k], sel)["macro"] for k in ("control", PRIMARY, WRONG))
        summary["subsets"][label] = dict(control=c, table=t_, wrong_phase=w_)
        say(f"  {label:11s} ({int(sel.sum()):3d} recs): {c:6.2f} -> {t_:6.2f} ({c - t_:+.2f}); wrong phase {w_:6.2f}")
    d_u = float((pr[PRIMARY]["U"] - pr["control"]["U"])[S.early].mean())
    d_s = float((pr[PRIMARY]["S"] - pr["control"]["S"])[S.early & S.eligible].mean())
    summary["early"] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
    say(f"  early onset (<= 180 s): change vs control (positive = worse) unseen {d_u:+.2f}  seen {d_s:+.2f}")

    say("\nMacro W-bMAE split by true-time bin (rows add up to the totals); [0,40) mean signed error")
    say(f"  {'variant':32s} " + " ".join(f"{b:>10s}" for b in BIN_LABELS) + "   [0,40) bias")
    summary["bin_wbmae"], summary["near_bias"] = {}, near_bias
    for k in variants:
        bw = [float(np.mean([pr_bin[k]["U"][bi].mean(), pr_bin[k]["S"][bi][S.eligible].mean()])) for bi in range(4)]
        summary["bin_wbmae"][k] = bw
        say(f"  {k:32s} " + " ".join(f"{x:10.2f}" for x in bw) + f"   {near_bias[k]:+8.1f}")

    # Package table: the same design, fit once on all of the control's out-of-fold predictions (pooled U + S).
    fit_cell = np.r_[cells(base[CONTROL]["U"], ph), cells(base[CONTROL]["S"], ph)[elig_w]]
    tab = fit_table(fit_cell, np.r_[y, y[elig_w]], np.r_[coef, coef[elig_w]])
    n_cells = (len(PRED_EDGES) + 1) * N_PHASE
    say(f"\nPackage table (control, all out-of-fold predictions): {len(tab)} of {n_cells} cells filled")
    (args.out / "table.json").write_text(json.dumps(dict(
        model=CONTROL, source=str(args.oof.name), pred_edges=PRED_EDGES.tolist(), phase_step=PHASE_STEP,
        epoch_s=EPOCH_S, min_cell=MIN_CELL,
        rule="cell = digitize(pred, pred_edges) * 6 + floor(((-t) mod 30) / 5); value if cell in table else pred",
        cells={str(c): dict(value=v, n=n) for c, (v, n) in sorted(tab.items())}), indent=2))

    g = gains[f"{PRIMARY} vs control"]
    checks = {
        f"1 control + table macro gain >= {MIN_GAIN} s ({g['macro']['gain']:+.2f})": g["macro"]["gain"] >= MIN_GAIN,
        f"2 macro interval lower end > {MIN_LOW} s ({g['macro']['ci'][0]:+.2f})": g["macro"]["ci"][0] > MIN_LOW,
        "3 both protocols positive (interval lower end > 0)": g["unseen"]["ci"][0] > 0 and g["seen"]["ci"][0] > 0,
    }
    say("\nDecision rule (SO-027 record)")
    for k, okk in checks.items():
        say(f"  {'PASS' if okk else 'FAIL'}  {k}")
    verdict = all(checks.values())
    summary["rule"] = {k: bool(v) for k, v in checks.items()}
    summary["candidate"] = verdict
    say(f"  -> {'CANDIDATE: package the sealed SO-024 model + table.json (upload 1)' if verdict else 'NOT a candidate'}")
    say("  (reported, not gated: wrong-phase and off-grid rows; the near/far secondary needs repeats 2-3 to package)")

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"oof": args.oof, "seed": args.seed}, name="provenance.json")
    print(f"outputs: {args.out}")


if __name__ == "__main__":
    main()
