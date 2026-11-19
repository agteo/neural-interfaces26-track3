"""SO-033: package the SO-028 model (`nearfar_bag` + SO-027 phase table) as a streaming Codabench submission.

Builds two packages with the same code, one after the other:

    train   the 500 public `train` recordings; its offline score on the 40 public test recordings is out-of-sample
            as far as the models go (context only; the table's out-of-fold predictions come from SO-028's screen
            cross-validation, whose models saw the test recordings in other folds)
    all     all 540 recordings; the sealed candidate (its offline test score is in-sample)

Construction (SO-024's, plus SO-025/SO-026/SO-028/SO-027; the settings are theirs, unchanged):

  1. two classifiers on the 53 instantaneous columns: N2-likeness (post-onset vs >= 90 s before onset) and near/far
     (< 90 s vs >= 300 s); each fitted on all training recordings (used at inference) and, for the regressor's
     training scores, out-of-fold over 5 inner folds grouped by sleeper;
  2. three regressors (seeds 33, 1033, 2033) on 240 columns [227 base, 6 N2 score columns, phase, 6 near/far score
     columns], SO-008's settings; the bag is the mean of the three clipped predictions;
  3. the table (SO-027's cells and weighted median) fitted on SO-028's out-of-fold `nearfar_bag` predictions of the
     training recordings (repeat 1, protocol U plus eligible S);
  4. checks: numpy trees equal scikit-learn; streaming equivalence on real recordings one window at a time (row
     logic, rounding, per-recording W-bMAE, deepcopy + reset_state, no look-ahead, speed);
  5. write submission.py (a copy of ``so033_submission.py``), trees.npz, table.json, config.json and a flat ZIP.

Usage, from 2026-competition:
    python scripts/run.py so033 --test      # scratch output, never a result
    python scripts/run.py so033             # both packages (CPU, tens of minutes)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so009_build_submission as so009  # noqa: E402
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so024_build_submission as b24  # noqa: E402
import so025_state_scores as s25  # noqa: E402
import so026_phase as s26  # noqa: E402
import so027_phase_table as t27  # noqa: E402
import so028_lattice as s28  # noqa: E402
import so033_submission as sub  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, default_data_dir  # noqa: E402
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

WORKSPACE = so009.WORKSPACE
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"
SO028_OOF = WORKSPACE / "experiments" / "results" / "SO-028" / "oof_predictions-screen.npz"
TEST_WINDOWS_10X = 58_700
FEATURE_TOL = 1e-3
SCORE_TOL = 0.1
MS_LIMIT = 10.0
N_INNER = 5
BAG_OFFSETS = s28.BAG_SEEDS


def fit_clf(X, lab, cw, fit_idx, seed):
    params = dict(s21.CLF_PARAMS)
    if ab.FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], ab.FAST["iter_cap"])
    idx = fit_idx[:: ab.FAST["step"]]
    model = HistGradientBoostingClassifier(**params, random_state=seed)
    model.fit(X[idx], lab[idx], sample_weight=cw[idx] / cw[idx].mean())
    assert list(model.classes_) == [0, 1]
    return model


def build_package(which, S, C, NF, X_ctrl, ph, sessions, args, base_names, extra_names, say, other) -> dict:
    tag = f"SO-033-nearfar-table-{which}"
    out = WORKSPACE / "submissions" / tag if not args.test else args.results / "package" / tag
    fit_rec = S.is_train if which == "train" else np.ones(S.n_rec, bool)
    seed = args.seed
    say(f"\n=== {tag}: trained on {int(fit_rec.sum())} recordings ===")
    started = time.time()
    tr_c = fit_rec[C["rec"]]
    X_i = C["X_inst"]

    # 1. classifiers: deployed (all training recordings) and out-of-fold training scores
    rng = np.random.default_rng([seed, 24, int(fit_rec.sum())])
    inner = s21.inner_folds("U", fit_rec, S.subject_idx, N_INNER, rng)
    specs = {"n2": (C["lab"], C["cw"]), "nf": (NF["lab"], NF["cw"])}
    clfs, s_oof, s_fin = {}, {}, {}
    for name, (lab, cw) in specs.items():
        usable = lab >= 0
        clfs[name] = fit_clf(X_i, lab, cw, np.flatnonzero(tr_c & usable), seed)
        s = np.zeros(len(C["rec"]))
        for j in range(N_INNER):
            in_j = (inner == j)[C["rec"]]
            if in_j.any():
                s[in_j] = s21.clf_score(X_i, lab, cw, np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j), seed)
        s_oof[name] = s
        s_fin[name] = b24.clip_logit(clfs[name].decision_function(X_i))
    say(f"1. two classifiers ({clfs['n2'].n_iter_}, {clfs['nf'].n_iter_} trees) and {N_INNER} inner folds by sleeper each: "
        f"{time.time() - started:.0f} s")
    ctx_tr = {k: s21.score_context(C["rec"], s_oof[k])[C["pre_pos"]] for k in specs}
    ctx_dep = {k: s21.score_context(C["rec"], s_fin[k])[C["pre_pos"]] for k in specs}
    X_train = np.concatenate([X_ctrl, ctx_tr["n2"], ph[:, None].astype(np.float32), ctx_tr["nf"]], axis=1)
    X_deploy = np.concatenate([X_ctrl, ctx_dep["n2"], ph[:, None].astype(np.float32), ctx_dep["nf"]], axis=1)
    assert X_train.shape[1] == sub.N_FEATURES, X_train.shape

    # 2. three regressors
    regs = []
    for off in BAG_OFFSETS:
        regs.append(b24.fit_regressor(X_train, S.y, S.w, fit_rec[S.rec], seed + off))
        say(f"2. regressor seed {seed + off} ({regs[-1].n_iter_} trees) ({time.time() - started:.0f} s)")
    te_w = S.is_test[S.rec]

    def bag_of(X):
        return np.mean([np.clip(m.predict(X), 0.0, CAP_S) for m in regs], axis=0)

    # 3. table
    oof = np.load(SO028_OOF)
    assert np.array_equal(oof["rec"], S.rec)
    elig, keep = S.eligible[S.rec], fit_rec[S.rec]
    cells, ys, ws = [], [], []
    for p in "US":
        pred = oof[f"{p}_nearfar_bag_r1"].astype(np.float64)
        m = keep & (elig if p == "S" else np.ones_like(keep))
        cells.append(t27.cells(pred[m], ph[m]))
        ys.append(S.y[m])
        ws.append(S.scorer.coef[m])
    old = t27.MIN_CELL
    t27.MIN_CELL = 40
    try:
        table = t27.fit_table(np.concatenate(cells), np.concatenate(ys), np.concatenate(ws))
    finally:
        t27.MIN_CELL = old
    say(f"3. table: {len(table)} cells, fitted on {int(fit_rec.sum())} recordings' out-of-fold `nearfar_bag` predictions")

    def tabled(bag, phase):
        return t27.apply_table(table, bag, t27.cells(bag, phase))

    pred = np.zeros(len(S.y))
    bag_te = bag_of(X_deploy[te_w])
    pred[te_w] = tabled(bag_te, ph[te_w])
    wb_test = float(S.scorer.per_recording(pred)[S.is_test].mean())
    summary: dict = {"tag": tag, "train_on": which, "test_mode": bool(args.test), "offline_test_wbmae": wb_test,
                     "n_table_cells": len(table)}
    say(f"   offline W-bMAE on the {int(S.is_test.sum())} test recordings (bag + table): {wb_test:.4f}"
        + ("  [TEST MODE: 10 trees, not comparable]" if args.test else ""))
    if which == "train":
        other["train_wbmae"] = wb_test
    elif other.get("train_wbmae") is not None:
        lower = wb_test < other["train_wbmae"]
        say(f"   sanity: in-sample {wb_test:.4f} {'<' if lower else '>='} the train package's {other['train_wbmae']:.4f} "
            f"-> {'OK' if lower else 'UNEXPECTED'}")

    # 3b. numpy trees vs scikit-learn
    reg_arr = [so009.export_trees(m) for m in regs]
    clf_arr = {k: so009.export_trees(v) for k, v in clfs.items()}
    reg_trees = [sub.TreeEnsemble(a) for a in reg_arr]
    clf_trees = {k: sub.TreeEnsemble(a) for k, a in clf_arr.items()}
    r = np.random.default_rng(0)
    idx = r.choice(len(S.y), size=2000, replace=False)
    rows = X_deploy[idx].astype(np.float64)
    rows[r.random(rows.shape) < 0.02] = np.nan
    reg_err = max(float(np.max(np.abs(m.predict(rows) - np.array([t.predict_row(x) for x in rows]))))
                  for m, t in zip(regs, reg_trees))
    rows_c = X_i[C["pre_pos"][idx]].astype(np.float64)
    rows_c[r.random(rows_c.shape) < 0.02] = np.nan
    clf_err = max(float(np.max(np.abs(clfs[k].decision_function(rows_c) - np.array([clf_trees[k].predict_row(x) for x in rows_c]))))
                  for k in clfs)
    ok = reg_err < 1e-9 and clf_err < 1e-9
    say(f"3b. numpy trees vs scikit-learn on 2000 rows (2% NaN): regressors max |diff| = {reg_err:.2e}, classifiers "
        f"{clf_err:.2e} -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit("exported trees do not reproduce scikit-learn")
    summary.update(reg_tree_max_abs_diff=reg_err, clf_tree_max_abs_diff=clf_err)

    # 4. streaming equivalence
    table_f = {int(k): float(v[0]) for k, v in table.items()}
    proto = sub.StreamingNearFar(reg_trees, clf_trees["n2"], clf_trees["nf"], table_f)
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    chosen = list(dict.fromkeys(
        list(np.flatnonzero(S.is_test)[:4]) + list(np.flatnonzero(S.is_train)[:2])
        + [int(np.argmin(onset)), int(np.argmax(onset))]))[: args.check_recordings]
    starts = np.concatenate([[0], np.cumsum(np.bincount(S.rec, minlength=S.n_rec))])
    stream_all, batch_all = np.zeros(len(S.y)), np.zeros(len(S.y))
    cache_diff = pred_diff = 0.0
    n_windows = n_cache_off = n_pred_off = n_nan = 0
    elapsed = 0.0
    for r_i in chosen:
        sl = slice(int(starts[r_i]), int(starts[r_i + 1]))
        n = sl.stop - sl.start
        w = so009.read_windows(args.data, sessions.iloc[r_i], n)
        cache = X_deploy[sl]
        bag_b = bag_of(cache)
        batch_all[sl] = tabled(bag_b, ph[sl])
        st = copy.deepcopy(proto)
        st.reset_state()
        for i in range(n):
            t0 = time.perf_counter()
            p = float(st.predict(torch.from_numpy(w[i:i + 1]))[0])
            elapsed += time.perf_counter() - t0
            stream_all[sl.start + i] = p
            d = abs(p - batch_all[sl.start + i])
            pred_diff = max(pred_diff, d)
            n_pred_off += d > 0.05
        # row-level comparison with the cached deployed columns (separate pass, untimed)
        st2 = copy.deepcopy(proto)
        st2.reset_state()
        for i in range(n):
            row, _ = st2.step(w[i])
            if (np.isnan(row) != np.isnan(cache[i])).any():
                n_nan += 1
                continue
            both = ~np.isnan(row)
            dd = float(np.max(np.abs(row[both] - cache[i][both]))) if both.any() else 0.0
            cache_diff = max(cache_diff, dd)
            n_cache_off += dd > FEATURE_TOL
        n_windows += n
    ms = 1000 * elapsed / n_windows
    wb_s = S.scorer.per_recording(stream_all)[chosen]
    wb_b = S.scorer.per_recording(batch_all)[chosen]
    score_diff = float(np.max(np.abs(wb_s - wb_b)))
    say(f"4. streaming on {len(chosen)} recordings ({n_windows} windows, one at a time):")
    say(f"   row vs cached deployed columns: max |diff| = {cache_diff:.2e}; windows off by more than {FEATURE_TOL:g}: "
        f"{n_cache_off}; NaN-pattern differences {n_nan}")
    say(f"   prediction vs batch bag + table: max |diff| = {pred_diff:.3f} s; windows off by more than 0.05 s: "
        f"{n_pred_off} of {n_windows}; max per-recording |W-bMAE diff| = {score_diff:.4f} s (tolerance {args.score_tol})")
    speed_ok = ms <= MS_LIMIT
    say(f"   speed: {ms:.2f} ms per window; ten times the test set (~{TEST_WINDOWS_10X:,} windows) = "
        f"{ms * TEST_WINDOWS_10X / 1000 / 60:.1f} min of the 60 min budget -> {'PASS' if speed_ok else 'FAIL'} "
        f"(limit {MS_LIMIT:g} ms)")
    a, b = copy.deepcopy(proto), copy.deepcopy(proto)
    nw = int(min(24, starts[chosen[0] + 1] - starts[chosen[0]]))
    half = nw // 2
    w = so009.read_windows(args.data, sessions.iloc[chosen[0]], nw)
    first = [float(a.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(nw)]
    a.reset_state()
    again = [float(a.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(nw)]
    other_copy = [float(b.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(nw)]
    contract_ok = first == again == other_copy
    say(f"   deepcopy + reset_state contract ({nw} windows, three runs identical): {'OK' if contract_ok else 'FAILED'}")
    noisy = w.copy()
    noisy[half:] = np.random.default_rng(3).normal(0, 50, noisy[half:].shape).astype(np.float32)
    c = copy.deepcopy(proto)
    c.reset_state()
    changed = [float(c.predict(torch.from_numpy(noisy[i:i + 1]))[0]) for i in range(nw)]
    causal_ok = changed[:half] == first[:half]
    say(f"   no look-ahead (windows {half}-{nw - 1} replaced by noise; predictions 0-{half - 1} unchanged): "
        f"{'OK' if causal_ok else 'FAILED'}")
    summary.update(stream_cache_max_abs_diff=cache_diff, windows_checked=n_windows, windows_pred_off=int(n_pred_off),
                   stream_prediction_max_abs_diff=pred_diff, max_recording_wbmae_diff=score_diff, ms_per_window=ms,
                   check_speed_pass=bool(speed_ok), contract_ok=bool(contract_ok), causal_ok=bool(causal_ok),
                   equivalence_recordings=[int(c_) for c_ in chosen])
    if not (score_diff < args.score_tol and contract_ok and causal_ok):
        raise SystemExit("streaming equivalence/contract failed; not packaging")

    # 5. package
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for i, a_ in enumerate(reg_arr):
        arrays.update({f"reg{i}_{k}": v for k, v in a_.items()})
    arrays.update({f"clfn2_{k}": v for k, v in clf_arr["n2"].items()})
    arrays.update({f"clfnf_{k}": v for k, v in clf_arr["nf"].items()})
    np.savez_compressed(out / "trees.npz", **arrays)
    (out / "table.json").write_text(json.dumps({str(k): v for k, v in table_f.items()}))
    (out / "config.json").write_text(json.dumps(dict(
        model="nearfar_bag + phase table", train_on=which, n_features=int(X_train.shape[1]), n_regressors=len(regs),
        n_table_cells=len(table), seed=seed), indent=2))
    shutil.copy2(Path(sub.__file__), out / "submission.py")
    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("submission.py", "trees.npz", "table.json", "config.json"):
            zf.write(out / name, arcname=name)
    say(f"5. packaged {zip_path} ({zip_path.stat().st_size / 1024:.0f} KB)")
    summary.update(zip=str(zip_path), zip_kb=round(zip_path.stat().st_size / 1024, 1))
    say(f"   replay it with the competition's own evaluator (expected W-bMAE about the offline value, {wb_test:.4f}):")
    say(f'     . .\\scripts\\env.ps1; $env:COMPET_SUBMISSION_DIR = "{out}"')
    say(f'     benchopt run tracks\\sleep_onset -d Interaxon2026Muse -s "{out}\\submission.py" --no-plot')
    (args.results / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--check-recordings", type=int, default=8)
    parser.add_argument("--score-tol", type=float, default=SCORE_TOL,
                        help="max per-recording W-bMAE difference, streamed vs batch (a rounding flip of one table cell moves a window by 30 s)")
    parser.add_argument("--results", type=Path, default=WORKSPACE / "experiments" / "results" / "SO-033")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 10 trees on every 8th window, 2 equivalence recordings; "
                        "output in C:\\bch\\tests\\SO-033, uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.check_recordings = 2
        args.allow_uncommitted = True
        args.results = TEST_ROOT / "SO-033"
        ab.FAST.update(step=8, iter_cap=10)
        print(f"TEST MODE: output goes to {args.results}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.results.mkdir(parents=True, exist_ok=True)
    if not args.post.exists() or not SO028_OOF.exists():
        raise SystemExit("needs the post-onset cache (so021_extract_postonset.py) and SO-028's saved screen predictions")
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t)
    extra_names = [str(x) for x in e["names"]]
    base_names = list(S.base_names)
    X_blk, _, _ = causal_features(S.rec, S.t, e["feat"], extra_names)
    X_ctrl = np.concatenate([S.X_eeg, S.X_time, X_blk], axis=1)
    assert X_ctrl.shape[1] == 227, X_ctrl.shape
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(x) for x in z["names"]] == base_names and [str(x) for x in z["names_extra"]] == extra_names
    C = s21.build_combined(S, extra_names, e["feat"], P)
    NF = s25.nearfar_inputs(C)
    ph = s26.phase_of(S.t)[:, 0].astype(float)
    say(f"SO-033  streaming package of `nearfar_bag` + phase table (SO-028 / SO-027): {S.n_rec} recordings, "
        f"{len(S.y)} pre-onset windows + {len(P['rec'])} post-onset windows (classifier training only), 240 columns")
    other: dict = {}
    summaries = {}
    for which in ("train", "all"):
        summaries[which] = build_package(which, S, C, NF, X_ctrl, ph, S.sessions, args, base_names, extra_names, say, other)
    say("\nSummary (speed measured here; the Benchopt replay is next)")
    for which, s in summaries.items():
        say(f"  {which:5s} offline test W-bMAE {s['offline_test_wbmae']:.4f}  {s['ms_per_window']:.2f} ms per window  "
            f"speed {'PASS' if s['check_speed_pass'] else 'FAIL'}  max recording W-bMAE diff {s['max_recording_wbmae_diff']:.4f}")
    (args.results / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.results, extra={"features": args.features, "extra": args.extra, "post": args.post})
    say(f"outputs: {args.results}")


if __name__ == "__main__":
    main()
