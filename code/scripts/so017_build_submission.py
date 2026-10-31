"""SO-017: package the SO-016 model (``eeg_time_extra``, 227 columns) as a streaming Codabench submission.

Same steps as SO-009 / SO-014, with the SO-016 feature block added and a stricter streaming check
(each step is verified before the next; the script stops if one fails):

  1. train the boosting model (same hyperparameters, weights and seed as SO-008 / SO-016) on the 500
     training recordings (``--train-on train``, default) or all 540;
  2. offline score of that model on the 40 public test recordings (the number the Benchopt replay
     must equal); SO-014's `eeg_time` model on the same split scored 55.1370, for context only;
  3. export the fitted trees to plain arrays; the numpy evaluation must equal scikit-learn exactly;
  4. streaming equivalence on real recordings, one window at a time, in two parts:
       A. logic: the streamed 227-column row equals a batch pipeline run on the *same* float32
          windows (``so017_submission`` functions + ``causal_features``), which isolates the state
          logic from rounding;
       B. rounding: the streamed predictions and recording scores equal the offline model run on the
          cached features (computed from float64 data), which is what the replay is compared to;
     ``deepcopy`` and ``reset_state()`` must give identical runs; the time per window is measured;
  5. write ``submission.py`` (a copy of ``so017_submission.py``), ``trees.npz`` and ``config.json``
     to ``submissions/SO-017-eeg-time-extra-<split>/`` and a flat ZIP.

The final check (the competition's own evaluator) is a Benchopt replay, printed at the end.

Usage (after so016_extract_features.py), from 2026-competition, .venv active:
    python scripts/run.py so017 --test     # a few minutes; scratch output, never a result
    python scripts/run.py so017            # trained on the 500 train recordings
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
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so009_build_submission as so009  # noqa: E402
import so017_submission as sub  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import (CAP_S, Scorer, build_windows,  # noqa: E402
                                   default_data_dir, load_sessions)
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so012_seen_unseen import PARAMS  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402

WORKSPACE = so009.WORKSPACE
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"
SO014_OFFLINE = 55.1370        # SO-014 / SO-008 `eeg_time` on the 40 test recordings (context only)
TEST_WINDOWS_10X = 58_700      # about ten times the public test set (SO-013's projection basis)
FEATURE_TOL = 1e-3             # part A: streamed row vs batch on the same windows
SCORE_TOL = 0.05               # part B: per-recording W-bMAE, streamed vs offline model (s)
MS_LIMIT = 10.0                # rule 5: about 10 min for ten times the test set


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--train-on", choices=("train", "all"), default="train")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--check-recordings", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None, help="submission folder")
    parser.add_argument("--results", type=Path, default=WORKSPACE / "experiments" / "results" / "SO-017")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check (a few minutes): 10 trees on every 8th training window, 2 "
                        "equivalence recordings; output in C:\\bch\\tests\\SO-017, uncommitted allowed")
    args = parser.parse_args()
    tag = f"SO-017-eeg-time-extra-{args.train_on}"
    if args.test:
        args.check_recordings = 2
        args.allow_uncommitted = True
        args.results = TEST_ROOT / "SO-017"
        args.out = TEST_ROOT / "SO-017" / "package"
        print(f"TEST MODE: output goes to {args.results}; this checks that the script runs, "
              "it is not a result.", flush=True)
    require_committed(args.allow_uncommitted)
    out = args.out or WORKSPACE / "submissions" / tag
    args.results.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    sessions = load_sessions(args.data)
    n_rec = len(sessions)
    win = build_windows(sessions)
    rec, t, y = win["rec"], win["t"], win["y"]
    z = np.load(args.features, allow_pickle=False)
    assert np.array_equal(z["rec"], rec) and np.allclose(z["t"], t) and np.allclose(z["y"], y)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], rec) and np.allclose(e["t"], t), \
        "extra-feature cache does not match the windows (rebuild with so016_extract_features.py --force)"
    base_names = [str(s) for s in z["names"]]
    extra_names = [str(s) for s in e["names"]]
    X_eeg, X_time, _ = causal_features(rec, t, z["feat"], base_names)
    X_blk, _, _ = causal_features(rec, t, e["feat"], extra_names)
    X = np.concatenate([X_eeg, X_time, X_blk], axis=1)  # exactly SO-016's `eeg_time_extra`
    assert X.shape[1] == 227 and X_eeg.shape[1] == 105 and X_blk.shape[1] == 120, X.shape
    scorer = Scorer(win, n_rec)
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    fit_rec = is_train if args.train_on == "train" else np.ones(n_rec, bool)

    say(f"SO-017  streaming submission '{tag}': {X.shape[1]} features, trained on "
        f"{int(fit_rec.sum())} recordings")
    started = time.time()
    if args.test:
        params = dict(PARAMS, max_iter=10)
        idx = np.flatnonzero(fit_rec[rec])[::8]
        model = HistGradientBoostingRegressor(**params, random_state=args.seed)
        w = scorer.coef[idx]
        model.fit(X[idx], y[idx], sample_weight=w / w.mean())
    else:
        model = so009.train_model(X, y, scorer.coef, fit_rec[rec], args.seed)
        for k, v in PARAMS.items():
            assert model.get_params()[k] == v, (k, model.get_params()[k], v)
    say(f"1. trained {model.n_iter_} trees in {time.time() - started:.0f} s")

    summary: dict = {"tag": tag, "train_on": args.train_on, "n_features": int(X.shape[1]),
                     "test_mode": bool(args.test)}
    te_w = is_test[rec]
    pred_test = np.zeros(len(y))
    pred_test[te_w] = np.clip(model.predict(X[te_w]), 0.0, CAP_S)
    wbmae_test = float(scorer.per_recording(pred_test)[is_test].mean())
    summary["offline_test_wbmae"] = wbmae_test
    say(f"2. offline W-bMAE on the {int(is_test.sum())} test recordings: {wbmae_test:.4f} "
        f"(SO-014 `eeg_time` scored {SO014_OFFLINE:.4f}; context only, the 40-recording test is noisy)"
        + ("  [TEST MODE: 10 trees, not comparable]" if args.test else ""))

    arrays = so009.export_trees(model)
    trees = sub.TreeEnsemble(arrays)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), size=3000, replace=False)
    rows = X[idx].astype(np.float64)
    rows[rng.random(rows.shape) < 0.02] = np.nan  # exercise the NaN branches
    tree_err = float(np.max(np.abs(model.predict(rows) - np.array([trees.predict_row(r) for r in rows]))))
    say(f"3. numpy tree evaluation vs scikit-learn on 3000 rows (2% NaN injected): "
        f"max |difference| = {tree_err:.2e} s -> {'OK' if tree_err < 1e-9 else 'MISMATCH'}")
    summary["tree_max_abs_diff"] = tree_err
    if tree_err >= 1e-9:
        raise SystemExit("exported trees do not reproduce scikit-learn")

    # 4. streaming equivalence on real recordings
    import torch

    onset = sessions["n2_onset"].to_numpy(dtype=float)
    chosen = list(dict.fromkeys(
        list(np.flatnonzero(is_test)[:4]) + list(np.flatnonzero(is_train)[:2])
        + [int(np.argmin(onset)), int(np.argmax(onset))]))[: args.check_recordings]
    proto = sub.StreamingEEGBoostExtra(trees)
    starts = np.concatenate([[0], np.cumsum(np.bincount(rec, minlength=n_rec))])
    pred_stream_all, pred_batch_all = np.zeros(len(y)), np.zeros(len(y))
    logic_diff = cache_diff = pred_diff = 0.0
    n_windows = n_logic_nan = n_cache_nan = n_cache_off = n_pred_off = 0
    elapsed = 0.0
    t_extra = 0.0
    for r in chosen:
        sl = slice(int(starts[r]), int(starts[r + 1]))
        n = sl.stop - sl.start
        w = so009.read_windows(args.data, sessions.iloc[r], n)  # float32, as the evaluator delivers
        w64 = w.astype(np.float64)
        zero = np.zeros(n, dtype=int)
        eeg_r, time_r, _ = causal_features(zero, t[sl], sub.window_features(w64), base_names)
        blk_r, _, _ = causal_features(zero, t[sl], sub.window_extra(w64), extra_names)
        ref = np.concatenate([eeg_r, time_r, blk_r], axis=1)  # batch pipeline on the same windows
        cache = X[sl]                                          # batch pipeline on the float64 cache
        batch_pred = np.clip(model.predict(cache), 0.0, CAP_S)
        feats_stream = copy.deepcopy(proto)
        feats_stream.reset_state()
        pred_stream = copy.deepcopy(proto)
        pred_stream.reset_state()
        for i in range(n):
            row = feats_stream.step(w[i])
            for other, name in ((ref[i], "logic"), (cache[i], "cache")):
                if np.isnan(row).sum() != np.isnan(other).sum() or \
                        (np.isnan(row) != np.isnan(other)).any():
                    if name == "logic":
                        n_logic_nan += 1
                    else:
                        n_cache_nan += 1
                    continue
                both = ~np.isnan(row)
                d = float(np.max(np.abs(row[both] - other[both]))) if both.any() else 0.0
                if name == "logic":
                    logic_diff = max(logic_diff, d)
                else:
                    cache_diff = max(cache_diff, d)
                    n_cache_off += d > FEATURE_TOL
            t0 = time.perf_counter()
            p = float(pred_stream.predict(torch.from_numpy(w[i:i + 1]))[0])
            elapsed += time.perf_counter() - t0
            pred_stream_all[sl.start + i] = p
            pred_diff = max(pred_diff, abs(p - batch_pred[i]))
            n_pred_off += abs(p - batch_pred[i]) > 0.05
        pred_batch_all[sl] = batch_pred
        if r == chosen[0]:                                     # cost of the 24 new features alone
            t0 = time.perf_counter()
            for i in range(n):
                sub.window_extra(w64[i:i + 1])
            t_extra = (time.perf_counter() - t0) / n
        n_windows += n
    ms = 1000 * elapsed / n_windows
    wb_stream = scorer.per_recording(pred_stream_all)[chosen]
    wb_batch = scorer.per_recording(pred_batch_all)[chosen]
    score_diff = float(np.max(np.abs(wb_stream - wb_batch)))
    say(f"4. streaming on {len(chosen)} recordings ({n_windows} windows, one at a time):")
    say(f"   A. logic, streamed row vs batch on the same float32 windows: max |feature diff| = "
        f"{logic_diff:.2e}, windows with a different NaN pattern = {n_logic_nan}")
    say(f"   B. rounding, streamed vs offline model on the cached float64 features: max |feature diff| = "
        f"{cache_diff:.2e}; windows with a feature off by more than {FEATURE_TOL:g}: {n_cache_off} "
        f"of {n_windows}; NaN-pattern differences {n_cache_nan}")
    say(f"      max |prediction diff| = {pred_diff:.3f} s; windows off by more than 0.05 s: {n_pred_off}; "
        f"max per-recording |W-bMAE diff| = {score_diff:.4f} s")
    logic_ok = logic_diff < FEATURE_TOL and n_logic_nan == 0
    score_ok = score_diff < SCORE_TOL
    say(f"   A {'OK' if logic_ok else 'FAILED'} (feature tolerance {FEATURE_TOL:g}); "
        f"B {'OK' if score_ok else 'FAILED'} (per-recording W-bMAE tolerance {SCORE_TOL} s)")
    proj_min = ms * TEST_WINDOWS_10X / 1000 / 60
    say(f"   speed: {ms:.2f} ms per window (the 24 new features alone: {1000 * t_extra:.2f} ms); "
        f"ten times the test set (~{TEST_WINDOWS_10X:,} windows) would take {proj_min:.1f} min of the "
        f"60 min budget -> rule 5 {'PASS' if ms <= MS_LIMIT else 'FAIL'} (limit {MS_LIMIT:g} ms per window)")
    summary.update(stream_logic_max_abs_diff=logic_diff, stream_cache_max_abs_diff=cache_diff,
                   windows_checked=n_windows, windows_cache_feature_off=int(n_cache_off),
                   windows_pred_off=int(n_pred_off), stream_prediction_max_abs_diff=pred_diff,
                   max_recording_wbmae_diff=score_diff, ms_per_window=ms,
                   ms_new_features=1000 * t_extra, projected_min_10x=proj_min,
                   rule5_pass=bool(ms <= MS_LIMIT), equivalence_recordings=[int(c) for c in chosen])
    a, b = copy.deepcopy(proto), copy.deepcopy(proto)
    w = so009.read_windows(args.data, sessions.iloc[chosen[0]], 12)
    first = [float(a.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(12)]
    a.reset_state()
    again = [float(a.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(12)]
    other = [float(b.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(12)]
    contract_ok = first == again == other
    say(f"   deepcopy + reset_state contract (12 windows, three runs identical): "
        f"{'OK' if contract_ok else 'FAILED'}")
    summary["contract_ok"] = bool(contract_ok)
    if not (logic_ok and score_ok and contract_ok):
        raise SystemExit("streaming equivalence/contract failed; not packaging")

    # 5. package
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "trees.npz", **arrays)
    (out / "config.json").write_text(json.dumps(dict(
        feature_set="eeg_time_extra", train_on=args.train_on, n_features=int(X.shape[1]),
        n_trees=len(arrays["roots"]), seed=args.seed), indent=2))
    shutil.copy2(Path(sub.__file__), out / "submission.py")
    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("submission.py", "trees.npz", "config.json"):
            zf.write(out / name, arcname=name)
    say(f"5. packaged {zip_path} ({zip_path.stat().st_size / 1024:.0f} KB): submission.py, trees.npz, "
        "config.json at the ZIP root")
    summary.update(zip=str(zip_path), zip_kb=round(zip_path.stat().st_size / 1024, 1))
    say("")
    say("Next: replay it with the competition's own evaluator (expected W-bMAE = the offline "
        f"test value above, {wbmae_test:.2f}):")
    say(f'  . .\\scripts\\env.ps1; $env:COMPET_SUBMISSION_DIR = "{out}"')
    say(f'  benchopt run tracks\\sleep_onset -d Interaxon2026Muse -s "{out}\\submission.py" --no-plot')

    (args.results / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    (args.results / f"{tag}-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.results, extra={"features": args.features, "extra": args.extra,
                                          "trees": out / "trees.npz", "config": out / "config.json"},
                     name=f"{tag}-provenance.json")


if __name__ == "__main__":
    main()
