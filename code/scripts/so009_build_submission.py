"""SO-009: package the SO-008 EEG model as a streaming Codabench submission.

Steps, each checked before the next:
  1. train the SO-008 boosting model (same features, hyperparameters and seed) on
     the 500 training recordings (``--train-on train``, default) or all 540;
  2. PARITY: with ``--train-on train`` its scores on the 40 test recordings must
     equal SO-008's official-split numbers (57.40 for EEG only), which proves the
     hyper-parameters and data path are the same;
  3. export the fitted trees to plain arrays and check that a numpy evaluation
     reproduces scikit-learn's predictions exactly (so the submission needs no
     scikit-learn and no pickle, hence no version risk on the worker);
  4. EQUIVALENCE: run the streaming feature code in ``so009_submission.py`` over
     real recordings, one window at a time as the evaluator does, and compare
     every feature and prediction with the offline batch pipeline; also check
     ``deepcopy`` and ``reset_state()``;
  5. write ``submission.py`` (a copy of ``so009_submission.py``), ``trees.npz`` and
     ``config.json`` to ``submissions/SO-009-<set>-<split>/`` and a flat ZIP.

The final check (the competition's own evaluator) is a Benchopt replay, printed at
the end. Usage (from 2026-competition, .venv active):

    python scripts/run.py so009                       # EEG only, trained on the 500 train recordings
    python scripts/run.py so009 --feature-set eeg_time
    python scripts/run.py so009 --train-on all        # more data; no parity check possible
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so009_submission as sub  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import (CAP_S, REPO, Scorer, build_windows,  # noqa: E402
                                   default_data_dir, load_sessions)
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402

WORKSPACE = REPO.parent
WIN_N = 640


def train_model(X, y, coef, train_win, seed):
    model = HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.06, max_iter=150, max_leaf_nodes=15,
        min_samples_leaf=300, l2_regularization=1.0, max_features=0.5,
        early_stopping=False, random_state=seed)  # identical to so008 fit_predict
    w = coef[train_win]
    model.fit(X[train_win], y[train_win], sample_weight=w / w.mean())
    return model


def export_trees(model) -> dict:
    """Flatten scikit-learn's fitted trees into plain arrays."""
    keys = ("feature", "threshold", "left", "right", "value", "missing_left", "is_leaf")
    parts = {k: [] for k in keys}
    roots, offset = [], 0
    for iteration in model._predictors:
        nodes = iteration[0].nodes
        assert not nodes["is_categorical"].any(), "categorical splits are not supported"
        roots.append(offset)
        parts["feature"].append(nodes["feature_idx"].astype(np.int64))
        parts["threshold"].append(nodes["num_threshold"].astype(np.float64))
        parts["left"].append(nodes["left"].astype(np.int64) + offset)
        parts["right"].append(nodes["right"].astype(np.int64) + offset)
        parts["value"].append(nodes["value"].astype(np.float64))
        parts["missing_left"].append(nodes["missing_go_to_left"].astype(bool))
        parts["is_leaf"].append(nodes["is_leaf"].astype(bool))
        offset += len(nodes)
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["roots"] = np.array(roots, dtype=np.int64)
    out["baseline"] = np.array(float(np.ravel(model._baseline_prediction)[0]))
    return out


def read_windows(data_dir: Path, row, n: int) -> np.ndarray:
    import mne

    mne.set_log_level("ERROR")
    vhdr = (data_dir / row["subject"] / row["session_id"] / "eeg" /
            f"{row['subject']}_{row['session_id']}_task-sleeponset_eeg.vhdr")
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
    data = raw.get_data() * 1e6  # volts -> microvolts, as in the feature extraction
    return data[:, : n * WIN_N].reshape(4, n, WIN_N).transpose(1, 0, 2).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--feature-set", choices=("eeg", "eeg_time"), default="eeg")
    parser.add_argument("--train-on", choices=("train", "all"), default="train")
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--check-recordings", type=int, default=8)
    parser.add_argument("--out", type=Path, default=None, help="submission folder")
    parser.add_argument("--results", type=Path,
                        default=WORKSPACE / "experiments" / "results" / "SO-009")
    parser.add_argument("--allow-uncommitted", action="store_true")
    args = parser.parse_args()
    require_committed(args.allow_uncommitted)
    tag = f"SO-009-{args.feature_set.replace('_', '-')}-{args.train_on}"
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
    X_eeg, X_time, _ = causal_features(rec, t, z["feat"], [str(s) for s in z["names"]])
    with_time = args.feature_set == "eeg_time"
    X = np.concatenate([X_eeg, X_time], axis=1) if with_time else X_eeg
    scorer = Scorer(win, n_rec)
    is_train = (sessions["split"] == "train").to_numpy()
    is_test = (sessions["split"] == "test").to_numpy()
    fit_rec = is_train if args.train_on == "train" else np.ones(n_rec, bool)

    say(f"SO-009  streaming submission '{tag}': {X.shape[1]} features, trained on "
        f"{int(fit_rec.sum())} recordings")
    started = time.time()
    model = train_model(X, y, scorer.coef, fit_rec[rec], args.seed)
    say(f"1. trained {model.n_iter_} trees in {time.time() - started:.0f} s")

    summary: dict = {"tag": tag, "feature_set": args.feature_set, "train_on": args.train_on}
    # 2. parity with SO-008's official-split result
    te_w = is_test[rec]
    pred_test = np.zeros(len(y))
    pred_test[te_w] = np.clip(model.predict(X[te_w]), 0.0, CAP_S)
    wbmae_test = float(scorer.per_recording(pred_test)[is_test].mean())
    summary["offline_test_wbmae"] = wbmae_test
    ref_file = WORKSPACE / "experiments" / "results" / "SO-008" / "summary.json"
    ref_key = f"hgb_{args.feature_set}"
    if args.train_on == "train" and ref_file.exists():
        ref = json.loads(ref_file.read_text())["official"][ref_key]["wbmae"]
        summary["so008_reference_wbmae"] = ref
        ok = abs(wbmae_test - ref) < 1e-6
        say(f"2. PARITY with SO-008 official split ({ref_key}): test W-bMAE {wbmae_test:.4f} vs "
            f"{ref:.4f} -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit("parity with SO-008 failed: hyper-parameters or data path differ")
    else:
        say(f"2. (no parity check for --train-on {args.train_on}) test W-bMAE {wbmae_test:.4f} "
            "(the public test recordings are inside the training data when --train-on all)")

    # 3. tree export, exactness check
    arrays = export_trees(model)
    trees = sub.TreeEnsemble(arrays)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), size=3000, replace=False)
    rows = X[idx].astype(np.float64)
    nan_mask = rng.random(rows.shape) < 0.02                      # exercise the NaN branches
    rows[nan_mask] = np.nan
    ref_pred = model.predict(rows)
    own_pred = np.array([trees.predict_row(r) for r in rows])
    tree_err = float(np.max(np.abs(ref_pred - own_pred)))
    say(f"3. numpy tree evaluation vs scikit-learn on 3000 rows (2% NaN injected): "
        f"max |difference| = {tree_err:.2e} s -> {'OK' if tree_err < 1e-9 else 'MISMATCH'}")
    summary["tree_max_abs_diff"] = tree_err
    if tree_err >= 1e-9:
        raise SystemExit("exported trees do not reproduce scikit-learn")

    # 4. streaming vs batch equivalence on real recordings
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    chosen = list(dict.fromkeys(
        list(np.flatnonzero(is_test)[:4]) + list(np.flatnonzero(is_train)[:2])
        + [int(np.argmin(onset)), int(np.argmax(onset))]))[: args.check_recordings]
    stream = sub.StreamingEEGBoost(trees, with_time=with_time)
    starts = np.concatenate([[0], np.cumsum(np.bincount(rec, minlength=n_rec))])
    feat_diff = pred_diff = 0.0
    n_windows = 0
    elapsed = 0.0
    import torch

    for r in chosen:
        n = int(starts[r + 1] - starts[r])
        w = read_windows(args.data, sessions.iloc[r], n)
        feats_stream = copy.deepcopy(stream)
        feats_stream.reset_state()
        pred_stream = copy.deepcopy(stream)
        pred_stream.reset_state()
        batch = X[starts[r]:starts[r + 1]]
        batch_pred = np.clip(model.predict(batch), 0.0, CAP_S)
        for i in range(n):
            row = feats_stream.step(w[i])
            both = ~(np.isnan(row) & np.isnan(batch[i]))
            if np.isnan(row).sum() != np.isnan(batch[i]).sum():
                raise SystemExit(f"recording {r} window {i}: NaN pattern differs")
            feat_diff = max(feat_diff, float(np.max(np.abs(row[both] - batch[i][both]))))
            t0 = time.perf_counter()
            p = float(pred_stream.predict(torch.from_numpy(w[i:i + 1]))[0])
            elapsed += time.perf_counter() - t0
            pred_diff = max(pred_diff, abs(p - batch_pred[i]))
        n_windows += n
    ms = 1000 * elapsed / n_windows
    say(f"4. streaming vs batch on {len(chosen)} recordings ({n_windows} windows, one at a time): "
        f"max |feature diff| = {feat_diff:.2e}, max |prediction diff| = {pred_diff:.3f} s; "
        f"{ms:.2f} ms per window (so about {ms * 80975 / 1000 / 60:.1f} min for all 80,975 windows)")
    summary.update(stream_feature_max_abs_diff=feat_diff, stream_prediction_max_abs_diff=pred_diff,
                   ms_per_window=ms, equivalence_recordings=[int(c) for c in chosen])
    equal_ok = feat_diff < 1e-3 and pred_diff < 0.05
    say(f"   equivalence {'OK' if equal_ok else 'FAILED'} (thresholds: feature 1e-3, prediction 0.05 s)")
    # deepcopy / reset contract
    a, b = copy.deepcopy(stream), copy.deepcopy(stream)
    w = read_windows(args.data, sessions.iloc[chosen[0]], 12)
    first = [float(a.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(12)]
    a.reset_state()
    again = [float(a.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(12)]
    other = [float(b.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(12)]
    contract_ok = first == again == other
    say(f"   deepcopy + reset_state contract (12 windows, three runs identical): "
        f"{'OK' if contract_ok else 'FAILED'}")
    summary["contract_ok"] = bool(contract_ok)
    if not (equal_ok and contract_ok):
        raise SystemExit("streaming equivalence/contract failed; not packaging")

    # 5. package
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "trees.npz", **arrays)
    (out / "config.json").write_text(json.dumps(dict(
        with_time=with_time, feature_set=args.feature_set, train_on=args.train_on,
        n_features=int(X.shape[1]), n_trees=len(arrays["roots"]), seed=args.seed), indent=2))
    shutil.copy2(Path(sub.__file__), out / "submission.py")
    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("submission.py", "trees.npz", "config.json"):
            zf.write(out / name, arcname=name)
    size_kb = zip_path.stat().st_size / 1024
    say(f"5. packaged {zip_path} ({size_kb:.0f} KB): submission.py, trees.npz, config.json at the ZIP root")
    summary.update(zip=str(zip_path), zip_kb=round(size_kb, 1))
    say("")
    say("Next: replay it with the competition's own evaluator (expected W-bMAE = the offline "
        f"test value above, {wbmae_test:.2f}):")
    say(f'  . .\\scripts\\env.ps1; $env:COMPET_SUBMISSION_DIR = "{out}"')
    say(f'  benchopt run tracks\\sleep_onset -d Interaxon2026Muse -s "{out}\\submission.py" --no-plot')

    (args.results / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    (args.results / f"{tag}-report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.results, extra={"features": args.features, "trees": out / "trees.npz",
                                          "config": out / "config.json"},
                     name=f"{tag}-provenance.json")


if __name__ == "__main__":
    main()
