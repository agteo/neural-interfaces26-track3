"""SO-046 (the `all` package only; SO-045 with twelve GRUs instead of six): package the stack (SO-044) as a streaming Codabench submission: 0.5 * (mean of twelve cut-trained GRUs) + 0.5 * (3-seed bag of near/far-scored trees).

Builds two packages with the same code (`train`: the 500 public train recordings; `all`: all 540, the sealed candidate). Trees: SO-036's `aug_nfbag` (237 columns: 225 causal EEG columns, six
N2-score and six near/far-score columns, no time columns; uncut + 2 randomly start-cut copies, D up to 600 s; bag seeds 33 / 1033 / 2033). GRUs: SO-029's network (53 instantaneous columns,
no log t) trained with a random start cut per recording and epoch, seeds 0 / 1000 / 2000 / 3000 / 4000 / 5000 (SO-040's six). The checks are SO-046's with the near/far classifier and the
tree bag added to the streamed prediction; speed limits: 10 ms per window in total and 4 ms for the two classifiers + score states (two classifiers instead of one). The record SO-046 has the rule.

Usage, from 2026-competition (GPU for the networks if idle, else CPU):
    python scripts/run.py so046 --test      # scratch output, never a result
    python scripts/run.py so046             # both packages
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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so009_build_submission as so009  # noqa: E402
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so034_startcut as s34  # noqa: E402
import torch  # noqa: E402
import so037_gru_cut as s37  # noqa: E402
import so029_gru_stream as s29  # noqa: E402
import so025_state_scores as s25  # noqa: E402
import so036_nearfar_cut as s36  # noqa: E402
import so046_submission as sub  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, default_data_dir  # noqa: E402
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so012_seen_unseen import PARAMS  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

WORKSPACE = so009.WORKSPACE
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"
SO017_OFFLINE = 53.3495        # SO-017 `eeg_time_extra` (no longer a parity target here), 500 train recordings, on the 40 test recordings
SO024_TRAIN_OFFLINE = 47.77    # SO-024 `train` package on the 40 test recordings
PLAUSIBLE_MAX = SO024_TRAIN_OFFLINE + 2.0   # record check 4: a trap for gross errors only
N_AUG, D_MAX_AUG = s34.N_AUG, s34.D_MAX_AUG   # SO-034's augmentation
TEST_WINDOWS_10X = 58_700
FEATURE_TOL = 1e-3             # part A: streamed row vs batch on the same windows
SCORE_TOL = 0.1                # part B: per-recording W-bMAE, streamed vs offline blend (s; float32 GRU recurrence, as SO-032)
MS_LIMIT = 10.0                # total per window
MS_ADDED_LIMIT = 4.0           # two classifiers + two score states
SD_RATIO_LOW, SD_RATIO_HIGH = 0.8, 1.25   # record check 5: trigger for the grouping comparison
N_INNER = 5


def fit_classifier(C, fit_idx, seed, lab=None, cw=None):
    """The deployed classifier: SO-021's settings, as ``s21.clf_score`` but returning the model."""
    params = dict(s21.CLF_PARAMS)
    if ab.FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], ab.FAST["iter_cap"])
    idx = fit_idx[:: ab.FAST["step"]]
    model = HistGradientBoostingClassifier(**params, random_state=seed)
    lab = C["lab"] if lab is None else lab
    cw = (C["cw"] if cw is None else cw)[idx]
    model.fit(C["X_inst"][idx], lab[idx], sample_weight=cw / cw.mean())
    assert list(model.classes_) == [0, 1]
    return model


def clip_logit(raw):
    return np.clip(raw, -sub.LOGIT_CLIP, sub.LOGIT_CLIP)


def fit_regressor(X, y, coef, mask, seed):
    if ab.FAST["iter_cap"]:   # test mode: 10 trees on every 8th window
        model = HistGradientBoostingRegressor(**dict(PARAMS, max_iter=ab.FAST["iter_cap"]), random_state=seed)
        idx = np.flatnonzero(mask)[:: ab.FAST["step"]]
        model.fit(X[idx], y[idx], sample_weight=coef[idx] / coef[idx].mean())
        return model
    model = so009.train_model(X, y, coef, mask, seed)
    for k, v in PARAMS.items():
        assert model.get_params()[k] == v, (k, model.get_params()[k], v)
    return model


def build_package(which, S, C, X_ctrl, sessions, args, base_names, extra_names, say, other: dict, tgt_d, seqs_d, device, hp) -> dict:
    tag = f"SO-046-stack12-{which}"
    out = WORKSPACE / "submissions" / tag if not args.test else args.results / "package" / tag
    fit_rec = (S.is_train if which == "train" else np.ones(S.n_rec, bool))
    seed = args.seed
    say(f"\n=== {tag}: trained on {int(fit_rec.sum())} recordings ===")
    started = time.time()

    # 1. classifiers (N2 and near/far), out-of-fold training scores, deployed scores
    NF = other["NF"]
    tr_c = fit_rec[C["rec"]]
    rng = np.random.default_rng([seed, 24, int(fit_rec.sum())])
    inner = s21.inner_folds("U", fit_rec, S.subject_idx, N_INNER, rng)  # by sleeper: the record's decision
    clfs, s_oof_d, s_final_d = {}, {}, {}
    for name, lab, cw in (("n2", C["lab"], C["cw"]), ("nf", NF["lab"], NF["cw"])):
        usable = lab >= 0
        clfs[name] = fit_classifier(C, np.flatnonzero(tr_c & usable), seed, lab, cw)
        s_o = np.zeros(len(C["rec"]))
        for j in range(N_INNER):
            in_j = (inner == j)[C["rec"]]
            if in_j.any():
                s_o[in_j] = s21.clf_score(C["X_inst"], lab, cw, np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j), seed)
        s_oof_d[name] = s_o
        s_final_d[name] = clip_logit(clfs[name].decision_function(C["X_inst"]))
    clf, clf_nf = clfs["n2"], clfs["nf"]
    s_oof, s_final = s_oof_d["n2"], s_final_d["n2"]
    say(f"1. classifiers (N2 {clf.n_iter_} trees, near/far {clf_nf.n_iter_} trees) and {N_INNER} inner folds by sleeper: {time.time() - started:.0f} s")

    # 2. regressor bag on 237 columns
    n_eeg = S.X_eeg.shape[1]
    onset = sessions["n2_onset"].to_numpy(float)
    aug_rng = np.random.default_rng([seed, 35, int(fit_rec.sum())])
    copies = [np.zeros(S.n_rec)]
    for _ in range(N_AUG):
        d = aug_rng.integers(0, D_MAX_AUG // int(s34.WIN_S) + 1, S.n_rec) * s34.WIN_S
        copies.append(np.where(d < onset - 2 * s34.WIN_S, d, 0.0))
    s_pre_oof = s_oof[C["pre_pos"]]
    s_pre_oof_nf = s_oof_d["nf"][C["pre_pos"]]
    parts = []
    for D_r in copies:
        kept, Xc = s36.cut_matrix(S, other["extra_feat"], extra_names, s_pre_oof, s_pre_oof_nf, D_r)
        coef = s34.window_weights(S.rec[kept], S.y[kept], S.n_rec)
        sel = fit_rec[S.rec[kept]]
        parts.append((Xc[sel], S.y[kept][sel], coef[sel]))
    X_train = np.concatenate([p[0] for p in parts])
    y_train = np.concatenate([p[1] for p in parts])
    w_train = np.concatenate([p[2] for p in parts])
    del parts
    kept0, X_deploy = s36.cut_matrix(S, other["extra_feat"], extra_names, s_final[C["pre_pos"]], s_final_d["nf"][C["pre_pos"]], np.zeros(S.n_rec))
    assert kept0.all() and X_train.shape[1] == sub.N_FEATURES and X_deploy.shape[1] == sub.N_FEATURES, X_train.shape
    tr_c_gru = fit_rec[C['rec']]
    say(f"   training rows: {len(y_train)} ({len(copies)} copies: uncut + {N_AUG} cut, D up to {D_MAX_AUG} s), {X_train.shape[1]} columns, bag of {len(s36.BAG_SEEDS)}")
    models = [fit_regressor(X_train, y_train, w_train, np.ones(len(y_train), bool), seed + off) for off in s36.BAG_SEEDS]
    del X_train, y_train, w_train

    def bag_predict(X):
        return np.mean([np.clip(m.predict(X), 0.0, CAP_S) for m in models], axis=0)

    # GRU: scaler = the training recordings' pre-onset rows (as s29.scale), 3 networks trained with random start cuts, no log t
    ref_rows = C["X_inst"][tr_c_gru & ~C["is_post"]]
    with np.errstate(all="ignore"):
        mu, sd_ = np.nanmean(ref_rows, axis=0), np.nanstd(ref_rows, axis=0)
    sd_ = np.where(np.isfinite(sd_) & (sd_ > 1e-6), sd_, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Z = s29.scale(C, tr_c_gru)
    assert np.allclose(Z, np.clip(np.nan_to_num((C["X_inst"] - mu) / sd_, nan=0.0), -8.0, 8.0))
    F_inst = torch.tensor(Z.astype(np.float32), device=device)
    t_c = torch.tensor(C["t"].astype(np.float32), device=device)
    nets = []
    for off in hp["seeds"]:
        net, use_time = s37.train_net(F_inst, t_c, tgt_d, seqs_d, np.flatnonzero(fit_rec), seed + off, hp, device, "aug_nt",
                                      sessions["n2_onset"].to_numpy(float))
        assert not use_time
        nets.append(net)
        say(f"   GRU seed {seed + off} trained with random start cuts ({time.time() - started:.0f} s)")
    starts0 = np.concatenate([[0], np.cumsum(np.bincount(S.rec, minlength=S.n_rec))])

    def gru_batch(r):
        sl = np.arange(starts0[r], starts0[r + 1])
        rows_pre = torch.tensor(C["pre_pos"][sl], device=device)
        return np.mean([s37.gru_predict(n, False, F_inst, S.t[sl], rows_pre, 0.0, device) for n in nets], axis=0)
    te_w = S.is_test[S.rec]
    pred = np.zeros(len(S.y))
    pred[te_w] = bag_predict(X_deploy[te_w])
    tree_only = float(S.scorer.per_recording(pred)[S.is_test].mean())
    for r in np.flatnonzero(S.is_test):
        sl = np.flatnonzero(S.rec == r)
        pred[sl] = np.clip(0.5 * np.clip(gru_batch(r), 0.0, CAP_S) + 0.5 * pred[sl], 0.0, CAP_S)
    wb_test = float(S.scorer.per_recording(pred)[S.is_test].mean())
    summary: dict = {"tag": tag, "train_on": which, "n_features": int(X_deploy.shape[1]),
                     "test_mode": bool(args.test), "offline_test_wbmae": wb_test, "offline_test_wbmae_trees_only": tree_only}
    suffix = "  [TEST MODE: 10 trees, not comparable]" if args.test else ""
    say(f"2. regressor bag ({models[0].n_iter_} trees each) trained; offline W-bMAE on the {int(S.is_test.sum())} test "
        f"recordings with the deployed scores, blend: {wb_test:.4f} (trees alone {tree_only:.4f}){suffix}")
    if which == "train":
        other["train_wbmae"] = wb_test
        parity = "n/a"
        plausible = wb_test <= PLAUSIBLE_MAX
        say(f"   check 4 (plausibility): {wb_test:.4f} {'<=' if plausible else '>'} {PLAUSIBLE_MAX:.4f} "
            f"-> {'OK' if plausible else 'LOOK FOR A BUG (a trap for gross errors, not a rejection of the model)'}"
            + ("" if not args.test else "  [test mode]"))
        summary.update(parity_with_so017=parity, plausibility_ok=bool(plausible))
        held = (~fit_rec) & S.is_test
        sp, sf = s_oof[C["pre_pos"]], s_final[C["pre_pos"]]
        say("   check 5 (score spread): logit of the out-of-fold training windows vs the held-out test recordings")
        spread = {}
        for label, m in (("all windows", np.ones(len(S.y), bool)), ("remaining < 90 s", S.y < 90),
                         ("remaining >= 90 s", S.y >= 90)):
            a, b = sp[fit_rec[S.rec] & m], sf[held[S.rec] & m]
            ratio = float(b.std() / a.std())
            spread[label] = dict(oof_mean=float(a.mean()), oof_sd=float(a.std()), held_mean=float(b.mean()),
                                 held_sd=float(b.std()), sd_ratio=ratio)
            flag = "" if SD_RATIO_LOW <= ratio <= SD_RATIO_HIGH else "   <- outside 0.8-1.25: run the grouping comparison"
            say(f"     {label:18s} out-of-fold mean {a.mean():+.2f} sd {a.std():.2f} | held-out mean {b.mean():+.2f} "
                f"sd {b.std():.2f} | sd ratio {ratio:.2f}{flag}")
        summary["score_spread"] = spread
    else:
        ref = other.get("train_wbmae")
        if ref is not None:
            lower = wb_test < ref
            say(f"   check 5 (sanity): in-sample {wb_test:.4f} {'<' if lower else '>='} the train package's out-of-sample "
                f"{ref:.4f} -> {'OK' if lower else 'UNEXPECTED: the test recordings may not be in the training data'}")
            summary["sanity_lower_than_train_package"] = bool(lower)

    # 3. trees
    reg_arrays_l = [so009.export_trees(m) for m in models]
    clf_arrays, clf_nf_arrays = so009.export_trees(clf), so009.export_trees(clf_nf)
    reg_list = [sub.TreeEnsemble(a_) for a_ in reg_arrays_l]
    clf_trees, clf_nf_trees = sub.TreeEnsemble(clf_arrays), sub.TreeEnsemble(clf_nf_arrays)
    r = np.random.default_rng(0)
    idx = r.choice(len(S.y), size=3000, replace=False)
    rows = X_deploy[idx].astype(np.float64)
    rows[r.random(rows.shape) < 0.02] = np.nan
    reg_err = max(float(np.max(np.abs(m.predict(rows) - np.array([t.predict_row(x) for x in rows])))) for m, t in zip(models, reg_list))
    pos = C["pre_pos"][idx]
    rows_c = C["X_inst"][pos].astype(np.float64)
    rows_c[r.random(rows_c.shape) < 0.02] = np.nan
    clf_err = max(float(np.max(np.abs(c_.decision_function(rows_c) - np.array([t.predict_row(x) for x in rows_c]))))
                  for c_, t in ((clf, clf_trees), (clf_nf, clf_nf_trees)))
    ok = reg_err < 1e-9 and clf_err < 1e-9
    say(f"3. numpy trees vs scikit-learn on 3000 rows (2% NaN injected): regressors max |diff| = {reg_err:.2e} s, "
        f"classifiers max |diff| = {clf_err:.2e} -> {'OK' if ok else 'MISMATCH'}")
    summary.update(reg_tree_max_abs_diff=reg_err, clf_tree_max_abs_diff=clf_err)
    if not ok:
        raise SystemExit("exported trees do not reproduce scikit-learn")

    # 4. streaming equivalence on real recordings

    onset = sessions["n2_onset"].to_numpy(dtype=float)
    chosen = list(dict.fromkeys(
        list(np.flatnonzero(S.is_test)[:4]) + list(np.flatnonzero(S.is_train)[:2])
        + [int(np.argmin(onset)), int(np.argmax(onset))]))[: args.check_recordings]
    cpu_states = []
    for n in nets:
        st = {k: v.detach().cpu().float().clone() for k, v in n.state_dict().items()}
        cpu_states.append({"inp.weight": st["inp.0.weight"], "inp.bias": st["inp.0.bias"],
                           **{k: v for k, v in st.items() if k.startswith("gru.")},
                           "head.weight": st["countdown.weight"], "head.bias": st["countdown.bias"]})
    nets_cpu = [sub.GRUStep(s_, hp["hidden"]) for s_ in cpu_states]
    proto = sub.StreamingStack(reg_list, clf_trees, clf_nf_trees, nets_cpu, mu.astype(np.float64), sd_.astype(np.float64))
    starts = np.concatenate([[0], np.cumsum(np.bincount(S.rec, minlength=S.n_rec))])
    pred_stream_all, pred_batch_all = np.zeros(len(S.y)), np.zeros(len(S.y))
    logic_diff = cache_diff = pred_diff = 0.0
    n_windows = n_logic_nan = n_cache_nan = n_cache_off = n_pred_off = 0
    elapsed = t_added = 0.0
    for r_i in chosen:
        sl = slice(int(starts[r_i]), int(starts[r_i + 1]))
        n = sl.stop - sl.start
        w = so009.read_windows(args.data, sessions.iloc[r_i], n)  # float32, as the evaluator delivers
        w64 = w.astype(np.float64)
        zero = np.zeros(n, dtype=int)
        inst_b, inst_e = sub.window_features(w64), sub.window_extra(w64)
        eeg_r, _t, _ = causal_features(zero, S.t[sl], inst_b, base_names)
        blk_r, _, _ = causal_features(zero, S.t[sl], inst_e, extra_names)
        inst_r = np.concatenate([inst_b, inst_e], axis=1)
        logit_r = clip_logit(clf.decision_function(inst_r))
        logit_nf_r = clip_logit(clf_nf.decision_function(inst_r))
        ref = np.concatenate([eeg_r, blk_r, s21.score_context(zero, logit_r), s21.score_context(zero, logit_nf_r)], axis=1)
        cache = X_deploy[sl]
        batch_pred = np.clip(0.5 * np.clip(gru_batch(r_i), 0.0, CAP_S) + 0.5 * bag_predict(cache), 0.0, CAP_S)
        feats_stream, pred_stream = copy.deepcopy(proto), copy.deepcopy(proto)
        feats_stream.reset_state()
        pred_stream.reset_state()
        for i in range(n):
            row = feats_stream.step(w[i])
            for other_row, name in ((ref[i], "logic"), (cache[i], "cache")):
                if (np.isnan(row) != np.isnan(other_row)).any():
                    if name == "logic":
                        n_logic_nan += 1
                    else:
                        n_cache_nan += 1
                    continue
                both = ~np.isnan(row)
                d = float(np.max(np.abs(row[both] - other_row[both]))) if both.any() else 0.0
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
            n_pred_off += abs(p - batch_pred[i]) > 0.5
        pred_batch_all[sl] = batch_pred
        if r_i == chosen[0]:                                    # cost of the classifier + score state alone
            raw_rows = np.concatenate([inst_b, inst_e], axis=1).astype(np.float64).tolist()
            state, state_nf = sub.ScoreState(), sub.ScoreState()
            t0 = time.perf_counter()
            for raw in raw_rows:
                state.step(min(max(clf_trees.predict_row(raw), -sub.LOGIT_CLIP), sub.LOGIT_CLIP))
                state_nf.step(min(max(clf_nf_trees.predict_row(raw), -sub.LOGIT_CLIP), sub.LOGIT_CLIP))
            t_added = (time.perf_counter() - t0) / n
        n_windows += n
    ms = 1000 * elapsed / n_windows
    wb_stream = S.scorer.per_recording(pred_stream_all)[chosen]
    wb_batch = S.scorer.per_recording(pred_batch_all)[chosen]
    score_diff = float(np.max(np.abs(wb_stream - wb_batch)))
    say(f"4. streaming on {len(chosen)} recordings ({n_windows} windows, one at a time):")
    say(f"   A. logic, streamed row vs batch on the same float32 windows: max |feature diff| = {logic_diff:.2e}, "
        f"windows with a different NaN pattern = {n_logic_nan}")
    say(f"   B. rounding, streamed vs offline model on the cached float64 features: max |feature diff| = "
        f"{cache_diff:.2e}; windows with a feature off by more than {FEATURE_TOL:g}: {n_cache_off} of {n_windows}; "
        f"NaN-pattern differences {n_cache_nan}")
    say(f"      max |prediction diff| = {pred_diff:.3f} s; windows off by more than 0.5 s: {n_pred_off}; "
        f"max per-recording |W-bMAE diff| = {score_diff:.4f} s")
    logic_ok, score_ok = logic_diff < FEATURE_TOL and n_logic_nan == 0, score_diff < SCORE_TOL
    say(f"   A {'OK' if logic_ok else 'FAILED'} (feature tolerance {FEATURE_TOL:g}); "
        f"B {'OK' if score_ok else 'FAILED'} (per-recording W-bMAE tolerance {SCORE_TOL} s)")
    proj_min = ms * TEST_WINDOWS_10X / 1000 / 60
    speed_ok = ms <= MS_LIMIT and 1000 * t_added <= MS_ADDED_LIMIT
    say(f"   speed: {ms:.2f} ms per window in total; classifier + score state alone {1000 * t_added:.2f} ms; "
        f"ten times the test set (~{TEST_WINDOWS_10X:,} windows) would take {proj_min:.1f} min of the 60 min budget "
        f"-> check 6 {'PASS' if speed_ok else 'FAIL'} (limits {MS_LIMIT:g} ms total, {MS_ADDED_LIMIT:g} ms added)")
    a, b = copy.deepcopy(proto), copy.deepcopy(proto)
    nw = int(min(24, starts[chosen[0] + 1] - starts[chosen[0]]))
    half = nw // 2
    w = so009.read_windows(args.data, sessions.iloc[chosen[0]], nw)
    first = [float(a.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(nw)]
    a.reset_state()
    again = [float(a.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(nw)]
    other_copy = [float(b.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(nw)]
    contract_ok = first == again == other_copy
    say(f"   deepcopy + reset_state contract ({nw} windows, three runs identical; reset clears the score state): "
        f"{'OK' if contract_ok else 'FAILED'}")
    noisy = w.copy()
    noisy[half:] = np.random.default_rng(3).normal(0, 50, noisy[half:].shape).astype(np.float32)
    c = copy.deepcopy(proto)
    c.reset_state()
    changed = [float(c.predict(torch.from_numpy(noisy[i:i + 1]))[0]) for i in range(nw)]
    causal_ok = changed[:half] == first[:half]
    say(f"   no look-ahead (windows {half}-{nw - 1} replaced by noise; predictions 0-{half - 1} unchanged): "
        f"{'OK' if causal_ok else 'FAILED'}")
    summary.update(stream_logic_max_abs_diff=logic_diff, stream_cache_max_abs_diff=cache_diff,
                   windows_checked=n_windows, windows_cache_feature_off=int(n_cache_off),
                   windows_pred_off=int(n_pred_off), stream_prediction_max_abs_diff=pred_diff,
                   max_recording_wbmae_diff=score_diff, ms_per_window=ms, ms_added=1000 * t_added,
                   projected_min_10x=proj_min, check6_pass=bool(speed_ok), contract_ok=bool(contract_ok),
                   causal_ok=bool(causal_ok), equivalence_recordings=[int(c_) for c_ in chosen])
    if not (logic_ok and score_ok and contract_ok and causal_ok):
        raise SystemExit("streaming equivalence/contract failed; not packaging")

    # 5. package
    out.mkdir(parents=True, exist_ok=True)
    torch.save(cpu_states, out / "gru.pt")
    np.savez_compressed(out / "scaler.npz", mu=mu.astype(np.float64), sd=sd_.astype(np.float64))
    np.savez_compressed(out / "trees.npz", **{f"reg{i}_{k}": v for i, a_ in enumerate(reg_arrays_l) for k, v in a_.items()},
                        **{f"clfn2_{k}": v for k, v in clf_arrays.items()}, **{f"clfnf_{k}": v for k, v in clf_nf_arrays.items()})
    (out / "config.json").write_text(json.dumps(dict(
        feature_set="stack: 0.5 mean of GRUs (53 inst, no time) + 0.5 near/far-scored tree bag (237 columns, no time), start-cut augmented", n_inst=sub.N_INST,
        hidden=hp["hidden"], networks=len(cpu_states), train_on=which, n_features=int(X_deploy.shape[1]), n_regressors=len(reg_list),
        n_reg_trees=len(reg_arrays_l[0]["roots"]), n_clf_trees=len(clf_arrays["roots"]), n_clf_nf_trees=len(clf_nf_arrays["roots"]), inner_grouping="sleeper",
        seed=seed), indent=2))
    shutil.copy2(Path(sub.__file__), out / "submission.py")
    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("submission.py", "trees.npz", "gru.pt", "scaler.npz", "config.json"):
            zf.write(out / name, arcname=name)
    say(f"5. packaged {zip_path} ({zip_path.stat().st_size / 1024:.0f} KB): submission.py, trees.npz, gru.pt, scaler.npz, config.json "
        "at the ZIP root")
    summary.update(zip=str(zip_path), zip_kb=round(zip_path.stat().st_size / 1024, 1))
    say(f"   replay it with the competition's own evaluator (expected W-bMAE = the offline value above, {wb_test:.4f}):")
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
    parser.add_argument("--results", type=Path, default=WORKSPACE / "experiments" / "results" / "SO-046")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--ignore-busy", action="store_true")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check (a few minutes): 10 trees on every 8th window, 2 equivalence recordings; "
                        "output in C:\\bch\\tests\\SO-046, uncommitted allowed")
    args = parser.parse_args()
    hp = dict(s29.HP)
    hp.update(seeds=tuple(1000 * i for i in range(12)))
    if args.test:
        hp.update(epochs=2, hidden=32, seeds=(0, 1000))
        args.device = "cpu" if args.device == "auto" else args.device
        args.check_recordings = 2
        args.allow_uncommitted = True
        args.results = TEST_ROOT / "SO-046"
        ab.FAST.update(step=8, iter_cap=10)
        print(f"TEST MODE: output goes to {args.results}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.results.mkdir(parents=True, exist_ok=True)
    if not args.post.exists():
        raise SystemExit(f"{args.post} not found: run `python scripts\\so021_extract_postonset.py` first")
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    S = ab.load_setup(args.data, args.features)
    sessions = S.sessions
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t), \
        "extra-feature cache does not match the windows (rebuild with so016_extract_features.py --force)"
    extra_names = [str(x) for x in e["names"]]
    base_names = list(S.base_names)
    X_blk, _, _ = causal_features(S.rec, S.t, e["feat"], extra_names)
    X_ctrl = np.concatenate([S.X_eeg, X_blk], axis=1)      # no elapsed-time columns
    assert X_ctrl.shape[1] == 225, X_ctrl.shape
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(x) for x in z["names"]] == base_names and [str(x) for x in z["names_extra"]] == extra_names
    assert set(np.unique(P["rec"])) == set(range(S.n_rec)), "post-onset cache does not cover every recording"
    C = s21.build_combined(S, extra_names, e["feat"], P)
    device = s29.pick_device(args.device, args.ignore_busy, say)
    is_post = C["is_post"]
    tgt = dict(y=np.where(is_post, 0.0, C["y"]).astype(np.float32),
               wl=np.where(is_post, 0.0, C["w"] / S.w.mean()).astype(np.float32),
               lab=C["lab"].astype(np.float32), cw=C["cw"].astype(np.float32))
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(C["rec"])) + 1, [len(C["rec"])]])
    tgt_d = {k: torch.tensor(v, device=device) for k, v in tgt.items()}
    seqs_d = {r: torch.tensor(np.arange(bounds[r], bounds[r + 1]), device=device) for r in range(S.n_rec)}
    say(f"SO-046  streaming package of SO-044's stack (twelve cut-trained GRUs + near/far-scored tree bag): {S.n_rec} recordings, {len(S.y)} pre-onset "
        f"windows + {len(P['rec'])} post-onset windows (classifier training only), 237 columns (trees), 53 (GRUs)")

    other: dict = {"extra_feat": e["feat"], "NF": s25.nearfar_inputs(C)}
    summaries = {}
    other["train_wbmae"] = 43.4547   # SO-045 `train` (6 GRUs) offline test W-bMAE: the sanity reference; only `all` is built here
    for which in ("all",):
        summaries[which] = build_package(which, S, C, X_ctrl, sessions, args, base_names, extra_names, say, other, tgt_d, seqs_d, device, hp)
    say("\nSummary of the record's checks (6 = speed, measured here; 7 = the Benchopt replay, run by the user)")
    for which, s in summaries.items():
        say(f"  {which:5s} offline test W-bMAE {s['offline_test_wbmae']:.4f}  trees max diff "
            f"{max(s['reg_tree_max_abs_diff'], s['clf_tree_max_abs_diff']):.1e}  "
            f"{s['ms_per_window']:.2f} ms per window ({s['ms_added']:.2f} ms added)  "
            f"check 6 {'PASS' if s['check6_pass'] else 'FAIL'}")

    (args.results / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.results, extra={"features": args.features, "extra": args.extra, "post": args.post})
    say(f"outputs: {args.results}")


if __name__ == "__main__":
    main()
