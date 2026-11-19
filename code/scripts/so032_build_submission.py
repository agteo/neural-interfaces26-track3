"""SO-032: package the SO-029/SO-030 model (causal GRU + phase table) as a streaming Codabench submission.

Builds two packages with the same code, one after the other:

    train   the 500 public `train` recordings; its offline score on the 40 public test recordings is out-of-sample
            as far as the networks go (context only: the test set is noisy; the table's out-of-fold predictions
            come from SO-030's cross-validation, whose networks did see the test recordings in other folds)
    all     all 540 recordings; the sealed candidate (its offline test score is in-sample)

Steps (the record SO-032 has the rule; the script stops if a check fails):

  1. z-score statistics = the training recordings' pre-onset rows (as ``so029_gru_stream.scale``);
  2. three networks (seeds 33, 1033, 2033 = SO-029's repeat-1 seeds) trained on the training recordings with SO-029's
     settings, pre- and post-onset streams, both heads (the N2 head is a training signal only and is not shipped);
  3. the table: fitted (SO-027's cells, weighted median) on SO-030's out-of-fold GRU predictions of the
     training recordings, three repeats pooled, protocol U plus eligible protocol S (minimum cell 3 x 40);
  4. streaming equivalence on real recordings, one window at a time: the streamed network average and tabled
     prediction against the batch network on the cached features; per-recording W-bMAE; deepcopy + reset_state;
     no look-ahead; speed;
  5. write submission.py (a copy of ``so032_submission.py``), gru.pt, scaler.npz, table.json, config.json, ZIP.

Usage, from 2026-competition (GPU used for training if idle, else CPU):
    python scripts/run.py so032 --test      # scratch output, never a result
    python scripts/run.py so032             # both packages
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so009_build_submission as so009  # noqa: E402
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so026_phase as s26  # noqa: E402
import so027_phase_table as t27  # noqa: E402
import so029_gru_stream as s29  # noqa: E402
import so032_submission as sub  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, default_data_dir  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

WORKSPACE = so009.WORKSPACE
TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"
SO030_OOF = WORKSPACE / "experiments" / "results" / "SO-030" / "oof_predictions.npz"
TEST_WINDOWS_10X = 58_700
FEATURE_TOL = 1e-3
PRED_TOL = 0.5                 # streamed vs batch network prediction, seconds (float32 recurrence + rounding of features)
SCORE_TOL = 0.1                # per-recording W-bMAE, streamed vs batch (s)
MS_LIMIT = 10.0
MIN_CELL_POOLED = 3 * 40


def fit_table(S, C, oof_npz, fit_rec, ph):
    """SO-027's table on the out-of-fold GRU predictions of the fit recordings (3 repeats pooled)."""
    elig = S.eligible[S.rec]
    keep = fit_rec[S.rec]
    cells, ys, ws = [], [], []
    for r in (1, 2, 3):
        for p in "US":
            pred = np.clip(oof_npz[f"{p}_gru_r{r}"].astype(np.float64), 0.0, CAP_S)
            m = keep & (elig if p == "S" else np.ones_like(keep))
            cells.append(t27.cells(pred[m], ph[m]))
            ys.append(S.y[m])
            ws.append(S.scorer.coef[m])
    old = t27.MIN_CELL
    t27.MIN_CELL = MIN_CELL_POOLED
    try:
        tab = t27.fit_table(np.concatenate(cells), np.concatenate(ys), np.concatenate(ws))
    finally:
        t27.MIN_CELL = old
    return tab


def build_package(which, S, C, tgt_d, seqs_d, device, hp, sessions, args, say, other) -> dict:
    tag = f"SO-032-gru-table-{which}"
    out = WORKSPACE / "submissions" / tag if not args.test else args.results / "package" / tag
    fit_rec = S.is_train if which == "train" else np.ones(S.n_rec, bool)
    say(f"\n=== {tag}: trained on {int(fit_rec.sum())} recordings ===")
    started = time.time()
    tr_c = fit_rec[C["rec"]]

    # 1. scaler (the same computation as s29.scale, returned explicitly)
    ref = C["X_inst"][tr_c & ~C["is_post"]]
    with np.errstate(all="ignore"):
        mu, sd = np.nanmean(ref, axis=0), np.nanstd(ref, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Z = s29.scale(C, tr_c)
    assert np.allclose(Z, np.clip(np.nan_to_num((C["X_inst"] - mu) / sd, nan=0.0), -8.0, 8.0))
    F = torch.tensor(s29.features(C, Z), device=device)

    # 2. networks
    nets = []
    for off in hp["seeds"]:
        nets.append(s29.train_net(F, tgt_d, seqs_d, np.flatnonzero(fit_rec), args.seed + off, hp, device))
        say(f"2. network seed {args.seed + off} trained ({time.time() - started:.0f} s)")

    # 3. table
    ph = s26.phase_of(S.t)[:, 0].astype(float)
    oof = np.load(SO030_OOF)
    assert np.array_equal(oof["rec"], S.rec)
    table = fit_table(S, C, oof, fit_rec, ph)
    say(f"3. table: {len(table)} cells (minimum {MIN_CELL_POOLED} observations), fitted on {int(fit_rec.sum())} "
        "recordings' out-of-fold predictions (3 repeats, U + eligible S)")

    def offline(rows_sel):
        """Batch prediction of the average network + table for every pre-onset row of the selected recordings."""
        pred = np.zeros(len(S.y))
        for r in rows_sel:
            idx = np.flatnonzero(S.rec == r)
            rows = torch.tensor(C["pre_pos"][idx], device=device)
            avg = np.mean([s29.predict(n, F, rows, device) for n in nets], axis=0)
            avg = np.clip(avg, 0.0, CAP_S)
            cell = t27.cells(avg, ph[idx])
            pred[idx] = t27.apply_table(table, avg, cell)
        return pred

    test_recs = np.flatnonzero(S.is_test)
    pb = offline(test_recs)
    wb_test = float(S.scorer.per_recording(pb)[S.is_test].mean())
    summary: dict = {"tag": tag, "train_on": which, "test_mode": bool(args.test), "offline_test_wbmae": wb_test,
                     "n_table_cells": len(table)}
    say(f"   offline W-bMAE on the {int(S.is_test.sum())} test recordings (network + table): {wb_test:.4f}"
        + ("  [TEST MODE: tiny networks, not comparable]" if args.test else ""))
    if which == "train":
        other["train_wbmae"] = wb_test
    else:
        ref_w = other.get("train_wbmae")
        if ref_w is not None:
            lower = wb_test < ref_w
            say(f"   sanity: in-sample {wb_test:.4f} {'<' if lower else '>='} the train package's {ref_w:.4f} -> "
                f"{'OK' if lower else 'UNEXPECTED'}")

    # export weights
    cpu_states = []
    for n in nets:
        sd_ = {k: v.detach().cpu().float().clone() for k, v in n.state_dict().items()}
        cpu_states.append({"inp.weight": sd_["inp.0.weight"], "inp.bias": sd_["inp.0.bias"],
                           **{k: v for k, v in sd_.items() if k.startswith("gru.")},
                           "head.weight": sd_["countdown.weight"], "head.bias": sd_["countdown.bias"]})

    # 4. streaming equivalence on real recordings
    nets_cpu = [sub.GRUStep(s_, hp["hidden"]) for s_ in cpu_states]
    proto = sub.StreamingGRU(nets_cpu, mu.astype(np.float64), sd.astype(np.float64),
                             {int(k): float(v[0]) for k, v in table.items()})
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    chosen = list(dict.fromkeys(
        list(np.flatnonzero(S.is_test)[:4]) + list(np.flatnonzero(S.is_train)[:2])
        + [int(np.argmin(onset)), int(np.argmax(onset))]))[: args.check_recordings]
    starts = np.concatenate([[0], np.cumsum(np.bincount(S.rec, minlength=S.n_rec))])
    batch_all, stream_all = np.zeros(len(S.y)), np.zeros(len(S.y))
    batch_ref = offline(chosen)
    feat_diff = pred_diff = 0.0
    n_windows = n_off = 0
    elapsed = 0.0
    for r_i in chosen:
        sl = slice(int(starts[r_i]), int(starts[r_i + 1]))
        n = sl.stop - sl.start
        w = so009.read_windows(args.data, sessions.iloc[r_i], n)  # float32, as the evaluator delivers
        st = copy.deepcopy(proto)
        st.reset_state()
        inst = np.concatenate([sub.window_features(w.astype(np.float64)), sub.window_extra(w.astype(np.float64))], axis=1)
        cache = C["X_inst"][C["pre_pos"][sl]]
        both = ~np.isnan(inst) & ~np.isnan(cache)
        feat_diff = max(feat_diff, float(np.max(np.abs(inst[both] - cache[both]))))
        for i in range(n):
            t0 = time.perf_counter()
            p = float(st.predict(torch.from_numpy(w[i:i + 1]))[0])
            elapsed += time.perf_counter() - t0
            stream_all[sl.start + i] = p
            d = abs(p - batch_ref[sl.start + i])
            pred_diff = max(pred_diff, d)
            n_off += d > 5.0
        n_windows += n
    ms = 1000 * elapsed / n_windows
    wb_s = S.scorer.per_recording(stream_all)[chosen]
    wb_b = S.scorer.per_recording(batch_ref)[chosen]
    score_diff = float(np.max(np.abs(wb_s - wb_b)))
    say(f"4. streaming on {len(chosen)} recordings ({n_windows} windows, one at a time):")
    say(f"   features, streamed (float32 windows) vs cached: max |diff| = {feat_diff:.2e}")
    say(f"   prediction, streamed vs batch network + table: max |diff| = {pred_diff:.3f} s (a table cell flip can move "
        f"a window by a whole step); windows off by more than 5 s: {n_off} of {n_windows}; per-recording W-bMAE max "
        f"|diff| = {score_diff:.4f} s (tolerance {SCORE_TOL})")
    score_ok = score_diff < SCORE_TOL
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
    summary.update(feature_max_abs_diff=feat_diff, stream_prediction_max_abs_diff=pred_diff,
                   windows_checked=n_windows, windows_pred_off_5s=int(n_off), max_recording_wbmae_diff=score_diff,
                   ms_per_window=ms, projected_min_10x=ms * TEST_WINDOWS_10X / 1000 / 60,
                   check_speed_pass=bool(speed_ok), contract_ok=bool(contract_ok), causal_ok=bool(causal_ok),
                   equivalence_recordings=[int(c_) for c_ in chosen])
    if not (score_ok and contract_ok and causal_ok):
        raise SystemExit("streaming equivalence/contract failed; not packaging")

    # 5. package
    out.mkdir(parents=True, exist_ok=True)
    torch.save(cpu_states, out / "gru.pt")
    np.savez_compressed(out / "scaler.npz", mu=mu.astype(np.float64), sd=sd.astype(np.float64))
    (out / "table.json").write_text(json.dumps({str(k): v[0] for k, v in table.items()}))
    (out / "config.json").write_text(json.dumps(dict(
        model="causal GRU + phase table", train_on=which, n_inst=sub.N_INST, hidden=hp["hidden"],
        networks=len(cpu_states), n_table_cells=len(table), seed=args.seed), indent=2))
    shutil.copy2(Path(sub.__file__), out / "submission.py")
    zip_path = out.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("submission.py", "gru.pt", "scaler.npz", "table.json", "config.json"):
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
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--ignore-busy", action="store_true")
    parser.add_argument("--results", type=Path, default=WORKSPACE / "experiments" / "results" / "SO-032")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: networks of 2 epochs and 32 units, 2 equivalence recordings, CPU; "
                        "output in C:\\bch\\tests\\SO-032, uncommitted allowed")
    args = parser.parse_args()
    hp = dict(s29.HP)
    if args.test:
        hp.update(epochs=2, hidden=32, seeds=(0, 1000))
        args.check_recordings = 2
        args.allow_uncommitted = True
        args.results = TEST_ROOT / "SO-032"
        args.device = "cpu" if args.device == "auto" else args.device
        print(f"TEST MODE: output goes to {args.results}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.results.mkdir(parents=True, exist_ok=True)
    if not args.post.exists() or not SO030_OOF.exists():
        raise SystemExit("needs the post-onset cache (so021_extract_postonset.py) and SO-030's out-of-fold predictions")
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t)
    extra_names = [str(x) for x in e["names"]]
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(x) for x in z["names"]] == list(S.base_names) and [str(x) for x in z["names_extra"]] == extra_names
    C = s21.build_combined(S, extra_names, e["feat"], P)
    device = s29.pick_device(args.device, args.ignore_busy, say)
    is_post = C["is_post"]
    tgt = dict(y=np.where(is_post, 0.0, C["y"]).astype(np.float32),
               wl=np.where(is_post, 0.0, C["w"] / S.w.mean()).astype(np.float32),
               lab=C["lab"].astype(np.float32), cw=C["cw"].astype(np.float32))
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(C["rec"])) + 1, [len(C["rec"])]])
    seqs = {r: np.arange(bounds[r], bounds[r + 1]) for r in range(S.n_rec)}
    tgt_d = {k: torch.tensor(v, device=device) for k, v in tgt.items()}
    seqs_d = {r: torch.tensor(a, device=device) for r, a in seqs.items()}
    say(f"SO-032  streaming package of the GRU + phase table: {S.n_rec} recordings, {len(S.y)} pre-onset windows, "
        f"{int(is_post.sum())} post-onset windows (training only), {len(hp['seeds'])} networks of {hp['hidden']} units")

    other: dict = {}
    summaries = {}
    for which in ("train", "all"):
        summaries[which] = build_package(which, S, C, tgt_d, seqs_d, device, hp, S.sessions, args, say, other)
    say("\nSummary (speed check measured here; the Benchopt replay is run by the user)")
    for which, s in summaries.items():
        say(f"  {which:5s} offline test W-bMAE {s['offline_test_wbmae']:.4f}  {s['ms_per_window']:.2f} ms per window  "
            f"speed {'PASS' if s['check_speed_pass'] else 'FAIL'}  max recording W-bMAE diff "
            f"{s['max_recording_wbmae_diff']:.4f}")
    (args.results / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.results, extra={"features": args.features, "extra": args.extra, "post": args.post})
    say(f"outputs: {args.results}")


if __name__ == "__main__":
    main()
