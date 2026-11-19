"""SO-036: start-cut cross-validation of the near/far scorer on top of SO-034's cut-augmented, time-free trees.

SO-035 (SO-034's `aug_nt`, no time columns, trained on uncut + 2 randomly start-cut copies) scored 40.48 sealed. Here the
SO-033 ingredient that has no start-cut evidence yet, the near/far classifier's six score columns (SO-025 / SO-026) and the
3-seed bag (SO-028), is added under the same augmentation and the same cut validation (held-out streams cut by D in {0, 180, 360} s).
No phase column and no table (audit risk, grid unverified under the cut).

    ref        SO-034 `aug_nt` (231 columns), reproduced as a check
    aug_nf     ref + six near/far score columns (237 columns), one seed
    aug_nfbag  mean of 3 seeds of aug_nf (SO-028's bag)

    python scripts/run.py so036 --test     # tiny settings, scratch output, never a result
    python scripts/run.py so036            # repeat 1, 5 folds, protocols U and S
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so024_build_submission as b24  # noqa: E402
import so025_state_scores as s25  # noqa: E402
import so034_startcut as s34  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, WIN_S, default_data_dir, window_weights  # noqa: E402
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

REF, NF1, BAG = "ref", "aug_nf", "aug_nfbag"
VARIANTS = [REF, NF1, BAG]
EVAL_D = s34.EVAL_D
N_AUG, D_MAX_AUG = s34.N_AUG, s34.D_MAX_AUG
BAG_SEEDS = (0, 1000, 2000)      # offsets added to seed + rep, as SO-028's 33 / 1033 / 2033
GROUP_TOL = 0.3                  # rule check 3: a group may be at most this much worse than ref
RES = s34.RES


def cut_matrix(S, extra_feat, extra_names, s_n2, s_nf, D_r):
    """Features of every stream with its first D_r[rec] s not delivered: 225 + 6 (N2 score) + 6 (near/far score) columns, no time."""
    kept = S.t > D_r[S.rec] + 1e-9
    rec_k = S.rec[kept]
    t_cut = S.t[kept] - D_r[rec_k]
    eeg, _, _ = causal_features(rec_k, t_cut, S.feat[kept], S.base_names)
    blk, _, _ = causal_features(rec_k, t_cut, extra_feat[kept], extra_names)
    ctx_n2 = s21.score_context(rec_k, s_n2[kept])
    ctx_nf = s21.score_context(rec_k, s_nf[kept])
    return kept, np.concatenate([eeg, blk, ctx_n2, ctx_nf], axis=1)


def fold_scores(S, C, NF, extra_feat, extra_names, fold, k, proto, rep, seed, n_inner) -> dict:
    te_rec = fold == k
    tr_rec = ~te_rec
    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])  # as SO-021 / SO-023 / SO-034
    inner = s21.inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    tr_c, te_c = tr_rec[C["rec"]], te_rec[C["rec"]]
    s = {}
    for name, (fn, usable) in s25.scorers(C, None, NF, [s25.NEARFAR], seed + rep).items():
        v = np.zeros(len(C["rec"]))
        for j in range(n_inner):
            in_j = (inner == j)[C["rec"]]
            if in_j.any():
                v[in_j] = fn(np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j))
        v[te_c] = fn(np.flatnonzero(tr_c & usable), np.flatnonzero(te_c))
        s[name] = v[C["pre_pos"]]

    onset = S.sessions["n2_onset"].to_numpy(float)
    aug_rng = np.random.default_rng([seed, 34, rep, "US".index(proto), k])  # the SO-034 draws
    copies = [np.zeros(S.n_rec)]
    for _ in range(N_AUG):
        d = aug_rng.integers(0, D_MAX_AUG // int(WIN_S) + 1, S.n_rec) * WIN_S
        copies.append(np.where(d < onset - 2 * WIN_S, d, 0.0))
    tr_pre = tr_rec[S.rec]
    parts = []
    for D_r in copies:
        kept, X = cut_matrix(S, extra_feat, extra_names, s["n2"], s["nearfar"], D_r)
        coef = window_weights(S.rec[kept], S.y[kept], S.n_rec)
        keep_tr = tr_pre[kept]
        parts.append((X[keep_tr], S.y[kept][keep_tr], coef[keep_tr]))
    Xtr = np.concatenate([p[0] for p in parts])
    ytr = np.concatenate([p[1] for p in parts])
    wtr = np.concatenate([p[2] for p in parts])
    n_ref = 231
    ref_cols = list(range(n_ref))
    mask = np.ones(len(ytr), bool)
    models = {REF: [(b24.fit_regressor(Xtr[:, ref_cols], ytr, wtr, mask, seed + rep), ref_cols)]}
    all_cols = list(range(Xtr.shape[1]))
    models[BAG] = [(b24.fit_regressor(Xtr, ytr, wtr, mask, seed + rep + off), all_cols) for off in BAG_SEEDS]
    models[NF1] = models[BAG][:1]                     # the first bag member is the single-seed model
    out = {}
    te_pre = te_rec[S.rec]
    for D in EVAL_D:
        kept, X = cut_matrix(S, extra_feat, extra_names, s["n2"], s["nearfar"], np.full(S.n_rec, float(D)))
        coef = window_weights(S.rec[kept], S.y[kept], S.n_rec)
        sel = te_pre[kept]
        rec_k = S.rec[kept][sel]
        n_win = np.bincount(rec_k, minlength=S.n_rec)
        for v, members in models.items():
            pred = np.clip(np.mean([m.predict(X[sel][:, cols]) for m, cols in members], axis=0), 0.0, CAP_S)
            per = np.bincount(rec_k, weights=coef[sel] * np.abs(pred - S.y[kept][sel]), minlength=S.n_rec)
            per = np.where(n_win > 0, per, np.nan)
            out[f"{v}|{D}"] = per[te_rec]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=RES / "SO-036")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        ab.FAST.update(step=8, iter_cap=10)
        args.folds, args.inner, args.boot = 2, 2, 100
        args.out, args.allow_uncommitted = ab.TEST_ROOT / "SO-036", True
        print(f"TEST MODE: output goes to {args.out}; not a result.", flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def say(t: str = "") -> None:
        lines.append(t)
        print(t, flush=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t)
    extra_names = [str(x) for x in e["names"]]
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(x) for x in z["names"]] == list(S.base_names) and [str(x) for x in z["names_extra"]] == extra_names
    C = s21.build_combined(S, extra_names, e["feat"], P)
    NF = s25.nearfar_inputs(C)

    # layout check: the first 231 columns at D = 0 equal SO-034's time-free layout
    s_demo = np.random.default_rng(0).normal(size=len(S.y))
    kept, X0 = cut_matrix(S, e["feat"], extra_names, s_demo, s_demo, np.zeros(S.n_rec))
    n_eeg = S.X_eeg.shape[1]
    _, X034, _ = s34.cut_matrix(S, e["feat"], extra_names, s_demo, np.zeros(S.n_rec))
    ref034 = np.delete(X034, [n_eeg, n_eeg + 1], axis=1)
    assert kept.all() and np.array_equal(np.nan_to_num(X0[:, :231], nan=-9e9), np.nan_to_num(ref034, nan=-9e9)), \
        "first 231 columns differ from SO-034's time-free layout"
    say(f"SO-036  start-cut CV of the near/far scorer: {S.n_rec} recordings, {len(S.y)} windows; first 231 columns equal SO-034's aug_nt layout -> OK")

    h = hashlib.blake2b(digest_size=8)
    h.update(s21.resume_key(S, C, args.folds, args.seed, args.inner).encode())
    h.update(repr((VARIANTS, EVAL_D, N_AUG, D_MAX_AUG, BAG_SEEDS, ab.FAST["step"], ab.FAST["iter_cap"])).encode())
    cache = ab.RESUME_ROOT / ("so036_" + h.hexdigest())
    cache.mkdir(parents=True, exist_ok=True)
    say(f"resume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds saved (re-run after a freeze)")

    res = {f"{v}|{D}": {p: np.full(S.n_rec, np.nan) for p in "US"} for v in VARIANTS for D in EVAL_D}
    t0 = time.time()
    for rep, fold_sets in fold_stream(S, 1, args.folds, args.seed):
        for proto in "US":
            fold = fold_sets[proto]
            for k in range(args.folds):
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                te = fold == k
                if path.exists():
                    with np.load(path) as zf:
                        part = {key: zf[key] for key in zf.files}
                else:
                    part = fold_scores(S, C, NF, e["feat"], extra_names, fold, k, proto, rep, args.seed, args.inner)
                    np.savez(path, **part)
                for key, v in part.items():
                    res[key][proto][te] = v
                say(f"  protocol {proto} fold {k + 1}/{args.folds} ({time.time() - t0:.0f} s)")

    def macro(key, sel=None):
        sel = np.ones(S.n_rec, bool) if sel is None else sel
        u = float(np.nanmean(res[key]["U"][sel]))
        s_ = float(np.nanmean(res[key]["S"][S.eligible & sel]))
        return u, s_, (u + s_) / 2

    summary: dict = {"absolute": {}, "gain": {}}
    say("\nW-bMAE (s), repeat 1, held-out streams cut by D (unseen / seen / macro)")
    for D in EVAL_D:
        say(f"  D = {D} s")
        for v in VARIANTS:
            u, s_, m = macro(f"{v}|{D}")
            summary["absolute"][f"{v}|{D}"] = dict(unseen=u, seen=s_, macro=m)
            say(f"    {v:10s} {u:7.2f} {s_:7.2f} {m:7.2f}")

    if not args.test:    # reproduction of SO-034's aug_nt (same folds, draws, seeds)
        old = json.loads((RES / "SO-034" / "summary.json").read_text())["absolute"]
        worst = max(abs(summary["absolute"][f"{REF}|{D}"]["macro"] - old[f"aug_nt|{D}"]["macro"]) for D in EVAL_D)
        say(f"\nREPRODUCTION of SO-034 `aug_nt` macro at D = 0/180/360: max |diff| = {worst:.2e} s -> "
            f"{'OK' if worst < 1e-6 else 'MISMATCH (look for a change of draws or settings)'}")
        summary["reproduction_max_abs_diff"] = worst

    boot = ab.make_boot(S, args.boot, args.seed)
    say("\nGain over ref (s; positive = better), 95% sleeper-level bootstrap interval")
    for D in EVAL_D:
        for v in VARIANTS[1:]:
            d = {p: np.nan_to_num(res[f"{REF}|{D}"][p] - res[f"{v}|{D}"][p]) for p in "US"}
            g = boot(d["U"], d["S"])
            gm = g["macro"]
            summary["gain"][f"{v}|{D}"] = dict(macro=macro(f"{REF}|{D}")[2] - macro(f"{v}|{D}")[2], ci=[float(x) for x in gm["ci"]],
                                              unseen=[float(x) for x in g["unseen"]["ci"]], seen=[float(x) for x in g["seen"]["ci"]])
            say(f"  D = {D:3d} {v:10s} macro {macro(f'{REF}|{D}')[2] - macro(f'{v}|{D}')[2]:+.2f} "
                f"[{gm['ci'][0]:+.2f}, {gm['ci'][1]:+.2f}]  unseen [{g['unseen']['ci'][0]:+.2f}, {g['unseen']['ci'][1]:+.2f}]  "
                f"seen [{g['seen']['ci'][0]:+.2f}, {g['seen']['ci'][1]:+.2f}]")

    say("\nDecision rule (SO-036 record)")
    verdict = {}
    for v in VARIANTS[1:]:
        gain = {D: macro(f"{REF}|{D}")[2] - macro(f"{v}|{D}")[2] for D in EVAL_D}
        lo = {D: summary["gain"][f"{v}|{D}"]["ci"][0] for D in EVAL_D}
        c1 = all(gain[D] >= 0.5 and lo[D] > 0 for D in (180, 360))
        c2 = gain[0] >= -0.3
        c3 = all(macro(f"{v}|{D}")[i] <= macro(f"{REF}|{D}")[i] + GROUP_TOL for D in EVAL_D for i in (0, 1))
        verdict[v] = bool(c1 and c2 and c3)
        say(f"  {v}: 1 gain >= 0.5 with lower end > 0 at D = 180 and 360: {'PASS' if c1 else 'FAIL'}; "
            f"2 D = 0 loss <= 0.3: {'PASS' if c2 else 'FAIL'}; 3 neither group worse than ref by more than {GROUP_TOL} at any D: {'PASS' if c3 else 'FAIL'}")
    summary["rule"] = verdict
    say("  -> " + ("CANDIDATE: " + ", ".join(v for v, ok in verdict.items() if ok) if any(verdict.values())
                   else "no variant passes: SO-035's construction (ref) stays"))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post, "seed": args.seed})
    print(f"outputs: {args.out}")
    if args.test:
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
