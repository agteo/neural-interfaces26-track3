"""SO-042: start-cut CV of the time-free trees with more cut copies and a wider cut range.

SO-035 / SO-038's trees train on the uncut streams + 2 randomly start-cut copies (D uniform 0-600 s, 5 s steps; only if D < onset - 10 s), without the time columns
(SO-034 `aug_nt`). Variants here, everything else identical (same folds, same draws for the first copies):

    n4        4 cut copies, D up to 600 s
    n4w900    4 cut copies, D up to 900 s (the real cut is unknown)

Reference for every gain: SO-034 `aug_nt` (2 copies, D up to 600 s), read per recording from SO-034's resume cache (reproduced exactly by SO-036, SO-037, SO-039, SO-040, SO-041).
Held-out streams are cut by D in {0, 180, 360} s as in SO-042. Rule in experiments/configs/SO-042.md.

    python scripts/run.py so042 --test
    python scripts/run.py so042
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
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, REPO, WIN_S, default_data_dir, window_weights  # noqa: E402
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

CONFIGS = {"n4": (4, 600), "n4w900": (4, 900)}   # (cut copies, largest cut in s)
REF = "ref"
VARIANTS = [REF] + list(CONFIGS)
EVAL_D = [0, 180, 360]
N_AUG = 2
D_MAX_AUG = 600
RES = REPO.parent / "experiments" / "results"


def cut_matrix(S, extra_feat, extra_names, s_pre, D_r):
    """Features of every stream with its first D_r[rec] seconds not delivered. Returns (kept mask, X (233 cols), t_cut)."""
    kept = S.t > D_r[S.rec] + 1e-9
    rec_k = S.rec[kept]
    t_cut = S.t[kept] - D_r[rec_k]
    eeg, time_mat, _ = causal_features(rec_k, t_cut, S.feat[kept], S.base_names)
    blk, _, _ = causal_features(rec_k, t_cut, extra_feat[kept], extra_names)
    ctx = s21.score_context(rec_k, s_pre[kept])
    return kept, np.concatenate([eeg, time_mat, blk, ctx], axis=1), t_cut


def fold_scores(S, C, extra_feat, extra_names, fold, k, proto, rep, seed, n_inner, n_eeg, say=None) -> dict:
    te_rec = fold == k
    tr_rec = ~te_rec
    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])  # as SO-021 / SO-023
    inner = s21.inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    tr_c, te_c = tr_rec[C["rec"]], te_rec[C["rec"]]
    fn, usable = s25.scorers(C, None, None, [], seed + rep)["n2"]
    s = np.zeros(len(C["rec"]))
    for j in range(n_inner):
        in_j = (inner == j)[C["rec"]]
        if in_j.any():
            s[in_j] = fn(np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j))
    s[te_c] = fn(np.flatnonzero(tr_c & usable), np.flatnonzero(te_c))
    s_pre = s[C["pre_pos"]]

    onset = S.sessions["n2_onset"].to_numpy(float)
    tr_pre = tr_rec[S.rec]
    keep_cols = [c for c in range(233) if c not in (n_eeg, n_eeg + 1)]
    stack_cache: dict = {}

    def stack_of(key, D_r):
        if key not in stack_cache:
            kept, X, _ = cut_matrix(S, extra_feat, extra_names, s_pre, D_r)
            coef = window_weights(S.rec[kept], S.y[kept], S.n_rec)  # W-bMAE coefficients over the delivered windows
            keep_tr = tr_pre[kept]
            stack_cache[key] = (X[keep_tr][:, keep_cols], S.y[kept][keep_tr], coef[keep_tr])
        return stack_cache[key]

    models = {}
    for v, (n_aug, d_max) in CONFIGS.items():
        for kk in list(stack_cache):
            if kk[0] not in (0, d_max):
                del stack_cache[kk]
        aug_rng = np.random.default_rng([seed, 34, rep, "US".index(proto), k])   # SO-042's draws: the first two copies equal SO-042's when d_max = 600
        parts = [stack_of((0, 0), np.zeros(S.n_rec))]
        for i in range(n_aug):
            d = aug_rng.integers(0, d_max // int(WIN_S) + 1, S.n_rec) * WIN_S
            parts.append(stack_of((d_max, i + 1), np.where(d < onset - 2 * WIN_S, d, 0.0)))
        X_tr = np.concatenate([p[0] for p in parts])
        y_tr = np.concatenate([p[1] for p in parts])
        w_tr = np.concatenate([p[2] for p in parts])
        models[v] = b24.fit_regressor(X_tr, y_tr, w_tr, np.ones(len(y_tr), bool), seed + rep)
        del X_tr, y_tr, w_tr, parts
    stack_cache.clear()
    out = {}
    te_pre = te_rec[S.rec]
    for D in EVAL_D:
        kept, X, _ = cut_matrix(S, extra_feat, extra_names, s_pre, np.full(S.n_rec, float(D)))
        coef = window_weights(S.rec[kept], S.y[kept], S.n_rec)
        sel = te_pre[kept]
        rec_k = S.rec[kept][sel]
        n_win = np.bincount(rec_k, minlength=S.n_rec)
        for v, model in models.items():
            pred = np.clip(model.predict(X[sel][:, keep_cols]), 0.0, CAP_S)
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
    parser.add_argument("--out", type=Path, default=RES / "SO-042")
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
        args.out, args.allow_uncommitted = ab.TEST_ROOT / "SO-042", True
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
    n_eeg = S.X_eeg.shape[1]

    # reproduction of the uncut layout: the cut matrix at D = 0 must equal SO-024's 233 columns
    X_blk, _, _ = causal_features(S.rec, S.t, e["feat"], extra_names)
    s_demo = np.random.default_rng(0).normal(size=len(S.y))
    kept, X0, _ = cut_matrix(S, e["feat"], extra_names, s_demo, np.zeros(S.n_rec))
    ref = np.concatenate([S.X_eeg, S.X_time, X_blk, s21.score_context(S.rec, s_demo)], axis=1)
    assert kept.all() and np.array_equal(np.nan_to_num(X0, nan=-9e9), np.nan_to_num(ref, nan=-9e9)), \
        "cut matrix at D = 0 differs from the uncut layout"
    say(f"SO-042  start-cut CV: {S.n_rec} recordings, {len(S.y)} windows; D = 0 layout equals SO-024's 233 columns -> OK")

    h = hashlib.blake2b(digest_size=8)
    h.update(s21.resume_key(S, C, args.folds, args.seed, args.inner).encode())
    h.update(repr((VARIANTS, CONFIGS, EVAL_D, ab.FAST["step"], ab.FAST["iter_cap"])).encode())
    cache = ab.RESUME_ROOT / ("so042_" + h.hexdigest())
    cache.mkdir(parents=True, exist_ok=True)
    say(f"resume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds saved (re-run after a freeze)")

    dirs34 = sorted(ab.RESUME_ROOT.glob("so034_*"), key=lambda p: -len(list(p.glob("r*_f*.npz"))))
    ref_dir = None if args.test else dirs34[0]
    assert args.test or len(list(ref_dir.glob("r*_f*.npz"))) == 10, "SO-034's cache is incomplete"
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
                    part = fold_scores(S, C, e["feat"], extra_names, fold, k, proto, rep, args.seed, args.inner, n_eeg)
                    np.savez(path, **part)
                if ref_dir is not None:
                    with np.load(ref_dir / path.name) as r34:
                        for D in EVAL_D:
                            part[f"{REF}|{D}"] = r34[f"aug_nt|{D}"]
                else:
                    for D in EVAL_D:
                        part[f"{REF}|{D}"] = part[f"n4|{D}"]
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
            say(f"    {v:7s} {u:7.2f} {s_:7.2f} {m:7.2f}")
    boot = ab.make_boot(S, args.boot, args.seed)
    say(chr(10) + "Gain over ref = SO-034 aug_nt (s; positive = better), 95% sleeper-level bootstrap interval")
    for D in EVAL_D:
        for v in CONFIGS:
            d = {p: np.nan_to_num(res[f"{REF}|{D}"][p] - res[f"{v}|{D}"][p]) for p in "US"}
            g = boot(d["U"], d["S"])
            gm = g["macro"]
            summary["gain"][f"{v}|{D}"] = dict(macro=macro(f"{REF}|{D}")[2] - macro(f"{v}|{D}")[2], ci=[float(x) for x in gm["ci"]],
                                              unseen=[float(x) for x in g["unseen"]["ci"]], seen=[float(x) for x in g["seen"]["ci"]])
            say(f"  D = {D:3d} {v:7s} macro {macro(f'{REF}|{D}')[2] - macro(f'{v}|{D}')[2]:+.2f} [{gm['ci'][0]:+.2f}, {gm['ci'][1]:+.2f}]  "
                f"unseen [{g['unseen']['ci'][0]:+.2f}, {g['unseen']['ci'][1]:+.2f}]  seen [{g['seen']['ci'][0]:+.2f}, {g['seen']['ci'][1]:+.2f}]")

    say(chr(10) + "Decision rule (SO-042 record)")
    verdict = {}
    for v in CONFIGS:
        gain = {D: macro(f"{REF}|{D}")[2] - macro(f"{v}|{D}")[2] for D in EVAL_D}
        lo = {D: summary["gain"][f"{v}|{D}"]["ci"][0] for D in EVAL_D}
        c1 = all(gain[D] >= 0.3 and lo[D] > 0 for D in (180, 360))
        c2 = gain[0] >= -0.3
        c3 = all(macro(f"{v}|{D}")[i] <= macro(f"{REF}|{D}")[i] + 0.3 for D in EVAL_D for i in (0, 1))
        verdict[v] = bool(c1 and c2 and c3)
        say(f"  {v}: 1 gain >= 0.3 with lower end > 0 at D = 180 and 360: {'PASS' if c1 else 'FAIL'}; 2 D = 0 loss <= 0.3: {'PASS' if c2 else 'FAIL'}; "
            f"3 neither group worse than ref by more than 0.3 at any D: {'PASS' if c3 else 'FAIL'}")
    summary["rule"] = verdict
    say("  -> " + ("CANDIDATE: " + ", ".join(v for v, ok in verdict.items() if ok) if any(verdict.values()) else "no variant passes: SO-035's construction (2 copies, D up to 600) stays"))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post, "seed": args.seed})
    print(f"outputs: {args.out}")
    if args.test:
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
