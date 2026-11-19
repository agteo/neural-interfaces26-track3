"""SO-031: confirm the SO-029 blend (0.5 * GRU + 0.5 * nearfar_bag, then the SO-027 phase table) on 3 x 5 folds.

`nearfar_bag` (SO-028: mean of 3 seeds of SO-026's regressor) exists for repeat 1 only (SO-028's saved screen).
This script computes repeats 2 and 3 on the CPU (the same construction as SO-028's `fold_predictions`, without the
lattice classifier), reads the GRU out-of-fold predictions of SO-030 and judges `blend+table` against
`gru+table` (SO-030's package candidate).

    python scripts/run.py so031            # repeats 2-3 of nearfar_bag (hours on the CPU), then the judgement
    python scripts/run.py so031 --test     # tiny settings, scratch output, never a result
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so025_state_scores as s25  # noqa: E402
import so026_phase as s26  # noqa: E402
import so027_phase_table as t27  # noqa: E402
import so028_lattice as s28  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, REPO, default_data_dir  # noqa: E402
from so008_countdown_experiment import causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

RES = REPO.parent / "experiments" / "results"
BAG, TAB = s28.BAG, s28.TAB
FULL_MAX, FRESH_MAX, GROUP_MAX = 40.0, 40.2, 41.0   # decision rule, SO-031 record
GAIN_MIN = 0.5                                       # over gru+table, 3-repeat macro
SEALED_OFFSET = s28.SEALED_OFFSET


def bag_fold(S, C, NF, X_ctrl, X_ph, fold, k, proto, rep, seed, n_inner):
    te_rec = fold == k
    tr_rec = ~te_rec
    tr_pre, te_pre = tr_rec[S.rec], te_rec[S.rec]
    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])
    inner = s21.inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    tr_c, te_c = tr_rec[C["rec"]], te_rec[C["rec"]]
    ctx = {}
    for name, (fn, usable) in s25.scorers(C, None, NF, [s25.NEARFAR], seed + rep).items():
        s = np.zeros(len(C["rec"]))
        for j in range(n_inner):
            in_j = (inner == j)[C["rec"]]
            if in_j.any():
                s[in_j] = fn(np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j))
        s[te_c] = fn(np.flatnonzero(tr_c & usable), np.flatnonzero(te_c))
        ctx[name] = s21.score_context(C["rec"], s)[C["pre_pos"]]
    X = np.concatenate([X_ctrl, ctx["n2"], X_ph, ctx["nearfar"]], axis=1)
    bag = [ab.fit_predict(X, S.y, S.w, tr_pre, te_pre, seed + rep + off) for off in s28.BAG_SEEDS]
    return {BAG: np.mean(bag, axis=0)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=RES / "SO-031")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--table-seeds", type=int, default=5)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    reps = [0, 1, 2]
    if args.test:
        ab.FAST.update(step=8, iter_cap=15)
        args.folds, args.inner, args.boot, args.table_seeds = 2, 2, 100, 2
        args.out, args.allow_uncommitted = ab.TEST_ROOT / "SO-031", True
        reps = [0, 1]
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
    X_blk, _, _ = causal_features(S.rec, S.t, e["feat"], extra_names)
    X_ctrl = np.concatenate([S.X_eeg, S.X_time, X_blk], axis=1)
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    C = s21.build_combined(S, extra_names, e["feat"], P)
    NF = s25.nearfar_inputs(C)
    X_ph = s26.phase_of(S.t)
    ph = X_ph[:, 0].astype(float)

    # ---- inputs from earlier records: GRU (SO-030, all repeats), nearfar_bag repeat 1 (SO-028 screen)
    gru = np.load(RES / "SO-030" / "oof_predictions.npz")
    assert np.array_equal(gru["rec"], S.rec) and np.allclose(gru["t"], S.t)
    bag1 = np.load(RES / "SO-028" / "oof_predictions-screen.npz")
    oof = {p: {BAG: np.zeros((len(reps), len(S.y)))} for p in "US"}

    h = hashlib.blake2b(digest_size=8)
    h.update(s21.resume_key(S, C, args.folds, args.seed, args.inner).encode())
    h.update(repr((BAG, s28.BAG_SEEDS, s25.NEAR_S, s25.FAR_S, ab.FAST["step"], ab.FAST["iter_cap"])).encode())
    cache = ab.RESUME_ROOT / ("so031_" + h.hexdigest())
    cache.mkdir(parents=True, exist_ok=True)
    say(f"SO-031  blend (GRU + nearfar_bag) + table; cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds saved")
    t0 = time.time()
    for rep, fold_sets in fold_stream(S, len(reps), args.folds, args.seed):
        for proto in "US":
            if rep == 0 and not args.test:
                oof[proto][BAG][0] = bag1[f"{proto}_{BAG}_r1"]
                continue
            fold = fold_sets[proto]
            for k in range(args.folds):
                te_pre = (fold == k)[S.rec]
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                chunk = ab.load_chunk(path, [BAG], int(te_pre.sum()))
                if chunk is None:
                    chunk = bag_fold(S, C, NF, X_ctrl, X_ph, fold, k, proto, rep, args.seed, args.inner)
                    ab.save_chunk(path, chunk)
                oof[proto][BAG][rep][te_pre] = chunk[BAG]
                say(f"  repeat {rep + 1} protocol {proto} fold {k + 1}/{args.folds} ({time.time() - t0:.0f} s)")

    # ---- tables and scores
    names = ["gru+table", BAG + TAB, "blend+table"]
    pr = {v: {p: np.zeros((len(reps), S.n_rec)) for p in "US"} for v in names}
    for r in reps:
        raw = {"gru": {p: np.clip(gru[f"{p}_gru_r{r + 1}"].astype(float), 0, CAP_S) for p in "US"}}
        raw[BAG] = {p: oof[p][BAG][r] for p in "US"}
        raw["blend"] = {p: 0.5 * raw["gru"][p] + 0.5 * raw[BAG][p] for p in "US"}
        acc = {m: {p: np.zeros(len(S.y)) for p in "US"} for m in raw}
        for s in range(args.table_seeds):
            fw = (np.random.default_rng([args.seed, 27, s]).permutation(S.n_sub) % t27.N_CROSS)[S.subject_idx][S.rec]
            for m in raw:
                out = t27.recalibrate(S, raw[m], True, fw, ph, ph)
                for p in "US":
                    acc[m][p] += out[p] / args.table_seeds
        for v, m in zip(names, ("gru", BAG, "blend")):
            for p in "US":
                pr[v][p][r] = np.bincount(S.rec, weights=S.scorer.coef * np.abs(acc[m][p] - S.y), minlength=S.n_rec)

    def macro(v, rs):
        u = float(pr[v]["U"][rs].mean(0).mean())
        s = float(pr[v]["S"][rs].mean(0)[S.eligible].mean())
        return dict(unseen=u, seen=s, macro=(u + s) / 2)

    summary: dict = {"absolute": {}, "per_repeat": {}}
    say(f"\nW-bMAE (s); projected sealed = macro - {SEALED_OFFSET:.2f}")
    for v in names:
        a = macro(v, reps)
        summary["absolute"][v] = a
        summary["per_repeat"][v] = [macro(v, [r])["macro"] for r in reps]
        per = ", ".join(f"{x:.2f}" for x in summary["per_repeat"][v])
        say(f"  {v:18s} {a['unseen']:7.2f} {a['seen']:7.2f} {a['macro']:7.2f} {a['macro'] - SEALED_OFFSET:7.2f}  "
            f"per repeat {per}")
    boot = ab.make_boot(S, args.boot, args.seed)
    d = {p: (pr["gru+table"][p] - pr["blend+table"][p]).mean(0) for p in "US"}
    g = boot(d["U"], d["S"])["macro"]["ci"]
    gain = macro("gru+table", reps)["macro"] - macro("blend+table", reps)["macro"]
    say(f"\nblend+table gain over gru+table: {gain:+.2f} s, 95% interval [{g[0]:+.2f}, {g[1]:+.2f}]")
    b = macro("blend+table", reps)
    fresh = reps[1:]
    checks = {
        f"1 3-repeat macro <= {FULL_MAX}": b["macro"] <= FULL_MAX,
        f"2 repeats 2-3 alone <= {FRESH_MAX}": macro("blend+table", fresh)["macro"] <= FRESH_MAX,
        f"3 unseen and seen each <= {GROUP_MAX}": max(b["unseen"], b["seen"]) <= GROUP_MAX,
        f"4 gain over gru+table >= {GAIN_MIN} with the interval's lower end above 0": gain >= GAIN_MIN and g[0] > 0,
    }
    say("\nDecision rule (SO-031 record; streaming cost at packaging)")
    for k_, ok in checks.items():
        say(f"  {'PASS' if ok else 'FAIL'}  {k_}")
    say(f"  -> {'CANDIDATE: package the blend' if all(checks.values()) else 'NOT a candidate over gru+table'}")
    summary["rule"] = {k_: bool(v) for k_, v in checks.items()}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "oof_predictions.npz", rec=S.rec, t=S.t, y=S.y,
                        **{f"{p}_{BAG}_r{r + 1}": oof[p][BAG][r].astype(np.float32) for p in "US" for r in reps})
    write_provenance(args.out, extra={"seed": args.seed}, name="provenance.json")
    if args.test:
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
