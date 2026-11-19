"""SO-030: confirm SO-029's GRU (with the SO-027 phase table) on the full 3 x 5 folds, as a package of its own.

SO-029's screen (repeat 1) gave `gru+table` 40.48 and `blend+table` 39.25 against 42.36 for `nearfar_bag` + table; a
control that blanks the first 30 s of every stream gave +3.00 s instead of +3.11 s (the start-of-recording artifact
is not the source). The GRU needs no boosted model at inference (its N2 head is a training signal only), so a GRU +
table package is much simpler than the blend. This script runs repeats 2 and 3 of the same GRU (repeat 1 comes from
SO-029's saved folds if its resume cache is present, else it is recomputed identically) and judges `gru+table` by
SO-030's rule. Everything is imported from ``so029_gru_stream`` unchanged: the network, its settings, the folds and
seeds, the table.

    python scripts/run.py so030            # repeats 1-3 (about 10-15 min on the GPU)
    python scripts/run.py so030 --test     # tiny settings, scratch output, never a result

Takes turns: refuses to start on a GPU more than 40% busy (``--ignore-busy`` overrides, ``--device cpu`` avoids it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so026_phase as s26  # noqa: E402
import so027_phase_table as t27  # noqa: E402
import so029_gru_stream as s29  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import REPO, default_data_dir  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

GRU, TAB = s29.GRU, s29.TAB
CAND = GRU + TAB
FULL_MAX = 41.0          # 3-repeat macro of `gru+table` (projected sealed < 40 with SEALED_OFFSET)
FRESH_MAX = 41.2         # repeats 2-3 alone
GROUP_MAX = 42.0         # unseen and seen, each
SEALED_OFFSET = 44.42 - 43.38
SO029_DIR = REPO.parent / "experiments" / "results" / "SO-029"
REPRO_TOL = 0.05


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-030")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--table-seeds", type=int, default=5)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--ignore-busy", action="store_true")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 2 folds, 1 network of 2 epochs and 32 units, 2 table seeds, "
                        "100 bootstrap draws, CPU; output in C:\\bch\\tests\\SO-030")
    args = parser.parse_args()
    hp = dict(s29.HP)
    if args.test:
        hp.update(epochs=2, hidden=32, seeds=(0,))
        args.repeats, args.folds, args.boot, args.table_seeds = 1, 2, 100, 2
        args.device = "cpu" if args.device == "auto" else args.device
        args.out = ab.TEST_ROOT / "SO-030"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.post.exists():
        raise SystemExit(f"{args.post} not found: run `python scripts\\so021_extract_postonset.py` first")
    full = (args.folds, args.repeats, args.seed) == (5, 3, 33) and not args.test
    stage = "test" if args.test else "full"

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t), "extra-feature cache does not match"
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
    assert len(bounds) - 1 == S.n_rec
    seqs = {r: np.arange(bounds[r], bounds[r + 1]) for r in range(S.n_rec)}
    tgt_d = {k: torch.tensor(v, device=device) for k, v in tgt.items()}
    seqs_d = {r: torch.tensor(a, device=device) for r, a in seqs.items()}

    say(f"SO-030  causal GRU + phase table, {args.repeats} x {args.folds}-fold CV ({stage} run)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} pre-onset + {int(is_post.sum())} post-onset rows; "
        f"networks per fold: {len(hp['seeds'])}, {hp['epochs']} epochs, {hp['hidden']} units")
    s29.causality_check(S, C, s29.features(C, s29.scale(C, np.ones(len(C["rec"]), bool))), hp, device, say)

    h = hashlib.blake2b(digest_size=8)
    h.update(s29.resume_key(S, C, args.folds, args.seed, hp).encode())
    cache = ab.RESUME_ROOT / ("so029_" + h.hexdigest())  # SO-029's cache: repeat 1 is reused if present
    cache.mkdir(parents=True, exist_ok=True)
    say(f"\nresume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds already saved "
        "(SO-029's repeat 1 counts if present; re-run the same command after a freeze)")
    oof, first = s29.run_cv(S, C, tgt_d, seqs_d, args.repeats, args.folds, args.seed, hp, device, cache, say)

    # ---- evaluation: the table per repeat, as SO-028 / SO-029
    ph = s26.phase_of(S.t)[:, 0].astype(float)
    reps = list(range(args.repeats))
    pr = {v: {p: np.zeros((args.repeats, S.n_rec)) for p in "US"} for v in (GRU, CAND)}
    tabled = {p: np.zeros((args.repeats, len(S.y))) for p in "US"}
    for r in reps:
        raw = {p: np.clip(oof[p][r], 0, s29.CAP) for p in "US"}
        acc = {p: np.zeros(len(S.y)) for p in "US"}
        for s in range(args.table_seeds):
            fw = (np.random.default_rng([args.seed, 27, s]).permutation(S.n_sub) % t27.N_CROSS)[S.subject_idx][S.rec]
            out = t27.recalibrate(S, raw, True, fw, ph, ph)
            for p in "US":
                acc[p] += out[p] / args.table_seeds
        for p in "US":
            tabled[p][r] = acc[p]
            for v, pred in ((GRU, raw[p]), (CAND, acc[p])):
                pr[v][p][r] = np.bincount(S.rec, weights=S.scorer.coef * np.abs(pred - S.y), minlength=S.n_rec)

    def macro(v, rs, sel=None):
        sel = np.ones(S.n_rec, bool) if sel is None else sel
        u = float(pr[v]["U"][rs].mean(0)[sel].mean())
        s = float(pr[v]["S"][rs].mean(0)[S.eligible & sel].mean())
        return dict(unseen=u, seen=s, macro=(u + s) / 2)

    summary: dict = {"stage": stage, "fold_seconds": first, "hp": {k: (list(v) if isinstance(v, tuple) else v)
                                                                   for k, v in hp.items()}, "absolute": {}}
    ref_file = SO029_DIR / "summary-screen.json"
    if full and ref_file.exists():
        ref = json.loads(ref_file.read_text())["absolute"][CAND]["macro"]
        got = macro(CAND, [0])["macro"]
        ok = abs(got - ref) < REPRO_TOL
        summary["reproduction_ok"] = bool(ok)
        say(f"\nREPRODUCTION repeat-1 {CAND} macro: {got:.4f} vs {ref:.4f} (SO-029 screen) -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit("reproduction check failed: repeat 1 is not SO-029's")
    else:
        say("\n(reproduction against SO-029 runs on the full-size settings only)")

    say(f"\nW-bMAE in seconds (lower is better); projected sealed = macro - {SEALED_OFFSET:.2f}")
    say(f"  {'variant':12s} {'unseen':>8s} {'seen':>8s} {'macro':>8s} {'sealed?':>8s}")
    for v in (GRU, CAND):
        a = macro(v, reps)
        summary["absolute"][v] = a
        say(f"  {v:12s} {a['unseen']:8.2f} {a['seen']:8.2f} {a['macro']:8.2f} {a['macro'] - SEALED_OFFSET:8.2f}")
    say("\nPer repeat, macro (gru / gru+table)")
    summary["per_repeat"] = []
    for r in reps:
        row = dict(gru=macro(GRU, [r])["macro"], gru_table=macro(CAND, [r])["macro"])
        summary["per_repeat"].append(row)
        say(f"  repeat {r + 1}: {row['gru']:.2f} / {row['gru_table']:.2f}")

    boot = ab.make_boot(S, args.boot, args.seed)
    mean = {p: pr[CAND][p].mean(0) for p in "US"}
    g = boot(FULL_MAX - mean["U"], FULL_MAX - mean["S"])  # gain over a macro of exactly FULL_MAX
    lo, hi = FULL_MAX - g["macro"]["ci"][1], FULL_MAX - g["macro"]["ci"][0]
    summary["macro_ci"] = [lo, hi]
    say(f"\n95% sleeper-level bootstrap interval of the 3-repeat macro of {CAND}: [{lo:.2f}, {hi:.2f}]")

    fresh = reps[1:]
    checks = {
        f"1 3-repeat macro <= {FULL_MAX} (projected sealed < 40)": macro(CAND, reps)["macro"] <= FULL_MAX,
        f"2 repeats 2-3 alone <= {FRESH_MAX}": bool(fresh) and macro(CAND, fresh)["macro"] <= FRESH_MAX,
        f"3 unseen and seen each <= {GROUP_MAX}": max(macro(CAND, reps)["unseen"], macro(CAND, reps)["seen"]) <= GROUP_MAX,
    }
    say("\nDecision rule (SO-030 record; check 4, streaming cost, is measured at packaging)")
    for k, ok in checks.items():
        say(f"  {'PASS' if ok else 'FAIL'}  {k}")
    verdict = all(checks.values())
    say(f"  -> {'CANDIDATE: package it (check 4 at packaging)' if verdict else 'NOT a candidate'}")
    summary["rule"] = {k: bool(ok) for k, ok in checks.items()}
    summary["candidate"] = bool(verdict)

    held = {"U": np.ones(len(S.y), bool), "S": S.eligible[S.rec]}
    say("\nMAE per true-time bin (s) and mean signed error, mean of the two protocols and all repeats")
    say(f"  {'variant':12s} " + " ".join(f"{b:>10s}" for b in s21.BIN_LABELS) + "   |   signed error")
    summary["bin_mae"], summary["bin_bias"] = {}, {}
    for v, getp in ((GRU, lambda p, r: np.clip(oof[p][r], 0, s29.CAP)), (CAND, lambda p, r: tabled[p][r])):
        mae = np.mean([[np.abs(getp(p, r) - S.y)[held[p] & (S.bin_idx == b)].mean() for b in range(4)]
                       for p in "US" for r in reps], axis=0)
        bias = np.mean([[(getp(p, r) - S.y)[held[p] & (S.bin_idx == b)].mean() for b in range(4)]
                        for p in "US" for r in reps], axis=0)
        summary["bin_mae"][v], summary["bin_bias"][v] = [float(x) for x in mae], [float(x) for x in bias]
        say(f"  {v:12s} " + " ".join(f"{x:10.1f}" for x in mae) + "   |   " + " ".join(f"{x:+7.1f}" for x in bias))
    onset = S.sessions["n2_onset"].to_numpy(float)
    r30 = np.mod(onset, 30.0)
    on_grid = np.isclose(r30, 0) | np.isclose(r30, 30.0)
    say("Subsets, macro of gru+table: " + "; ".join(
        f"{lbl} ({int(sel.sum())}) {macro(CAND, reps, sel)['macro']:.2f}" for lbl, sel in
        (("on-grid", on_grid), ("off-grid", ~on_grid), ("test split", S.is_test), ("onset <= 180 s", S.early))))

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "oof_predictions.npz", rec=S.rec, t=S.t, y=S.y,
                        **{f"{p}_{GRU}_r{r + 1}": oof[p][r].astype(np.float32) for p in "US" for r in reps})
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post,
                                      "seed": args.seed}, name="provenance.json")
    print(f"outputs: {args.out}")
    if args.test:
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
