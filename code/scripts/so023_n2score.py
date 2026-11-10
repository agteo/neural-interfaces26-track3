"""SO-023: confirm the N2-likeness score (SO-021's ``post_n2score``) on the full 3 x 5 run.

SO-021's screen failed for its primary (``post_both``), but ``post_n2score`` alone gained +3.48 s macro
on repeat 1. Under SO-021's own rule that is a hypothesis, not a result; this script tests it, with
the rule in the record SO-023 written before this run (and after SO-021's screen, which it says).

    eeg_time_extra   control: the SO-016 regressor (227 columns), reproduced to 1e-6
    post_n2score     control + the six score columns; same rows, target and weights

Everything is imported unchanged from ``so021_post_onset``: the post-onset rows, the classifier and
its settings, the cross-fitting, the score columns, the causality checks. The inner folds are drawn
from the same random streams, so repeat 1 must reproduce SO-021's screen numbers for both variants
exactly (the script stops otherwise). Repeats 2 and 3 are new fold draws on the same recordings.

Usage (after so021_extract_postonset.py), from 2026-competition:
    python scripts/run.py so023 --test     # tiny settings, scratch output
    python scripts/run.py so023            # full run, 3 x 5 folds x 2 protocols; crash-safe
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import REPO, default_data_dir  # noqa: E402
from so008_countdown_experiment import EARLY_ONSET_S, causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

CONTROL = s21.CONTROL
VARIANT = "post_n2score"
KEYS = [CONTROL, VARIANT, "constant"]

MIN_GAIN = 1.0           # check 1: macro gain (3 repeats), CI above 0 and at least this
MIN_FRESH_GAIN = 1.0     # check 3: macro gain on repeats 2-3 only (repeat 1 was seen in SO-021)
BIN0_TOL = 0.2           # check 4: [0,40) MAE not worse than this
EARLY_TOL = 20.0         # check 5: early-onset W-bMAE not more than this worse
REPEAT1_TOL = 1e-6       # repeat 1 against SO-021's screen


def fold_predictions(S, C, X_ctrl, fold, k, proto, rep, seed, n_inner, sweep) -> dict:
    """SO-021's fold, restricted to the control and ``post_n2score`` (same calls, same random streams)."""
    te_rec = fold == k
    tr_rec = ~te_rec
    tr_pre, te_pre = tr_rec[S.rec], te_rec[S.rec]
    out = {"constant": np.full(int(te_pre.sum()), S.grid[sweep[:, tr_rec].mean(1).argmin()])}
    out[CONTROL] = ab.fit_predict(X_ctrl, S.y, S.w, tr_pre, te_pre, seed + rep)

    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])  # as SO-021: repeat 1 reproduces it
    inner = s21.inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    s = np.zeros(len(C["rec"]))
    tr_c, usable = tr_rec[C["rec"]], C["lab"] >= 0
    for j in range(n_inner):
        in_j = (inner == j)[C["rec"]]
        if in_j.any():
            s[in_j] = s21.clf_score(C["X_inst"], C["lab"], C["cw"], np.flatnonzero(tr_c & ~in_j & usable),
                                    np.flatnonzero(in_j), seed + rep)
    te_c = te_rec[C["rec"]]
    s[te_c] = s21.clf_score(C["X_inst"], C["lab"], C["cw"], np.flatnonzero(tr_c & usable), np.flatnonzero(te_c),
                            seed + rep)
    ctx = s21.score_context(C["rec"], s)
    out[VARIANT] = ab.fit_predict(np.concatenate([X_ctrl, ctx[C["pre_pos"]]], axis=1), S.y, S.w,
                                  tr_pre, te_pre, seed + rep)
    return out


def run_cv(S, C, X_ctrl, repeats, folds, seed, n_inner, cache, say):
    """Per-repeat per-recording scores (kept per repeat for the repeat-1 and fresh-repeat checks)."""
    sweep = np.stack([S.scorer.per_recording(np.full_like(S.y, c)) for c in S.grid])
    sc = {p: {v: np.zeros((repeats, S.n_rec)) for v in KEYS} for p in "US"}
    bin_err = {p: {v: np.zeros(4) for v in KEYS} for p in "US"}
    started, first = time.time(), None
    for rep, fold_sets in fold_stream(S, repeats, folds, seed):
        for proto in "US":
            fold = fold_sets[proto]
            oof = {v: np.zeros(len(S.y)) for v in KEYS}
            for k in range(folds):
                te_pre = (fold == k)[S.rec]
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                chunk = ab.load_chunk(path, KEYS, int(te_pre.sum()))
                cached = chunk is not None
                if chunk is None:
                    t0 = time.time()
                    chunk = fold_predictions(S, C, X_ctrl, fold, k, proto, rep, seed, n_inner, sweep)
                    ab.save_chunk(path, chunk)
                    if first is None:
                        first = time.time() - t0
                        say(f"  timing: one outer fold (2 regressors + {n_inner + 1} classifiers) took {first:.0f} s; "
                            f"the run is about {2 * folds * repeats * first / 60:.0f} min")
                for v in KEYS:
                    oof[v][te_pre] = chunk[v]
                say(f"  repeat {rep + 1}/{repeats} protocol {proto} fold {k + 1}/{folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
            held = np.ones(len(S.y), bool) if proto == "U" else S.eligible[S.rec]
            for v in KEYS:
                sc[proto][v][rep] = S.scorer.per_recording(oof[v])
                err = np.abs(oof[v] - S.y)
                bin_err[proto][v] += np.array([err[held & (S.bin_idx == b)].mean() for b in range(4)])
    bins = {p: {v: b / repeats for v, b in d.items()} for p, d in bin_err.items()}
    return sc, bins, first


def macro_of(S, sc, v, reps) -> dict:
    u = float(sc["U"][v][reps].mean(0).mean())
    s = float(sc["S"][v][reps].mean(0)[S.eligible].mean())
    return dict(unseen=u, seen=s, macro=(u + s) / 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-023")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 2 repeats x 2 folds, 2 inner folds, 100 bootstrap draws, every 8th "
                        "training window, at most 10 trees; output in C:\\bch\\tests\\SO-023")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.inner, args.boot = 2, 2, 2, 100
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-023"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.post.exists():
        raise SystemExit(f"{args.post} not found: run `python scripts\\so021_extract_postonset.py` first")
    full = (args.repeats, args.folds, args.seed, args.inner) == (3, 5, 33, 5) and not args.test

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t), "extra-feature cache does not match"
    extra_names = [str(x) for x in e["names"]]
    X_blk, _, _ = causal_features(S.rec, S.t, e["feat"], extra_names)
    X_ctrl = np.concatenate([S.X_eeg, S.X_time, X_blk], axis=1)
    assert X_ctrl.shape[1] == 227, X_ctrl.shape
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(x) for x in z["names"]] == list(S.base_names) and [str(x) for x in z["names_extra"]] == extra_names
    assert set(np.unique(P["rec"])) == set(range(S.n_rec)), "post-onset cache does not cover every recording"
    C = s21.build_combined(S, extra_names, e["feat"], P)

    say(f"SO-023  N2-likeness score on the SO-016 model ({'test' if args.test else 'full'} run)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} pre-onset windows + {len(P['rec'])} post-onset "
        f"windows (classifier only); {args.repeats} x {args.folds}-fold CV per protocol, {args.inner} inner folds")

    s0 = s21.stage0(S, C, args.folds, args.seed, say)  # diagnostic, as SO-021 (no gate here)
    s21.causality_checks(S, C, X_ctrl, s0.pop("scores"), args.seed, say)

    cache = ab.RESUME_ROOT / ("so023_" + s21.resume_key(S, C, args.folds, args.seed, args.inner))
    cache.mkdir(parents=True, exist_ok=True)
    say(f"\nresume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds already saved "
        "(re-run the same command after a freeze to continue)")
    sc, bins, first = run_cv(S, C, X_ctrl, args.repeats, args.folds, args.seed, args.inner, cache, say)
    all_reps = list(range(args.repeats))
    mean = {p: {v: a.mean(0) for v, a in d.items()} for p, d in sc.items()}
    summary: dict = {"stage0": s0, "fold_seconds": first, "checks_of_reproduction": {}}

    # Reproduction: repeat 1 against SO-021's screen; the control against SO-016.
    ref21 = REPO.parent / "experiments" / "results" / "SO-021" / "summary-screen.json"
    ref16 = REPO.parent / "experiments" / "results" / "SO-016" / "summary.json"
    if full and ref21.exists() and ref16.exists():
        r21 = json.loads(ref21.read_text())["absolute"]
        for v in (CONTROL, VARIANT):
            got = macro_of(S, sc, v, [0])
            for g in ("unseen", "seen", "macro"):
                ok = abs(got[g] - r21[v][g]) < REPEAT1_TOL
                summary["checks_of_reproduction"][f"repeat1_{v}_{g}"] = ok
                say(f"REPEAT 1 {v} {g}: {got[g]:.4f} vs {r21[v][g]:.4f} (SO-021 screen) -> {'OK' if ok else 'MISMATCH'}")
        r16 = json.loads(ref16.read_text())["absolute"][CONTROL]
        got = macro_of(S, sc, CONTROL, all_reps)
        for g in ("unseen", "seen", "macro"):
            ok = abs(got[g] - r16[g]) < REPEAT1_TOL
            summary["checks_of_reproduction"][f"parity_{g}"] = ok
            say(f"PARITY control {g}: {got[g]:.4f} vs {r16[g]:.4f} (SO-016) -> {'OK' if ok else 'MISMATCH'}")
        if not all(summary["checks_of_reproduction"].values()):
            raise SystemExit("reproduction check failed (repeat 1 vs SO-021, or the control vs SO-016)")
    else:
        say("(reproduction checks run only on the full run: 3 x 5 folds, 5 inner folds, seed 33)")

    boot = ab.make_boot(S, args.boot, args.seed)
    say("\nW-bMAE in seconds (lower is better), all repeats")
    say(f"  {'variant':16s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    summary["absolute"] = {}
    for v in ("constant", CONTROL, VARIANT):
        a = macro_of(S, sc, v, all_reps)
        summary["absolute"][v] = a
        say(f"  {v:16s} {a['unseen']:8.2f} {a['seen']:8.2f} {a['macro']:8.2f}")
    say("\nPer repeat, macro (control / variant / gain)")
    summary["per_repeat"] = []
    for r in all_reps:
        c, n = macro_of(S, sc, CONTROL, [r])["macro"], macro_of(S, sc, VARIANT, [r])["macro"]
        summary["per_repeat"].append(dict(control=c, variant=n, gain=c - n))
        say(f"  repeat {r + 1}: {c:7.2f} / {n:7.2f} / {c - n:+6.2f}{'   (seen in SO-021)' if r == 0 else ''}")
    fresh = all_reps[1:]
    fresh_gain = (macro_of(S, sc, CONTROL, fresh)["macro"] - macro_of(S, sc, VARIANT, fresh)["macro"]
                  if fresh else float("nan"))
    summary["fresh_gain"] = fresh_gain

    say("\nGain (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'comparison':22s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    gk = boot(mean["U"]["constant"] - mean["U"][CONTROL], mean["S"]["constant"] - mean["S"][CONTROL])
    gv = boot(mean["U"]["constant"] - mean["U"][VARIANT], mean["S"]["constant"] - mean["S"][VARIANT])
    gc = boot(mean["U"][CONTROL] - mean["U"][VARIANT], mean["S"][CONTROL] - mean["S"][VARIANT])
    summary.update(gain_control_over_constant=gk, gain_variant_over_constant=gv, gain_over_control=gc)
    say(f"  {'control vs constant':22s} {ab.fmt(gk)}")
    say(f"  {'variant vs constant':22s} {ab.fmt(gv)}")
    say(f"  {'variant vs control':22s} {ab.fmt(gc)}")

    d_u = float((mean["U"][VARIANT] - mean["U"][CONTROL])[S.early].mean())
    d_s = float((mean["S"][VARIANT] - mean["S"][CONTROL])[S.early & S.eligible].mean())
    summary["early"] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): change vs control (positive = worse) "
        f"unseen {d_u:+.2f}  seen {d_s:+.2f}  mean {(d_u + d_s) / 2:+.2f}")

    say("\nMAE per true-time bin (s), mean of the two protocols")
    say(f"  {'variant':16s} " + " ".join(f"{b:>10s}" for b in s21.BIN_LABELS))
    summary["bin_mae"] = {}
    for v in ("constant", CONTROL, VARIANT):
        bm = np.mean([bins[p][v] for p in "US"], axis=0)
        summary["bin_mae"][v] = [float(x) for x in bm]
        say(f"  {v:16s} " + " ".join(f"{x:10.1f}" for x in bm))
    bin_gain = [summary["bin_mae"][CONTROL][i] - summary["bin_mae"][VARIANT][i] for i in range(4)]
    summary["bin_gain"] = bin_gain

    checks = {
        f"1 macro gain CI above 0 and gain >= {MIN_GAIN} s":
            gc["macro"]["ci"][0] > 0 and gc["macro"]["gain"] >= MIN_GAIN,
        "2 neither group hurt (CI not entirely below 0)": gc["seen"]["ci"][1] >= 0 and gc["unseen"]["ci"][1] >= 0,
        f"3 macro gain on repeats 2-3 alone >= {MIN_FRESH_GAIN} s": bool(fresh_gain >= MIN_FRESH_GAIN),
        f"4 [0,40) MAE not worse by more than {BIN0_TOL} s": bin_gain[0] > -BIN0_TOL,
        f"5 early-onset loss not more than {EARLY_TOL:.0f} s": summary["early"]["mean"] <= EARLY_TOL,
    }
    say("\nDecision rule (SO-023 record; check 6, streaming cost, is measured at packaging)")
    say(f"  bin gains (s): " + ", ".join(f"{b} {g:+.2f}" for b, g in zip(s21.BIN_LABELS, bin_gain))
        + "   ([40,90) is reported, not gated; see the record)")
    for k, ok in checks.items():
        say(f"  {'PASS' if ok else 'FAIL'}  {k}")
    summary["rule"] = {k: bool(ok) for k, ok in checks.items()}
    verdict = all(checks.values())
    say(f"  -> {'CANDIDATE: package it (check 6 at packaging)' if verdict else 'NOT a candidate'}")
    summary["candidate"] = verdict

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post,
                                      "seed": args.seed}, name="provenance.json")
    print(f"outputs: {args.out}")
    shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
