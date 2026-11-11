"""SO-022: do waking-sign columns (eye, muscle, movement, alpha occupancy) and "time since the last
sign" columns improve the SO-023 model (``post_n2score``)?

    post_n2score   control: SO-016's 227 columns + the six N2-score columns (233), as SO-023
    n2_prim        control + the six signs, each as its current value and 30 s EMA (12 columns)
    n2_recency     n2_prim + two recency columns per sign (12 more, 24 in all): the primary comparison

The control, the classifier, the inner folds and the random streams are SO-023's, imported or copied
call for call, so repeat 1 of the control must reproduce SO-021's screen (and SO-023's repeat 1)
exactly; the script stops otherwise. Added columns come from ``muse_events_v1.npz``
(``so022_extract_events.py``). The out-of-fold predictions of every variant are saved
(``oof_predictions.npz``) so that the errors can be examined recording by recording.

Stages (the resume cache is shared; stage 2 reuses stage 1's folds):
    python scripts/run.py so022 --screen   # stage 1: repeat 1 only (10 folds)
    python scripts/run.py so022            # stage 2: 3 x 5 folds x 2 protocols
    python scripts/run.py so022 --test     # tiny settings, scratch output, never a result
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
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import REPO, WIN_S, default_data_dir  # noqa: E402
from so008_countdown_experiment import EARLY_ONSET_S, causal_features, ema_nan  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402
from so022_extract_events import SIGN_NAMES, default_events_path  # noqa: E402

CONTROL = "post_n2score"
PRIM = "n2_prim"
RECENCY = "n2_recency"
KEYS = [CONTROL, PRIM, RECENCY, "constant"]
RECENCY_WINDOWS = 12     # 60 s for the "quiet fraction"
SINCE_CAP_S = 600.0

SCREEN_MIN_GAIN = 0.3    # stage 1: n2_recency macro gain on repeat 1
MIN_GAIN = 0.3           # stage 2 check 1
NEAR_TOL = 0.2           # stage 2 check 3: [0,40) and [40,90) MAE not worse by more than this
EARLY_TOL = 20.0         # stage 2 check 4
REPEAT1_TOL = 1e-6


# ------------------------------------------------------------------ new columns
def prim_columns(rec: np.ndarray, feat: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Current value and 30 s EMA of every sign (NaN-skipping, causal), recording by recording."""
    a30 = 1 - 0.5 ** (WIN_S / 30.0)
    ema = np.full_like(feat, np.nan)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(rec)) + 1, [len(rec)]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        ema[a:b] = ema_nan(feat[a:b], a30)
    names = list(SIGN_NAMES) + [f"{n}_ema30" for n in SIGN_NAMES]
    return np.concatenate([feat, ema], axis=1).astype(np.float32), names


def recency_columns(rec: np.ndarray, t: np.ndarray, feat: np.ndarray, thr: np.ndarray):
    """``since_<sign>`` (seconds since the last window that showed the sign; the elapsed time if none yet;
    capped) and ``quiet60_<sign>`` (share of the last <= 12 windows without the sign). A NaN window
    does not show the sign. Rows sorted by recording, then time; every value uses windows up to the row."""
    n, k = feat.shape
    with np.errstate(invalid="ignore"):
        shown = feat >= thr[None, :]  # NaN compares False
    since = np.empty((n, k), np.float32)
    quiet = np.empty((n, k), np.float32)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(rec)) + 1, [n]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        tt = t[a:b].astype(np.float64)
        m = b - a
        cnt = np.arange(1, m + 1)
        for j in range(k):
            sh = shown[a:b, j]
            last = np.maximum.accumulate(np.where(sh, tt, -np.inf))
            since[a:b, j] = np.minimum(np.where(np.isfinite(last), tt - last, tt), SINCE_CAP_S)
            cs = np.cumsum(sh)
            lag = np.concatenate([np.zeros(RECENCY_WINDOWS), cs])[:m]
            quiet[a:b, j] = 1.0 - (cs - lag) / np.minimum(cnt, RECENCY_WINDOWS)
    names = [f"since_{n}" for n in SIGN_NAMES] + [f"quiet60_{n}" for n in SIGN_NAMES]
    return np.concatenate([since, quiet], axis=1), names


def causality_check(S, ev, thr, say) -> None:
    """Truncated streams give the same first rows (no value depends on later windows)."""
    rng = np.random.default_rng([33, 22])
    counts = np.bincount(S.rec, minlength=S.n_rec)
    for r in rng.choice(np.flatnonzero(counts >= 40), size=12, replace=False):
        rows = np.flatnonzero(S.rec == r)
        k0 = 20
        a, _ = recency_columns(S.rec[rows], S.t[rows], ev[rows], thr)
        b, _ = recency_columns(S.rec[rows[:k0]], S.t[rows[:k0]], ev[rows[:k0]], thr)
        pa, _ = prim_columns(S.rec[rows], ev[rows])
        pb, _ = prim_columns(S.rec[rows[:k0]], ev[rows[:k0]])
        if not (np.array_equal(a[:k0], b, equal_nan=True) and np.array_equal(pa[:k0], pb, equal_nan=True)):
            raise SystemExit("causality check failed: a sign column depends on later windows")
    say("CHECK: the first 20 rows of the prim and recency columns of 12 recordings do not change when the "
        "stream is cut after row 20 -> OK")


# ------------------------------------------------------------------ cross-validation
def fold_predictions(S, C, X_ctrl, X_prim, X_rec, fold, k, proto, rep, seed, n_inner, sweep) -> dict:
    """SO-023's fold for ``post_n2score`` (same calls and random streams), plus the two added variants."""
    te_rec = fold == k
    tr_rec = ~te_rec
    tr_pre, te_pre = tr_rec[S.rec], te_rec[S.rec]
    out = {"constant": np.full(int(te_pre.sum()), S.grid[sweep[:, tr_rec].mean(1).argmin()])}

    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])  # as SO-021 / SO-023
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
    base = np.concatenate([X_ctrl, ctx[C["pre_pos"]]], axis=1)
    out[CONTROL] = ab.fit_predict(base, S.y, S.w, tr_pre, te_pre, seed + rep)
    with_prim = np.concatenate([base, X_prim], axis=1)
    out[PRIM] = ab.fit_predict(with_prim, S.y, S.w, tr_pre, te_pre, seed + rep)
    out[RECENCY] = ab.fit_predict(np.concatenate([with_prim, X_rec], axis=1), S.y, S.w, tr_pre, te_pre, seed + rep)
    return out


def resume_key(S, C, X_prim, X_rec, folds, seed, n_inner) -> str:
    h = hashlib.blake2b(digest_size=8)
    h.update(s21.resume_key(S, C, folds, seed, n_inner).encode())
    h.update(repr((SIGN_NAMES, RECENCY_WINDOWS, SINCE_CAP_S, X_prim.shape, X_rec.shape)).encode())
    for arr in (X_prim, X_rec):
        h.update(np.ascontiguousarray(arr).data)
    return h.hexdigest()


def run_cv(S, C, X_ctrl, X_prim, X_rec, repeats, folds, seed, n_inner, cache, say):
    sweep = np.stack([S.scorer.per_recording(np.full_like(S.y, c)) for c in S.grid])
    sc = {p: {v: np.zeros((repeats, S.n_rec)) for v in KEYS} for p in "US"}
    bin_err = {p: {v: np.zeros(4) for v in KEYS} for p in "US"}
    bin_bias = {p: {v: np.zeros(4) for v in KEYS} for p in "US"}
    oof_store: dict[str, np.ndarray] = {}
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
                    chunk = fold_predictions(S, C, X_ctrl, X_prim, X_rec, fold, k, proto, rep, seed, n_inner, sweep)
                    ab.save_chunk(path, chunk)
                    if first is None:
                        first = time.time() - t0
                        say(f"  timing: one outer fold (3 regressors + {n_inner + 1} classifiers) took {first:.0f} s; "
                            f"{2 * folds * repeats} folds are about {2 * folds * repeats * first / 60:.0f} min")
                for v in KEYS:
                    oof[v][te_pre] = chunk[v]
                say(f"  repeat {rep + 1}/{repeats} protocol {proto} fold {k + 1}/{folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
            held = np.ones(len(S.y), bool) if proto == "U" else S.eligible[S.rec]
            for v in KEYS:
                sc[proto][v][rep] = S.scorer.per_recording(oof[v])
                err = oof[v] - S.y
                bin_err[proto][v] += np.array([np.abs(err)[held & (S.bin_idx == b)].mean() for b in range(4)])
                bin_bias[proto][v] += np.array([err[held & (S.bin_idx == b)].mean() for b in range(4)])
                oof_store[f"{proto}_{v}_r{rep + 1}"] = oof[v].astype(np.float32)
    bins = {p: {v: b / repeats for v, b in d.items()} for p, d in bin_err.items()}
    bias = {p: {v: b / repeats for v, b in d.items()} for p, d in bin_bias.items()}
    return sc, bins, bias, oof_store, first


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
    parser.add_argument("--events", type=Path, default=default_events_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-022")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--screen", action="store_true", help="stage 1: repeat 1 only")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 1 repeat x 2 folds, 2 inner folds, 100 bootstrap draws, every 8th "
                        "training window, at most 10 trees; output in C:\\bch\\tests\\SO-022")
    args = parser.parse_args()
    if args.screen:
        args.repeats = 1
    if args.test:
        args.repeats, args.folds, args.inner, args.boot = 1, 2, 2, 100
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-022"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    for path, how in ((args.post, "so021_extract_postonset.py"), (args.events, "so022_extract_events.py")):
        if not path.exists():
            raise SystemExit(f"{path} not found: run `python scripts\\{how}` first")
    full = (args.folds, args.seed, args.inner) == (5, 33, 5) and not args.test
    suffix = "-screen" if args.screen else ""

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

    v = np.load(args.events, allow_pickle=False)
    assert np.array_equal(v["rec"], S.rec) and np.allclose(v["t"], S.t) and np.allclose(v["y"], S.y), \
        "events cache does not match the windows (rebuild with so022_extract_events.py --force)"
    assert [str(x) for x in v["names"]] == SIGN_NAMES
    ev, thr = v["feat"], v["thresholds"]
    X_prim, _ = prim_columns(S.rec, ev)
    X_rec, _ = recency_columns(S.rec, S.t, ev, thr)

    say(f"SO-022  waking signs and recency on the SO-023 model ({'test' if args.test else 'screen' if args.screen else 'full'} run)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} pre-onset windows; {args.repeats} x {args.folds}-fold CV "
        f"per protocol, {args.inner} inner folds; added columns: {X_prim.shape[1]} (prim) + {X_rec.shape[1]} (recency)")
    say("thresholds (first-minute medians): " + ", ".join(f"{n} {x:.3f}" for n, x in zip(SIGN_NAMES, thr)))
    causality_check(S, ev, thr, say)

    cache = ab.RESUME_ROOT / ("so022_" + resume_key(S, C, X_prim, X_rec, args.folds, args.seed, args.inner))
    cache.mkdir(parents=True, exist_ok=True)
    say(f"\nresume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds already saved "
        "(re-run the same command after a freeze to continue; stage 2 reuses stage 1)")
    sc, bins, bias, oof_store, first = run_cv(S, C, X_ctrl, X_prim, X_rec, args.repeats, args.folds, args.seed,
                                             args.inner, cache, say)
    all_reps = list(range(args.repeats))
    mean = {p: {k: a.mean(0) for k, a in d.items()} for p, d in sc.items()}
    summary: dict = {"fold_seconds": first, "stage": "screen" if args.screen else "full", "checks_of_reproduction": {}}

    ref21 = REPO.parent / "experiments" / "results" / "SO-021" / "summary-screen.json"
    if full and ref21.exists():
        r21 = json.loads(ref21.read_text())["absolute"][CONTROL]
        got = macro_of(S, sc, CONTROL, [0])
        for g in ("unseen", "seen", "macro"):
            ok = abs(got[g] - r21[g]) < REPEAT1_TOL
            summary["checks_of_reproduction"][f"repeat1_{g}"] = ok
            say(f"REPEAT 1 control {g}: {got[g]:.4f} vs {r21[g]:.4f} (SO-021 screen / SO-023) -> {'OK' if ok else 'MISMATCH'}")
        if not all(summary["checks_of_reproduction"].values()):
            raise SystemExit("reproduction check failed: the control is not SO-023's post_n2score")
    else:
        say("(reproduction check runs only on the full-size settings: 5 folds, 5 inner folds, seed 33)")

    boot = ab.make_boot(S, args.boot, args.seed)
    say("\nW-bMAE in seconds (lower is better), all repeats of this run")
    say(f"  {'variant':16s} {'cols':>5s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    summary["absolute"] = {}
    cols = {"constant": 0, CONTROL: 233, PRIM: 233 + X_prim.shape[1], RECENCY: 233 + X_prim.shape[1] + X_rec.shape[1]}
    for k in ("constant", CONTROL, PRIM, RECENCY):
        a = macro_of(S, sc, k, all_reps)
        summary["absolute"][k] = a
        say(f"  {k:16s} {cols[k]:5d} {a['unseen']:8.2f} {a['seen']:8.2f} {a['macro']:8.2f}")
    say("\nPer repeat, macro (control / n2_prim / n2_recency)")
    summary["per_repeat"] = []
    for r in all_reps:
        c, p, n = (macro_of(S, sc, k, [r])["macro"] for k in (CONTROL, PRIM, RECENCY))
        summary["per_repeat"].append(dict(control=c, prim=p, recency=n))
        say(f"  repeat {r + 1}: {c:7.2f} / {p:7.2f} / {n:7.2f}   (gains {c - p:+.2f} / {c - n:+.2f})")

    say("\nGain over the control `post_n2score` (s; positive = better), 95% sleeper-level bootstrap CI; "
        "second line: family-wise (2 comparisons)")
    say(f"  {'comparison':22s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    g_prim = boot(mean["U"][CONTROL] - mean["U"][PRIM], mean["S"][CONTROL] - mean["S"][PRIM], m=2)
    g_rec = boot(mean["U"][CONTROL] - mean["U"][RECENCY], mean["S"][CONTROL] - mean["S"][RECENCY], m=2)
    g_mech = boot(mean["U"][PRIM] - mean["U"][RECENCY], mean["S"][PRIM] - mean["S"][RECENCY])
    summary.update(gain_prim=g_prim, gain_recency=g_rec, gain_mechanism=g_mech)
    for name, g in (("n2_prim vs control", g_prim), ("n2_recency vs control", g_rec)):
        say(f"  {name:22s} {ab.fmt(g)}")
        say(f"  {'  (family-wise)':22s} {ab.fmt(g, 'ci_fw')}")
    say(f"  {'recency vs prim':22s} {ab.fmt(g_mech)}   <- mechanism: recency alone")

    d_u = float((mean["U"][RECENCY] - mean["U"][CONTROL])[S.early].mean())
    d_s = float((mean["S"][RECENCY] - mean["S"][CONTROL])[S.early & S.eligible].mean())
    summary["early"] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): n2_recency change vs control "
        f"(positive = worse) unseen {d_u:+.2f}  seen {d_s:+.2f}  mean {(d_u + d_s) / 2:+.2f}")

    say("\nMAE per true-time bin (s), mean of the two protocols")
    say(f"  {'variant':16s} " + " ".join(f"{b:>10s}" for b in s21.BIN_LABELS))
    summary["bin_mae"] = {}
    for k in ("constant", CONTROL, PRIM, RECENCY):
        bm = np.mean([bins[p][k] for p in "US"], axis=0)
        summary["bin_mae"][k] = [float(x) for x in bm]
        say(f"  {k:16s} " + " ".join(f"{x:10.1f}" for x in bm))
    say("\nMean signed error per true-time bin (prediction minus truth, s; positive = predicts too far from onset)")
    summary["bin_bias"] = {}
    for k in (CONTROL, PRIM, RECENCY):
        bb = np.mean([bias[p][k] for p in "US"], axis=0)
        summary["bin_bias"][k] = [float(x) for x in bb]
        say(f"  {k:16s} " + " ".join(f"{x:+10.1f}" for x in bb))
    bin_gain = [summary["bin_mae"][CONTROL][i] - summary["bin_mae"][RECENCY][i] for i in range(4)]
    summary["bin_gain"] = bin_gain

    if args.screen:
        ok = g_rec["macro"]["gain"] >= SCREEN_MIN_GAIN
        say(f"\nSTAGE 1 screen (repeat 1): n2_recency macro gain {g_rec['macro']['gain']:+.2f} s (need >= {SCREEN_MIN_GAIN})")
        say(f"  -> {'CONTINUE to stage 2 (repeats 2-3)' if ok else 'STOP: record the screen as the result'}")
        summary["rule"] = {"screen": bool(ok)}
        summary["candidate"] = None
    else:
        checks = {
            f"1 n2_recency macro gain CI above 0 and gain >= {MIN_GAIN} s":
                g_rec["macro"]["ci"][0] > 0 and g_rec["macro"]["gain"] >= MIN_GAIN,
            "2 neither group hurt (CI not entirely below 0)": g_rec["seen"]["ci"][1] >= 0 and g_rec["unseen"]["ci"][1] >= 0,
            f"3 [0,40) and [40,90) MAE not worse by more than {NEAR_TOL} s": min(bin_gain[0], bin_gain[1]) > -NEAR_TOL,
            f"4 early-onset loss not more than {EARLY_TOL:.0f} s": summary["early"]["mean"] <= EARLY_TOL,
        }
        say("\nDecision rule (SO-022 record; check 5, streaming cost, is measured at packaging)")
        say("  bin gains (s): " + ", ".join(f"{b} {g:+.2f}" for b, g in zip(s21.BIN_LABELS, bin_gain)))
        for k, ok in checks.items():
            say(f"  {'PASS' if ok else 'FAIL'}  {k}")
        verdict = all(checks.values())
        mech = g_mech["macro"]["ci"][0] > 0
        say(f"  mechanism (reported, not part of the rule): recency over prim "
            f"{'has an interval above 0' if mech else 'includes 0 or is negative'}")
        say(f"  -> {'CANDIDATE: package it (check 5 at packaging)' if verdict else 'NOT a candidate'}")
        summary["rule"] = {k: bool(ok) for k, ok in checks.items()}
        summary["mechanism_recency_over_prim_ci_above_0"] = bool(mech)
        summary["candidate"] = verdict

    (args.out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    (args.out / f"report{suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / f"oof_predictions{suffix}.npz", rec=S.rec, t=S.t, y=S.y,
                        **{k: a for k, a in oof_store.items()})
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post,
                                      "events": args.events, "seed": args.seed}, name=f"provenance{suffix}.json")
    print(f"outputs: {args.out}")
    if not args.screen:
        shutil.rmtree(cache, ignore_errors=True)  # the screen keeps its folds for stage 2


if __name__ == "__main__":
    main()
