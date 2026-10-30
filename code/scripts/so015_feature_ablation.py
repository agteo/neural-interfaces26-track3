"""SO-015: which parts of the SO-008 feature set carry the information? (feature-family ablation)

The control is ``eeg_time`` (105 causal band-power columns + the two time columns), evaluated
with the SO-012 protocols: U (unseen: 3 x 5-fold subject-grouped CV, SO-008's fold stream) and
S (seen: recording-grouped CV, a sleeper's recordings in different folds), macro-averaged as
the sealed score is, with a sleeper-level cluster bootstrap. Every variant uses identical
boosting settings, weights and folds; only the input columns change.

The 105 columns are partitioned three ways (every partition covers all 105 columns):

    context  raw (instantaneous) | ema30 | ema120 | rel_base (minus first-minute baseline) | trend
    channel  temporal (TP9, TP10) | frontal (AF7, AF8) | aggregate (channel means, ratios, amplitude)
    band     delta | theta | alpha | sigma | beta | ratio_amp (the three log-ratios + amplitude)

Variants: ``drop_<family>`` removes one family (14 variants); ``only_raw`` and ``raw_ema30``
keep only the instantaneous columns, respectively those plus the 30 s averages (to see how
much the long memory and baseline-relative columns add). The two time columns are always kept.

This module also holds the evaluation harness (``load_setup``, ``cv_scores``, ``make_boot``)
that SO-016 imports.

Usage (after so008_extract_features.py), from 2026-competition, .venv active:
    python scripts/run.py so015 --test        # tiny settings, a few minutes
    python scripts/run.py so015               # CPU only; about 3 h (estimate: 17 variants x 30 fits)

Crash-safe: every finished fold is saved under C:\\bch\\resume\\<fingerprint>; after a freeze or
shutdown run the identical command again and it continues (see ``cv_scores``, docs/06).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import (CAP_S, EDGES, REPO, Scorer, build_windows,  # noqa: E402
                                   default_data_dir, load_sessions)
from so008_countdown_experiment import EARLY_ONSET_S, causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so012_seen_unseen import PARAMS, seen_folds  # noqa: E402

TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"
RESUME_ROOT = TEST_ROOT.parent / "resume"  # saved folds of interrupted runs (docs/06)
FAST = {"step": 1, "iter_cap": None}  # `--test` shrinks the training cost only
SUFFIX = re.compile(r"(_ema30_minus_ema120|_minus_baseline|_ema120|_ema30)$")
BANDS = ("delta", "theta", "alpha", "sigma", "beta")


# ------------------------------------------------------------------ harness
def fit_predict(X, y, w, train, test, seed):
    params = dict(PARAMS)
    if FAST["iter_cap"]:
        params["max_iter"] = min(params["max_iter"], FAST["iter_cap"])
    idx = np.flatnonzero(train)[:: FAST["step"]]
    model = HistGradientBoostingRegressor(**params, random_state=seed)
    model.fit(X[idx], y[idx], sample_weight=w[idx] / w[idx].mean())
    return np.clip(model.predict(X[test]), 0.0, CAP_S)


def load_setup(data, features) -> SimpleNamespace:
    """Sessions, windows, cached features, control matrix and the helpers every script needs."""
    sessions = load_sessions(data)
    win = build_windows(sessions)
    rec, t, y = win["rec"], win["t"], win["y"]
    z = np.load(features, allow_pickle=False)
    assert np.array_equal(z["rec"], rec) and np.allclose(z["t"], t) and np.allclose(z["y"], y)
    names = [str(s) for s in z["names"]]
    X_eeg, X_time, eeg_names = causal_features(rec, t, z["feat"], names)
    scorer = Scorer(win, len(sessions))
    subj_names = np.array(sorted(sessions["subject"].unique()))
    subject_idx = np.searchsorted(subj_names, sessions["subject"].to_numpy())
    per_subject = np.bincount(subject_idx)
    onset = sessions["n2_onset"].to_numpy(dtype=float)
    return SimpleNamespace(
        sessions=sessions, n_rec=len(sessions), rec=rec, t=t, y=y, w=scorer.coef, scorer=scorer,
        feat=z["feat"], base_names=names, X_eeg=X_eeg, X_time=X_time, eeg_names=eeg_names,
        subject_idx=subject_idx, n_sub=len(subj_names), per_subject=per_subject,
        eligible=per_subject[subject_idx] >= 2, early=onset <= EARLY_ONSET_S,
        is_train=(sessions["split"] == "train").to_numpy(),
        is_test=(sessions["split"] == "test").to_numpy(),
        bin_idx=np.digitize(y, EDGES[1:-1]), grid=np.arange(0.0, CAP_S + 1.0))


def resume_key(S, inputs: dict, repeats: int, folds: int, seed: int) -> str:
    """Fingerprint of everything a saved fold depends on; any change gives a new cache folder."""
    h = hashlib.blake2b(digest_size=8)
    h.update(repr((repeats, folds, seed, sorted(PARAMS.items()), FAST["step"], FAST["iter_cap"])).encode())
    for arr in (S.y, S.w, S.rec, S.subject_idx):
        h.update(np.ascontiguousarray(arr).data)
    for v, X in inputs.items():
        h.update(v.encode())
        h.update(repr(X.shape).encode())
        h.update(np.ascontiguousarray(X).data)
    return h.hexdigest()


def load_chunk(path: Path, keys: list[str], n: int) -> dict | None:
    """A saved fold, or None if it is missing, unreadable (killed mid-write) or the wrong shape."""
    try:
        with np.load(path, allow_pickle=False) as z:
            chunk = {k: z[k] for k in keys}
    except Exception:
        return None
    return chunk if all(len(a) == n for a in chunk.values()) else None


def save_chunk(path: Path, chunk: dict) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")  # temp file + atomic rename: a kill cannot corrupt a saved fold
    np.savez(tmp, **chunk)
    os.replace(tmp, path)


def clear_resume(res) -> None:
    """Delete the resume cache once the report is written (so a finished run cannot be reused by mistake)."""
    if getattr(res, "resume_dir", None) is not None:
        shutil.rmtree(res.resume_dir, ignore_errors=True)


def cv_scores(S, inputs: dict, repeats: int, folds: int, seed: int, say, resume: bool = True) -> SimpleNamespace:
    """Both protocols for every variant in ``inputs`` (name -> matrix) and the best constant.

    Crash-safe: after every (repeat, protocol, fold) the predictions of all variants are saved to
    ``RESUME_ROOT/<fingerprint>/``. Re-running the identical command skips the saved folds and gives
    the same numbers as an uninterrupted run (the fold streams are drawn exactly as before). At most
    one fold of work (all variants) is lost to a freeze. Call ``clear_resume(res)`` after the report."""
    sweep = np.stack([S.scorer.per_recording(np.full_like(S.y, c)) for c in S.grid])
    rng_u = np.random.default_rng(seed)         # exactly SO-008's fold stream
    rng_s = np.random.default_rng([seed, 12])   # SO-012's seen-protocol folds
    keys = list(inputs) + ["constant"]
    sc = {p: {v: np.zeros((repeats, S.n_rec)) for v in keys} for p in "US"}
    bin_err = {p: {v: np.zeros(4) for v in keys} for p in "US"}
    cache = None
    if resume:
        cache = RESUME_ROOT / resume_key(S, inputs, repeats, folds, seed)
        cache.mkdir(parents=True, exist_ok=True)
        done = len(list(cache.glob("r*_f*.npz"))) - len(list(cache.glob("*.tmp.npz")))
        say(f"resume cache {cache}: {done} of {repeats * 2 * folds} folds already saved "
            "(re-run the same command after a freeze to continue)")
    started = time.time()
    for rep in range(repeats):
        fold_of_subject = np.empty(S.n_sub, int)
        fold_of_subject[rng_u.permutation(S.n_sub)] = np.arange(S.n_sub) % folds
        fold_sets = {"U": fold_of_subject[S.subject_idx],
                     "S": seen_folds(S.subject_idx, S.eligible, folds, rng_s)}
        for proto in "US":
            fold = fold_sets[proto]
            oof = {v: np.zeros(len(S.y)) for v in keys}
            for k in range(folds):
                te_rec = fold == k
                tr_w, te_w = (~te_rec)[S.rec], te_rec[S.rec]
                n_te = int(te_w.sum())
                path = cache / f"r{rep}_{proto}_f{k}.npz" if cache is not None else None
                chunk = load_chunk(path, keys, n_te) if path is not None else None
                cached = chunk is not None
                if chunk is None:
                    chunk = {"constant": np.full(n_te, S.grid[sweep[:, ~te_rec].mean(1).argmin()])}
                    for v, X in inputs.items():
                        chunk[v] = fit_predict(X, S.y, S.w, tr_w, te_w, seed + rep)
                    if path is not None:
                        save_chunk(path, chunk)
                for v in keys:
                    oof[v][te_w] = chunk[v]
                say(f"  repeat {rep + 1}/{repeats} protocol {proto} fold {k + 1}/{folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
            held = np.ones(len(S.y), bool) if proto == "U" else S.eligible[S.rec]
            for v in keys:
                sc[proto][v][rep] = S.scorer.per_recording(oof[v])
                err = np.abs(oof[v] - S.y)
                bin_err[proto][v] += np.array([err[held & (S.bin_idx == b)].mean() for b in range(4)])
    mean = {p: {v: s.mean(0) for v, s in d.items()} for p, d in sc.items()}
    bins = {p: {v: b / repeats for v, b in d.items()} for p, d in bin_err.items()}
    return SimpleNamespace(mean=mean, bins=bins, resume_dir=cache)


def make_boot(S, n_boot: int, seed: int):
    """Sleeper-level cluster bootstrap of per-recording differences (positive = better)."""
    rng = np.random.default_rng([seed, 13])
    n_all = S.per_subject.astype(float)
    n_seen = np.bincount(S.subject_idx, weights=S.eligible.astype(float), minlength=S.n_sub)
    draws = rng.integers(0, S.n_sub, (n_boot, S.n_sub))
    cnt = np.stack([np.bincount(row, minlength=S.n_sub) for row in draws]).astype(float)

    def boot(d_u, d_s, m: int = 1):
        """Gains and 95% intervals; ``ci_fw`` is Bonferroni-adjusted for ``m`` comparisons."""
        s_u = np.bincount(S.subject_idx, weights=d_u, minlength=S.n_sub)
        s_s = np.bincount(S.subject_idx, weights=d_s * S.eligible, minlength=S.n_sub)
        g_u, g_s = float(d_u.mean()), float(d_s[S.eligible].mean())
        b_u, b_s = cnt @ s_u / (cnt @ n_all), cnt @ s_s / (cnt @ n_seen)
        a = 100 * 0.05 / m / 2
        out = {}
        for key, point, draw in [("unseen", g_u, b_u), ("seen", g_s, b_s),
                                 ("macro", (g_u + g_s) / 2, (b_u + b_s) / 2)]:
            out[key] = dict(gain=float(point), ci=[float(x) for x in np.percentile(draw, [2.5, 97.5])],
                            ci_fw=[float(x) for x in np.percentile(draw, [a, 100 - a])])
        return out

    return boot


def fmt(res, which="ci") -> str:
    return " ".join(f"{res[k]['gain']:+6.2f} [{res[k][which][0]:+6.2f},{res[k][which][1]:+6.2f}]".rjust(22)
                    for k in ("unseen", "seen", "macro"))


def check_parity(S, mean, say, repeats, folds, seed) -> dict:
    """The control must reproduce SO-008 (unseen) and SO-012 (seen, macro) to 1e-6."""
    ref8 = REPO.parent / "experiments" / "results" / "SO-008" / "summary.json"
    ref12 = REPO.parent / "experiments" / "results" / "SO-012" / "summary.json"
    if not (ref8.exists() and ref12.exists() and (repeats, folds, seed) == (3, 5, 33)):
        say("(parity check skipped: it needs the default 3 repeats x 5 folds, seed 33)")
        return {}
    u, s = float(mean["U"]["eeg_time"].mean()), float(mean["S"]["eeg_time"][S.eligible].mean())
    r8 = json.loads(ref8.read_text())["cv"]["hgb_eeg_time"]["wbmae"]
    r12 = json.loads(ref12.read_text())["absolute"]["eeg_time"]
    parity = {}
    for label, got, ref in [("unseen (SO-008)", u, r8), ("unseen (SO-012)", u, r12["unseen"]),
                            ("seen", s, r12["seen"]), ("macro", (u + s) / 2, r12["macro"])]:
        parity[label] = abs(got - ref) < 1e-6
        say(f"PARITY control {label}: {got:.4f} vs {ref:.4f} -> {'OK' if parity[label] else 'MISMATCH'}")
    if not all(parity.values()):
        raise SystemExit("parity of the control with SO-008 / SO-012 failed")
    return parity


# ------------------------------------------------------------------ families
def column_families(eeg_names: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Three disjoint partitions of the causal columns: context, channel, band."""
    ctx, chan, band = [], [], []
    for n in eeg_names:
        if n.endswith("_ema30_minus_ema120"):
            ctx.append("trend")
        elif n.endswith("_minus_baseline"):
            ctx.append("rel_base")
        elif n.endswith("_ema120"):
            ctx.append("ema120")
        elif n.endswith("_ema30"):
            ctx.append("ema30")
        else:
            ctx.append("raw")
        base = SUFFIX.sub("", n)
        if base.startswith(("TP9_", "TP10_")):
            chan.append("temporal")
        elif base.startswith(("AF7_", "AF8_")):
            chan.append("frontal")
        else:
            chan.append("aggregate")
        last = base.split("_")[-1]
        band.append(last if (base.startswith(("TP9_", "TP10_", "AF7_", "AF8_", "mean_"))
                             and last in BANDS) else "ratio_amp")
    fams = {"context": np.array(ctx), "channel": np.array(chan), "band": np.array(band)}
    for view, labels in fams.items():
        assert len(labels) == len(eeg_names), view
    return {view: {name: labels == name for name in dict.fromkeys(labels)}
            for view, labels in fams.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-015")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check (a few minutes): 1 repeat x 2 folds, 100 bootstrap draws, every 8th "
                        "training window, at most 10 trees, only 5 of the 17 variants; output in "
                        "C:\\bch\\tests\\SO-015, uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.boot = 1, 2, 100
        FAST.update(step=8, iter_cap=10)
        args.out = TEST_ROOT / "SO-015"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, "
              "it is not a result.", flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)

    S = load_setup(args.data, args.features)
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    fam = column_families(S.eeg_names)
    X_ctrl = np.concatenate([S.X_eeg, S.X_time], axis=1)
    inputs = {"eeg_time": X_ctrl}
    kind = {"eeg_time": "control"}
    for view, groups in fam.items():
        for name, mask in groups.items():
            v = f"drop_{name}"
            inputs[v] = np.concatenate([S.X_eeg[:, ~mask], S.X_time], axis=1)
            kind[v] = "drop"
    raw, ema30 = fam["context"]["raw"], fam["context"]["ema30"]
    inputs["only_raw"] = np.concatenate([S.X_eeg[:, raw], S.X_time], axis=1)
    inputs["raw_ema30"] = np.concatenate([S.X_eeg[:, raw | ema30], S.X_time], axis=1)
    kind.update(only_raw="keep", raw_ema30="keep")

    if args.test:
        keep = {"eeg_time", "drop_ema120", "drop_frontal", "drop_sigma", "only_raw"}
        inputs = {v: X for v, X in inputs.items() if v in keep}
    say("SO-015  feature-family ablation of the SO-008 EEG + time model")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} windows; {args.repeats} x {args.folds}-fold CV "
        f"per protocol; {len(inputs)} variants")
    for view, groups in fam.items():
        say(f"  {view:8s} " + ", ".join(f"{n} {int(m.sum())}" for n, m in groups.items())
            + f"  (total {sum(int(m.sum()) for m in groups.values())})")

    res = cv_scores(S, inputs, args.repeats, args.folds, args.seed, say)
    parity = check_parity(S, res.mean, say, args.repeats, args.folds, args.seed)
    boot = make_boot(S, args.boot, args.seed)
    mean = res.mean
    drops = [v for v in inputs if kind[v] == "drop"]

    summary: dict = {"parity": parity, "families": {v: {n: int(m.sum()) for n, m in g.items()}
                                                    for v, g in fam.items()},
                     "absolute": {}, "gain_over_control": {}, "bin_mae": {}, "verdict": {}}
    say("\nW-bMAE in seconds (lower is better)")
    say(f"  {'variant':18s} {'cols':>5s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    for v in ["constant"] + list(inputs):
        u, s = float(mean["U"][v].mean()), float(mean["S"][v][S.eligible].mean())
        summary["absolute"][v] = dict(unseen=u, seen=s, macro=(u + s) / 2)
        cols = inputs[v].shape[1] if v in inputs else 0
        say(f"  {v:18s} {cols:5d} {u:8.2f} {s:8.2f} {(u + s) / 2:8.2f}")
        summary["bin_mae"][v] = {p: [float(x) for x in res.bins[p][v]] for p in "US"}

    say("\nGain of the reduced model over the full model `eeg_time` (s; positive = REMOVING the "
        "family helps, negative = it carries information)")
    say(f"  {'variant':18s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}   macro, family-wise CI "
        f"({len(drops)} drops)")
    for v in drops + [k for k in ("only_raw", "raw_ema30") if k in inputs]:
        m = len(drops) if kind[v] == "drop" else 1
        r = boot(mean["U"]["eeg_time"] - mean["U"][v], mean["S"]["eeg_time"] - mean["S"][v], m)
        summary["gain_over_control"][v] = r
        if kind[v] == "drop":
            lo, hi = r["macro"]["ci_fw"]
            verdict = ("essential (dropping hurts)" if hi < 0 else
                       "harmful (dropping helps)" if lo > 0 else "no clear effect")
            summary["verdict"][v] = verdict
            say(f"  {v:18s} {fmt(r)}   [{lo:+6.2f},{hi:+6.2f}] {verdict}")
        else:
            say(f"  {v:18s} {fmt(r)}")

    say("\nRule (written in the SO-015 record): a family is 'essential' if the family-wise "
        "interval of the macro gain lies entirely below 0, 'harmful' if entirely above 0, "
        "otherwise there is no clear effect. Harmful families are removed together in one later "
        "experiment; nothing is accepted here.")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        make_figure(args.out / "ablation.png", summary, drops)
        say(f"figure: {args.out / 'ablation.png'}")
    except Exception as error:
        say(f"figure skipped ({error!r})")
    write_provenance(args.out, extra={"features": args.features, "seed": args.seed})
    say(f"outputs: {args.out}")
    clear_resume(res)


def make_figure(path, summary, drops) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, muted, blue = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#2a78d6"
    fig, ax = plt.subplots(figsize=(7.6, 0.34 * len(drops) + 1.6), facecolor=surface)
    ax.set_facecolor(surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=ink2, labelsize=9)
    ys = np.arange(len(drops))[::-1]
    for y, v in zip(ys, drops):
        r = summary["gain_over_control"][v]["macro"]
        ax.errorbar(r["gain"], y, xerr=[[r["gain"] - r["ci_fw"][0]], [r["ci_fw"][1] - r["gain"]]],
                    fmt="o", color=blue, capsize=3, linewidth=1.8, markeredgecolor=surface)
    ax.axvline(0, color=muted, linewidth=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(drops, color=ink2, fontsize=9)
    ax.set_xlabel("macro gain of the reduced model over the full model, s (negative = family needed); "
                  "bars: family-wise 95% CI", color=ink2, fontsize=8)
    ax.set_title("What happens when one feature family is removed", loc="left", color=ink, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=surface, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
