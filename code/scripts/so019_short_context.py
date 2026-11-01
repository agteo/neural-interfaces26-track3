"""SO-019: does shorter-term context add information to the SO-016 model (`eeg_time_extra`)?

SO-015 found that the information sits in the present and the last 30 s: `raw_ema30` (60
columns) matched all 105, while the 2 min columns (`ema120`, `rel_base`, `trend`) added nothing.
The SO-008 context has nothing shorter than a 30 s half-life. Same evaluation as SO-012 / SO-015 /
SO-016 (protocols U and S, macro-average, sleeper-level bootstrap, identical boosting settings
and folds; the harness, including the per-fold resume cache, is imported from SO-015). The
control is SO-016's `eeg_time_extra` (227 columns), reproduced to 1e-6.

New causal columns, computed for the 33 aggregate features (the 9 band-power aggregates of
SO-008 and the 24 SO-016 features; per-channel columns get none):

    ema10     exponential moving average, half-life 10 s            (33 columns)
    diff      current value minus its 30 s average (raw - ema30)    (33 columns)
    rollstd   standard deviation over the last 6 windows (30 s),
              NaN-aware, NaN with fewer than 2 valid values         (33 columns)

Variants:

    eeg_time_extra         control (227 columns)
    extra_ema10            control + ema10
    extra_diff             control + diff
    extra_rollstd          control + rollstd
    extra_short_all        control + all three (326 columns): the primary comparison
    extra_no_ema120        control without the 53 `ema120` columns (174 columns): secondary

The rule (checks 1-4 of the SO-019 record, applied to ``extra_short_all``) is printed at the end;
the three single-block variants are attribution only and use family-wise (Bonferroni, 3
comparisons) intervals. ``extra_no_ema120`` was suggested by SO-015 (dropping `ema120` helped by
+0.44, not clear family-wise) and is chosen after seeing that result; it cannot make a candidate.

Usage (after so016_extract_features.py), from 2026-competition:
    python scripts/run.py so019 --test        # tiny settings, scratch output
    python scripts/run.py so019               # CPU only; about 2-3 h; crash-safe (re-run the same command)
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import REPO, default_data_dir  # noqa: E402
from so008_countdown_experiment import EARLY_ONSET_S, causal_features, ema_nan  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402

WIN_S = 5.0
SHORT_HALF_LIFE_S = 10.0
ROLL = 6          # windows (30 s)
BLOCKS = ["ema10", "diff", "rollstd"]


def aggregate_columns(names: list[str]) -> list[int]:
    """The columns that get rel_base / trend in ``causal_features`` (SO-008's aggregates)."""
    return [i for i, n in enumerate(names) if n.startswith(("mean_", "lr_")) or n == "amp_logstd"]


def short_context(rec: np.ndarray, feat: np.ndarray, cols: list[int]):
    """ema10 and rolling std of the aggregate columns, recording by recording (causal)."""
    a = 1 - 0.5 ** (WIN_S / SHORT_HALF_LIFE_S)
    n, k = len(rec), len(cols)
    ema10 = np.full((n, k), np.nan, dtype=feat.dtype)
    rstd = np.full((n, k), np.nan, dtype=feat.dtype)
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(rec)) + 1, [n]])
    for s, e in zip(bounds[:-1], bounds[1:]):
        x = feat[s:e][:, cols]
        ema10[s:e] = ema_nan(x, a)
        pad = np.concatenate([np.full((ROLL - 1, k), np.nan, dtype=x.dtype), x])
        win = np.lib.stride_tricks.sliding_window_view(pad, ROLL, axis=0)  # (len, k, ROLL)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            sd = np.nanstd(win, axis=-1)
        sd[(~np.isnan(win)).sum(-1) < 2] = np.nan
        rstd[s:e] = sd
    return ema10, rstd


def is_ema120(name: str) -> bool:
    return name.endswith("_ema120") and not name.endswith("_minus_ema120")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-019")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check (a few minutes): 1 repeat x 2 folds, 100 bootstrap draws, every 8th "
                        "training window, at most 10 trees, only 4 of the 6 variants; output in "
                        "C:\\bch\\tests\\SO-019, uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.boot = 1, 2, 100
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-019"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, "
              "it is not a result.", flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t), \
        "extra-feature cache does not match the windows (rebuild with so016_extract_features.py --force)"
    extra_names = [str(s) for s in e["names"]]
    X_blk, _, blk_names = causal_features(S.rec, S.t, e["feat"], extra_names)
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    # control = SO-016's eeg_time_extra, columns in the same order
    X_ctrl = np.concatenate([S.X_eeg, S.X_time, X_blk], axis=1)
    assert X_ctrl.shape[1] == 227, X_ctrl.shape

    # the 33 aggregate features: SO-008's 9 and SO-016's 24
    base_agg = aggregate_columns(S.base_names)
    extra_agg = aggregate_columns(extra_names)
    assert len(base_agg) == 9 and len(extra_agg) == 24, (len(base_agg), len(extra_agg))
    n_base, n_extra = len(S.base_names), len(extra_names)
    assert S.X_eeg.shape[1] == 105 and n_base == 29 and n_extra == 24
    raw = np.concatenate([S.feat[:, base_agg], e["feat"][:, extra_agg]], axis=1)
    ema30 = np.concatenate([S.X_eeg[:, n_base + np.array(base_agg)],           # SO-008 context: raw | ema30 | ...
                            X_blk[:, n_extra + np.array(extra_agg)]], axis=1)
    diff = (raw - ema30).astype(np.float32)
    e10_b, sd_b = short_context(S.rec, S.feat, base_agg)
    e10_e, sd_e = short_context(S.rec, e["feat"], extra_agg)
    ema10 = np.concatenate([e10_b, e10_e], axis=1).astype(np.float32)
    rstd = np.concatenate([sd_b, sd_e], axis=1).astype(np.float32)
    new = {"ema10": ema10, "diff": diff, "rollstd": rstd}

    inputs = {"eeg_time_extra": X_ctrl}
    for b in BLOCKS:
        inputs[f"extra_{b}"] = np.concatenate([X_ctrl, new[b]], axis=1)
    inputs["extra_short_all"] = np.concatenate([X_ctrl] + [new[b] for b in BLOCKS], axis=1)
    names_ctrl = list(S.eeg_names) + ["t", "log_t"] + list(blk_names)
    keep_cols = np.array([not is_ema120(n) for n in names_ctrl])
    assert int((~keep_cols).sum()) == 53, int((~keep_cols).sum())
    inputs["extra_no_ema120"] = X_ctrl[:, keep_cols]

    if args.test:
        keep = {"eeg_time_extra", "extra_rollstd", "extra_short_all", "extra_no_ema120"}
        inputs = {v: X for v, X in inputs.items() if v in keep}
    say("SO-019  shorter-term context added to the SO-016 model (eeg_time_extra)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} windows; {args.repeats} x {args.folds}-fold CV "
        f"per protocol; new blocks: " + ", ".join(f"{b} {new[b].shape[1]} cols" for b in BLOCKS)
        + f"; NaN share ema10 {100 * float(np.isnan(ema10).mean()):.2f}%, "
        f"diff {100 * float(np.isnan(diff).mean()):.2f}%, rollstd {100 * float(np.isnan(rstd).mean()):.2f}%")

    res = ab.cv_scores(S, inputs, args.repeats, args.folds, args.seed, say)
    mean = res.mean
    parity: dict = {}
    ref_file = REPO.parent / "experiments" / "results" / "SO-016" / "summary.json"
    if ref_file.exists() and (args.repeats, args.folds, args.seed) == (3, 5, 33):
        ref = json.loads(ref_file.read_text())["absolute"]["eeg_time_extra"]
        u, s = float(mean["U"]["eeg_time_extra"].mean()), float(mean["S"]["eeg_time_extra"][S.eligible].mean())
        for label, got, want in [("unseen", u, ref["unseen"]), ("seen", s, ref["seen"]),
                                 ("macro", (u + s) / 2, ref["macro"])]:
            parity[label] = abs(got - want) < 1e-6
            say(f"PARITY control {label}: {got:.4f} vs {want:.4f} (SO-016) -> {'OK' if parity[label] else 'MISMATCH'}")
        if not all(parity.values()):
            raise SystemExit("parity of the control with SO-016 failed")
    else:
        say("(parity check skipped: it needs the default 3 repeats x 5 folds, seed 33)")
    boot = ab.make_boot(S, args.boot, args.seed)

    summary: dict = {"parity": parity, "absolute": {}, "gain_over_constant": {}, "gain_over_control": {},
                     "bin_mae": {}, "early": {}}
    say("\nW-bMAE in seconds (lower is better)")
    say(f"  {'variant':18s} {'cols':>5s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    for v in ["constant"] + list(inputs):
        u, s = float(mean["U"][v].mean()), float(mean["S"][v][S.eligible].mean())
        summary["absolute"][v] = dict(unseen=u, seen=s, macro=(u + s) / 2)
        summary["bin_mae"][v] = {p: [float(x) for x in res.bins[p][v]] for p in "US"}
        say(f"  {v:18s} {inputs[v].shape[1] if v in inputs else 0:5d} {u:8.2f} {s:8.2f} {(u + s) / 2:8.2f}")

    say("\nGain over the best constant (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'variant':18s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    for v in inputs:
        r = boot(mean["U"]["constant"] - mean["U"][v], mean["S"]["constant"] - mean["S"][v])
        summary["gain_over_constant"][v] = r
        say(f"  {v:18s} {ab.fmt(r)}")
    say("\nGain over the control `eeg_time_extra` (s; positive = the change helps). Single blocks: the "
        "family-wise macro interval (3 comparisons) is the last column.")
    say(f"  {'variant':18s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}   macro, family-wise CI")
    for v in list(inputs)[1:]:
        m = len(BLOCKS) if v.removeprefix("extra_") in BLOCKS else 1
        r = boot(mean["U"]["eeg_time_extra"] - mean["U"][v], mean["S"]["eeg_time_extra"] - mean["S"][v], m)
        summary["gain_over_control"][v] = r
        extra = f"   [{r['macro']['ci_fw'][0]:+6.2f},{r['macro']['ci_fw'][1]:+6.2f}]" if m > 1 else ""
        say(f"  {v:18s} {ab.fmt(r)}{extra}")

    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): W-bMAE change vs the control (s; positive = worse)")
    for v in list(inputs)[1:]:
        d_u = float((mean["U"][v] - mean["U"]["eeg_time_extra"])[S.early].mean())
        d_s = float((mean["S"][v] - mean["S"]["eeg_time_extra"])[S.early & S.eligible].mean())
        summary["early"][v] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
        say(f"  {v:18s} unseen {d_u:+6.2f}  seen {d_s:+6.2f}  mean {(d_u + d_s) / 2:+6.2f}")

    say("\nMAE per true-time bin (s), mean of the two protocols")
    say(f"  {'variant':18s} " + " ".join(f"{b:>10s}" for b in ["[0,40)", "[40,90)", "[90,300)", "[300,600]"]))
    for v in ["constant"] + list(inputs):
        bm = np.mean([summary["bin_mae"][v][p] for p in "US"], axis=0)
        say(f"  {v:18s} " + " ".join(f"{x:10.1f}" for x in bm))

    v = "extra_short_all"
    if v in inputs:
        gc = summary["gain_over_control"][v]
        b = summary["bin_mae"]
        near = [np.mean([b["eeg_time_extra"][p][i] - b[v][p][i] for p in "US"]) for i in (0, 1)]
        checks = {
            "1 macro gain over control, CI above 0 and gain >= 0.3 s":
                gc["macro"]["ci"][0] > 0 and gc["macro"]["gain"] >= 0.3,
            "2 neither group hurt (CI not entirely below 0)": gc["seen"]["ci"][1] >= 0 and gc["unseen"]["ci"][1] >= 0,
            "3 error in [0,40) and [40,90) not worse by more than 0.2 s": all(x > -0.2 for x in near),
            "4 early-onset loss not more than 20 s worse": summary["early"][v]["mean"] <= 20.0,
        }
        say(f"\nDecision rule on {v} (SO-019 record; check 5, streaming cost, is measured at packaging)")
        say(f"  bin gains (s) [0,40) {near[0]:+.2f}, [40,90) {near[1]:+.2f}")
        for k, ok in checks.items():
            say(f"  {'PASS' if ok else 'FAIL'}  {k}")
        summary["rule"] = {k: bool(ok) for k, ok in checks.items()}

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "seed": args.seed})
    say(f"outputs: {args.out}")
    ab.clear_resume(res)


if __name__ == "__main__":
    main()
