"""SO-016 step 2: do richer per-window features add information the band-power set lacks?

Same evaluation as SO-012 / SO-013 (protocols U and S, macro-average, sleeper-level
bootstrap, identical boosting settings and folds; the harness is imported from SO-015). The
new features come from ``so016_extract_features.py`` and get the SO-008 causal context
(EMAs at 30 s and 120 s, minus first-minute baseline, trend) through ``causal_features``.

    eeg_time               control: 105 causal columns + 2 time columns
    eeg_time_finebands     control + the fine-band block (9 features x 5 context columns)
    eeg_time_shape         control + spectral edge / slope / entropy / Hjorth
    eeg_time_burst         control + burstiness of delta, alpha and sigma
    eeg_time_hemi          control + left-right asymmetries and correlations
    eeg_time_extra         control + all four blocks (the primary comparison)
    extra_only             the new blocks alone + the time columns

The rule (checks 1-4 of SO-013, applied to ``eeg_time_extra``) is printed at the end; the four
single-block variants are attribution only and use family-wise (Bonferroni, 4 comparisons)
intervals.

Usage (after so008_extract_features.py and so016_extract_features.py), from 2026-competition:
    python scripts/run.py so016 --test        # tiny settings, scratch output
    python scripts/run.py so016               # CPU only; about 1.5 h (estimate: 7 variants x 30 fits)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import REPO, default_data_dir  # noqa: E402
from so008_countdown_experiment import EARLY_ONSET_S, causal_features  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path, family_of  # noqa: E402

BLOCKS = ["finebands", "shape", "burst", "hemi"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-016")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check (a few minutes): 1 repeat x 2 folds, 100 bootstrap draws, every 8th "
                        "training window, at most 10 trees, only 4 of the 7 variants; output in "
                        "C:\\bch\\tests\\SO-016, uncommitted allowed")
    args = parser.parse_args()
    if args.test:
        args.repeats, args.folds, args.boot = 1, 2, 100
        ab.FAST.update(step=8, iter_cap=10)
        args.out = ab.TEST_ROOT / "SO-016"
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
    block_of = np.array([family_of(ab.SUFFIX.sub("", n)) for n in blk_names])
    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    X_ctrl = np.concatenate([S.X_eeg, S.X_time], axis=1)
    inputs = {"eeg_time": X_ctrl}
    for b in BLOCKS:
        inputs[f"eeg_time_{b}"] = np.concatenate([X_ctrl, X_blk[:, block_of == b]], axis=1)
    inputs["eeg_time_extra"] = np.concatenate([X_ctrl, X_blk], axis=1)
    inputs["extra_only"] = np.concatenate([X_blk, S.X_time], axis=1)

    if args.test:
        keep = {"eeg_time", "eeg_time_shape", "eeg_time_extra", "extra_only"}
        inputs = {v: X for v, X in inputs.items() if v in keep}
    say("SO-016  richer per-window features added to the SO-008 EEG + time model")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} windows; {args.repeats} x {args.folds}-fold CV "
        f"per protocol; new blocks: " + ", ".join(f"{b} {int((block_of == b).sum())} cols" for b in BLOCKS)
        + f" ({X_blk.shape[1]} total); NaN share of the new features {100 * float(np.isnan(e['feat']).mean()):.2f}%")

    res = ab.cv_scores(S, inputs, args.repeats, args.folds, args.seed, say)
    mean = res.mean
    parity = ab.check_parity(S, mean, say, args.repeats, args.folds, args.seed)
    boot = ab.make_boot(S, args.boot, args.seed)

    summary: dict = {"parity": parity, "absolute": {}, "gain_over_constant": {}, "gain_over_control": {},
                     "bin_mae": {}, "early": {}}
    say("\nW-bMAE in seconds (lower is better)")
    say(f"  {'variant':20s} {'cols':>5s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    for v in ["constant"] + list(inputs):
        u, s = float(mean["U"][v].mean()), float(mean["S"][v][S.eligible].mean())
        summary["absolute"][v] = dict(unseen=u, seen=s, macro=(u + s) / 2)
        summary["bin_mae"][v] = {p: [float(x) for x in res.bins[p][v]] for p in "US"}
        say(f"  {v:20s} {inputs[v].shape[1] if v in inputs else 0:5d} {u:8.2f} {s:8.2f} {(u + s) / 2:8.2f}")

    say("\nGain over the best constant (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'variant':20s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    for v in inputs:
        r = boot(mean["U"]["constant"] - mean["U"][v], mean["S"]["constant"] - mean["S"][v])
        summary["gain_over_constant"][v] = r
        say(f"  {v:20s} {ab.fmt(r)}")
    say("\nGain over the control `eeg_time` (s; positive = the new features help). Single blocks: "
        "the family-wise macro interval (4 comparisons) is the last column.")
    say(f"  {'variant':20s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}   macro, family-wise CI")
    for v in list(inputs)[1:]:
        m = len(BLOCKS) if v.removeprefix("eeg_time_") in BLOCKS else 1
        r = boot(mean["U"]["eeg_time"] - mean["U"][v], mean["S"]["eeg_time"] - mean["S"][v], m)
        summary["gain_over_control"][v] = r
        extra = f"   [{r['macro']['ci_fw'][0]:+6.2f},{r['macro']['ci_fw'][1]:+6.2f}]" if m > 1 else ""
        say(f"  {v:20s} {ab.fmt(r)}{extra}")

    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): W-bMAE change vs the control (s; positive = worse)")
    for v in list(inputs)[1:]:
        d_u = float((mean["U"][v] - mean["U"]["eeg_time"])[S.early].mean())
        d_s = float((mean["S"][v] - mean["S"]["eeg_time"])[S.early & S.eligible].mean())
        summary["early"][v] = dict(unseen=d_u, seen=d_s, mean=(d_u + d_s) / 2)
        say(f"  {v:20s} unseen {d_u:+6.2f}  seen {d_s:+6.2f}  mean {(d_u + d_s) / 2:+6.2f}")

    say("\nMAE per true-time bin (s), mean of the two protocols")
    say(f"  {'variant':20s} " + " ".join(f"{b:>10s}" for b in ["[0,40)", "[40,90)", "[90,300)", "[300,600]"]))
    for v in ["constant"] + list(inputs):
        bm = np.mean([summary["bin_mae"][v][p] for p in "US"], axis=0)
        say(f"  {v:20s} " + " ".join(f"{x:10.1f}" for x in bm))

    v = "eeg_time_extra"
    gc = summary["gain_over_control"][v]
    b = summary["bin_mae"]
    near = [np.mean([b["eeg_time"][p][i] - b[v][p][i] for p in "US"]) for i in (0, 1)]
    checks = {
        "1 macro gain over control, CI above 0": gc["macro"]["ci"][0] > 0,
        "2 neither group hurt (CI not entirely below 0)": gc["seen"]["ci"][1] >= 0 and gc["unseen"]["ci"][1] >= 0,
        "3 error in [0,40) and [40,90) improves": all(x > 0 for x in near),
        "4 early-onset loss not more than 20 s worse": summary["early"][v]["mean"] <= 20.0,
    }
    say(f"\nDecision rule on {v} (SO-016 record; check 5, streaming cost, is measured at packaging)")
    say(f"  bin gains (s) [0,40) {near[0]:+.2f}, [40,90) {near[1]:+.2f}")
    for k, ok in checks.items():
        say(f"  {'PASS' if ok else 'FAIL'}  {k}")
    summary["rule"] = {k: bool(ok) for k, ok in checks.items()}

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "seed": args.seed})
    say(f"outputs: {args.out}")


if __name__ == "__main__":
    main()
