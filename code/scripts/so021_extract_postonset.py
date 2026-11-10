"""SO-021 step 1: features of the EEG windows AFTER the first N2 epoch (training-only information).

Every public recording continues for 300 s after its first N2 epoch, but the streamed task (and
so ``so005_explore_targets.build_windows`` and both feature caches) stops at onset. This script
continues the same 5 s grid past onset to the end of each file and computes, per window, the same
features as the existing caches, with the same frozen functions:

  so008_extract_features.window_features   29 band-power features
  so016_extract_features.window_extra      24 richer features

A window that straddles onset counts as post-onset. Its ``tau`` (onset minus window end) is in
(-5, 0); every post-onset window has tau < 0. Nothing here is used at inference: SO-021 uses these
windows as training rows and classifier positives only.

Sanity check: for every recording the last 3 pre-onset windows are recomputed with the same
functions and compared with the existing caches (the script stops on a difference above 1e-4 or on
a different NaN pattern). The experiment itself takes the pre-onset rows from the existing caches,
so this check only shows that the same reader and windowing are used.

Output: <BENCHOPT_DATA_HOME or C:\\bch>/features/muse_postonset_v1.npz with ``rec``, ``t`` (window
end, s), ``tau`` (onset - t, s, negative), ``feat`` (N x 29), ``feat_extra`` (N x 24), ``names``,
``names_extra``. Re-running is a no-op unless --force is given.

Usage (from 2026-competition, .venv active; needs both existing caches):
    python scripts/so021_extract_postonset.py --test     # 3 recordings, timing, scratch output
    python scripts/so021_extract_postonset.py            # all 540 recordings (a few minutes)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from so005_explore_targets import WIN_S, build_windows, default_data_dir, load_sessions
from so008_extract_features import CHANNELS, FS, WIN_N, default_feature_path, window_features
from so008_extract_features import feature_names as base_feature_names
from so016_extract_features import default_extra_path, window_extra
from so016_extract_features import feature_names as extra_feature_names

TEST_ROOT = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch")) / "tests"
SANITY_WINDOWS = 3
SANITY_TOL = 1e-4
SHOW = ["mean_delta", "mean_theta", "mean_alpha", "mean_sigma", "mean_beta", "amp_logstd"]
SHOW_EXTRA = ["mean_sef50", "mean_slope", "mean_burst_sigma", "mean_burst_delta"]


def default_post_path() -> Path:
    home = Path(os.environ.get("BENCHOPT_DATA_HOME", r"C:\bch"))
    return home / "features" / "muse_postonset_v1.npz"


def max_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute difference; inf if the NaN patterns differ."""
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    ok = ~np.isnan(a)
    return float(np.abs(a[ok] - b[ok]).max()) if ok.any() else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--out", type=Path, default=default_post_path())
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="3 recordings, scratch output in C:\\bch\\tests\\SO-021, never a result")
    args = parser.parse_args()
    if args.test:
        args.out = TEST_ROOT / "SO-021" / "muse_postonset_test.npz"
        args.force = True
        print(f"TEST MODE: output goes to {args.out.parent}; this checks that the script runs.", flush=True)
    elif args.out.exists() and not args.force:
        print(f"{args.out} exists; nothing to do (use --force to rebuild).")
        return

    import mne

    mne.set_log_level("ERROR")
    sessions = load_sessions(args.data)
    win = build_windows(sessions)
    counts = np.bincount(win["rec"], minlength=len(sessions))
    starts = np.concatenate([[0], np.cumsum(counts)])
    zb, ze = np.load(args.features, allow_pickle=False), np.load(args.extra, allow_pickle=False)
    cache_b, cache_e = zb["feat"], ze["feat"]
    assert np.array_equal(zb["rec"], win["rec"]) and np.array_equal(ze["rec"], win["rec"]), \
        "feature caches do not match the current window construction"
    names, names_extra = base_feature_names(), extra_feature_names()
    assert [str(s) for s in zb["names"]] == names and [str(s) for s in ze["names"]] == names_extra

    n_rec = 3 if args.test else len(sessions)
    recs, ts, taus, fb, fe = [], [], [], [], []
    worst, spent, done, started = 0.0, 0.0, 0, time.time()
    for rec in range(n_rec):
        row = sessions.iloc[rec]
        onset = float(row["n2_onset"])
        n_pre = int(counts[rec])
        assert n_pre == int(np.floor(onset / WIN_S + 1e-9)), (rec, n_pre, onset)
        vhdr = (args.data / row["subject"] / row["session_id"] / "eeg" /
                f"{row['subject']}_{row['session_id']}_task-sleeponset_eeg.vhdr")
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
        if tuple(raw.ch_names) != CHANNELS or int(raw.info["sfreq"]) != FS:
            raise RuntimeError(f"{vhdr.name}: unexpected channels/rate {raw.ch_names} {raw.info['sfreq']}")
        data = raw.get_data() * 1e6  # volts -> microvolts
        n_total = data.shape[1] // WIN_N
        m = n_total - n_pre
        if m <= 0:
            print(f"  WARNING {vhdr.name}: no complete window after onset; skipped", flush=True)
            continue
        windows = data[:, : n_total * WIN_N].reshape(len(CHANNELS), n_total, WIN_N).transpose(1, 0, 2)

        t0 = time.time()
        fb.append(window_features(windows[n_pre:]))
        fe.append(window_extra(windows[n_pre:]))
        spent += time.time() - t0
        done += m

        k0 = max(n_pre - SANITY_WINDOWS, 0)
        d = max(max_diff(window_features(windows[k0:n_pre]), cache_b[starts[rec] + k0: starts[rec + 1]]),
                max_diff(window_extra(windows[k0:n_pre]), cache_e[starts[rec] + k0: starts[rec + 1]]))
        if d > SANITY_TOL:
            raise SystemExit(f"{vhdr.name}: recomputed pre-onset features differ from the caches by {d} "
                             "(the reader or windowing is not the one the caches were built with)")
        worst = max(worst, d)

        t = WIN_S * np.arange(n_pre + 1, n_total + 1)
        recs.append(np.full(m, rec))
        ts.append(t)
        taus.append(onset - t)
        if (rec + 1) % 50 == 0 or rec + 1 == n_rec:
            print(f"  {rec + 1}/{n_rec} recordings, {time.time() - started:.0f} s", flush=True)

    rec_a, t_a, tau_a = np.concatenate(recs), np.concatenate(ts), np.concatenate(taus)
    fb_a, fe_a = np.concatenate(fb), np.concatenate(fe)
    per = np.bincount(rec_a, minlength=n_rec)[:n_rec]
    print(f"feature computation: {1000 * spent / max(done, 1):.2f} ms per window (batched)", flush=True)
    print(f"sanity: last {SANITY_WINDOWS} pre-onset windows of every recording match the caches "
          f"(max abs difference {worst:.2e})")
    print(f"post-onset windows: {len(rec_a)} in {int((per > 0).sum())} recordings; per recording min "
          f"{per.min()} median {int(np.median(per))} max {per.max()}; recordings with a number other than 60: "
          f"{int((per != 60).sum())}; tau from {tau_a.min():.1f} to {tau_a.max():.1f} s")
    print(f"NaN share: base {100 * float(np.isnan(fb_a).mean()):.2f}%, extra {100 * float(np.isnan(fe_a).mean()):.2f}%")

    # Sanity, not a result: medians in the last pre-onset minute against after onset.
    pre_sel = (win["rec"] < n_rec) & (win["y"] < 60)
    first_min = tau_a > -60
    print("medians (sanity, not a result):  last pre-onset minute | first post-onset minute | all post-onset")
    for nm, src_pre, src_post, lst in [(n, cache_b, fb_a, names) for n in SHOW] + \
                                      [(n, cache_e, fe_a, names_extra) for n in SHOW_EXTRA]:
        i = lst.index(nm)
        print(f"  {nm:20s} {np.nanmedian(src_pre[pre_sel, i]):8.3f} {np.nanmedian(src_post[first_min, i]):8.3f} "
              f"{np.nanmedian(src_post[:, i]):8.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rec=rec_a, t=t_a, tau=tau_a, feat=fb_a, feat_extra=fe_a,
                        names=np.array(names), names_extra=np.array(names_extra))
    os.replace(tmp, args.out)
    print(f"wrote {args.out}: {len(rec_a)} windows x ({fb_a.shape[1]} + {fe_a.shape[1]}) features")


if __name__ == "__main__":
    main()
