"""Causal spindle / slow-wave (K-complex proxy) events per 5 s window, YASA detectors.

For window k (ending t = 5(k+1)), the detectors run on [t-15, t) only (pre-onset data), and events whose start
falls in the window's own 5 s are counted. Edge effects are the same for every window, so they cannot mark onset.
Columns per window: per channel (TP9, AF7, AF8, TP10) spindle count and slow-wave count, plus across channels
spindle max amplitude, max duration, mean sigma relative power; slow-wave max peak-to-peak, max negative peak.
Run with the yasa_env interpreter.
"""
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import yasa_extract as base

OUT = Path(__file__).resolve().parent / "events_causal.npz"
CH = ["TP9", "AF7", "AF8", "TP10"]
NAMES = ([f"sp_n_{c}" for c in CH] + [f"sw_n_{c}" for c in CH]
         + ["sp_amp_max", "sp_dur_max", "sp_relpow_mean", "sw_ptp_max", "sw_neg_min"])


def one(args):
    rec, subject, session, onset = args
    warnings.filterwarnings("ignore")
    import logging

    import mne
    import yasa
    mne.set_log_level("ERROR")
    logging.getLogger("yasa").setLevel(logging.ERROR)
    vhdr = base.ROOT / subject / session / "eeg" / f"{subject}_{session}_task-sleeponset_eeg.vhdr"
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
    assert list(raw.ch_names) == CH
    d = raw.get_data() * 1e6
    n = int(np.floor(onset / 5 + 1e-9))
    out = np.zeros((n, len(NAMES)), np.float32)
    out[:, 8:] = np.nan
    for k in range(n):
        lo = max(0, (k - 2) * 640)
        seg = d[:, lo:(k + 1) * 640]
        off = ((k + 1) * 640 - lo) / 128 - 5.0
        try:
            sp = yasa.spindles_detect(seg, sf=128, ch_names=CH, verbose="ERROR")
        except Exception:
            sp = None
        try:
            sw = yasa.sw_detect(seg, sf=128, ch_names=CH, verbose="ERROR")
        except Exception:
            sw = None
        if sp is not None:
            e = sp.summary()
            e = e[e["Start"] >= off]
            for i, c in enumerate(CH):
                out[k, i] = (e["Channel"] == c).sum()
            if len(e):
                out[k, 8], out[k, 9], out[k, 10] = e["Amplitude"].max(), e["Duration"].max(), e["RelPower"].mean()
        if sw is not None:
            e = sw.summary()
            e = e[e["Start"] >= off]
            for i, c in enumerate(CH):
                out[k, 4 + i] = (e["Channel"] == c).sum()
            if len(e):
                out[k, 11], out[k, 12] = e["PTP"].max(), e["ValNegPeak"].min()
    return rec, out


def main():
    s = base.sessions()
    jobs = [(i, r["subject"], r["session_id"], float(r["n2_onset"])) for i, r in s.iterrows()]
    t0 = time.time()
    res = {}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for k, (rec, out) in enumerate(pool.imap_unordered(one, jobs)):
            res[rec] = out
            if (k + 1) % 50 == 0:
                print(f"{k + 1}/{len(jobs)} recordings, {time.time() - t0:.0f} s", flush=True)
    feat = np.concatenate([res[r] for r in range(len(jobs))])
    rec = np.concatenate([np.full(len(res[r]), r) for r in range(len(jobs))])
    t = np.concatenate([5.0 * np.arange(1, len(res[r]) + 1) for r in range(len(jobs))])
    np.savez_compressed(OUT, rec=rec, t=t, feat=feat, names=np.array(NAMES))
    print(f"wrote {OUT}: {feat.shape} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
