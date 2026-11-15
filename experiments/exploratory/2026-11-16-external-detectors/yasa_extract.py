"""Causal YASA stage probabilities for every pre-onset 30 s epoch of the 540 Muse recordings.

For epoch boundary b = 30, 60, ... <= onset, YASA runs on the prefix [0, b) only and the LAST epoch's
probabilities are kept, so each value uses no data after b (and no post-onset data at all).
Two derivations: AF8-TP9 and AF7-TP10. Run with the yasa_env interpreter.
"""
import os
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\bch\neural_compet\Interaxon2026Muse\download\nm000287")
OUT = Path(__file__).resolve().parent / "yasa_causal.npz"
DERIV = [("AF8", "TP9"), ("AF7", "TP10")]
STAGES = ["WAKE", "N1", "N2", "N3", "REM"]
FS = 128


def sessions():
    frames = []
    for path in sorted(ROOT.glob("sub-*/sub-*_sessions.tsv")):
        f = pd.read_csv(path, sep="\t")
        f["subject"] = path.parent.name
        frames.append(f)
    return pd.concat(frames, ignore_index=True)  # same order as so005 load_sessions


def one(args):
    rec, subject, session, onset = args
    warnings.filterwarnings("ignore")
    import mne
    import yasa
    mne.set_log_level("ERROR")
    import logging
    logging.getLogger("yasa").setLevel(logging.ERROR)
    vhdr = ROOT / subject / session / "eeg" / f"{subject}_{session}_task-sleeponset_eeg.vhdr"
    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="ERROR")
    d = raw.get_data()
    names = raw.ch_names
    n_ep = int(np.floor(onset / 30 + 1e-9))
    out = np.full((n_ep, len(DERIV), len(STAGES)), np.nan, np.float32)
    info = mne.create_info(["EEG"], FS, "eeg")
    for j, (a, b) in enumerate(DERIV):
        x = d[names.index(a)] - d[names.index(b)]
        for e in range(1, n_ep + 1):
            r = mne.io.RawArray(x[None, : e * 30 * FS], info, verbose="ERROR")
            try:
                sls = yasa.SleepStaging(r, eeg_name="EEG")
                sls.predict()
                out[e - 1, j] = sls._proba.iloc[-1][STAGES].to_numpy(np.float32)
            except Exception:
                pass
    return rec, out


def main():
    s = sessions()
    jobs = [(i, r["subject"], r["session_id"], float(r["n2_onset"])) for i, r in s.iterrows()]
    t0 = time.time()
    res = {}
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        for k, (rec, out) in enumerate(pool.imap_unordered(one, jobs)):
            res[rec] = out
            if (k + 1) % 20 == 0:
                print(f"{k + 1}/{len(jobs)} recordings, {time.time() - t0:.0f} s", flush=True)
    recs, ends, probs = [], [], []
    for rec in range(len(jobs)):
        out = res[rec]
        recs.append(np.full(len(out), rec))
        ends.append(30.0 * np.arange(1, len(out) + 1))
        probs.append(out)
    np.savez_compressed(OUT, rec=np.concatenate(recs), end=np.concatenate(ends), proba=np.concatenate(probs),
                        stages=np.array(STAGES), deriv=np.array([f"{a}-{b}" for a, b in DERIV]))
    print(f"wrote {OUT} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
