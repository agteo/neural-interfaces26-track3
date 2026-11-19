"""Exploratory control for SO-029 (not a numbered experiment): blank the first K windows of every stream.

SO-029's GRU keeps a state over the whole recording, so a trace of the start-of-recording artifact (index,
2026-11-15; decided NOT to be used) that sits in the first window could be carried to every later prediction. This
reruns SO-029's screen unchanged except that the 54 network inputs of the first K windows of each recording are set to
0 (in training and at inference, pre- and post-onset streams alike). The resume cache key gets a mask tag so that it
cannot reuse SO-029's folds. Output goes to scratch; nothing is written to experiments/results.

    python experiments/exploratory/2026-11-19-gru-start-mask/mask_gate.py --k 6
"""
import sys
from pathlib import Path

import numpy as np

K = 6
if "--k" in sys.argv:
    i = sys.argv.index("--k")
    K = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "2026-competition" / "scripts"))
import so029_gru_stream as s29  # noqa: E402

_orig_features = s29.features
_orig_key = s29.resume_key


def masked_features(C, X_inst_scaled):
    F = _orig_features(C, X_inst_scaled)
    rec = C["rec"]
    first = np.r_[0, np.flatnonzero(np.diff(rec)) + 1]
    pos = np.arange(len(rec)) - np.repeat(first, np.diff(np.r_[first, len(rec)]))
    F[pos < K] = 0.0  # all 54 inputs (instantaneous columns and log t) blanked for the first K windows
    return F


s29.features = masked_features
s29.resume_key = lambda *a, **k: _orig_key(*a, **k) + f"-mask{K}"

out = Path(r"C:\bch\tests") / f"SO-029-mask{K}"
sys.argv += ["--screen", "--allow-uncommitted", "--out", str(out)]
s29.main()
