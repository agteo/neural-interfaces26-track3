"""Exploratory: what if the first D seconds of every stream are not delivered (organizers' Nov 16 sealed update)?
Public test recordings with onset > 420 s; each `train` package (out-of-sample on these) is streamed on w[D/5:], elapsed
time and phase counted from the first delivered window, targets unchanged (onset - original t). Scores per recording use the
metric's window weights renormalised over the delivered windows (an approximation of W-bMAE).
Run from 2026-competition:  .\.venv\Scripts\python.exe ..\experiments\exploratory\2026-11-19-stream-cut\cut_sim.py"""
import sys, copy, importlib.util, numpy as np, torch
from pathlib import Path
sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
import so009_build_submission as so009, so015_feature_ablation as ab
from so005_explore_targets import default_data_dir
from so008_extract_features import default_feature_path
S = ab.load_setup(default_data_dir(), default_feature_path())
root = Path(r"C:\Users\alext\Documents\BCI\neural-interfaces26-track3\submissions")
pk = {"SO-017 trees (time+extra)": "SO-017-eeg-time-extra-train", "SO-024 trees+N2 score": "SO-024-n2score-train",
      "SO-033 near/far+phase+table": "SO-033-nearfar-table-train", "SO-032 GRU+table": "SO-032-gru-table-train"}
def load(d):
    spec = importlib.util.spec_from_file_location("pkg_" + d.name.replace("-", "_"), d / "submission.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    sol = mod.Solver.__new__(mod.Solver)
    return sol.load_model({"submission_dir": d})
onset = S.sessions["n2_onset"].to_numpy(float)
recs = [r for r in np.flatnonzero(S.is_test) if onset[r] > 1000]
starts = np.concatenate([[0], np.cumsum(np.bincount(S.rec, minlength=S.n_rec))])
W = {r: so009.read_windows(default_data_dir(), S.sessions.iloc[r], int(starts[r + 1] - starts[r])) for r in recs}
print("recordings:", len(recs), "windows:", sum(len(w) for w in W.values()), flush=True)
Ds = [0, 360, 600, 900]
for name, d in pk.items():
    base = load(root / d)
    res = []
    for D in Ds:
        k = D // 5; tot = []
        for r in recs:
            m = copy.deepcopy(base); m.reset_state()
            w = W[r][k:]
            pred = np.array([float(m.predict(torch.from_numpy(w[i:i + 1]))[0]) for i in range(len(w))])
            sl = slice(int(starts[r]) + k, int(starts[r + 1]))
            c = S.scorer.coef[sl]
            tot.append(float((c * np.abs(pred - S.y[sl])).sum() / c.sum()))
        res.append(np.mean(tot))
    print(f"{name:30s} " + "  ".join(f"D={D}: {v:.2f}" for D, v in zip(Ds, res)), flush=True)
