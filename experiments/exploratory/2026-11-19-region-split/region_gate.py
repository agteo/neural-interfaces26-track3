"""Exploratory (not a numbered experiment): subject-disjoint, region-held-out validation.
Train on the 60 Hz-mains subjects, test on the 50 Hz ones and the reverse; compare the GRU (SO-029 settings, raw, no
table) with the SO-017 trees (`eeg_time_extra`, 227 columns). Mains region from the QC flags of the sessions table.
Run from 2026-competition:  .\.venv\Scripts\python.exe ..\experiments\exploratory\2026-11-19-region-split\region_gate.py
"""
import sys, numpy as np, torch
sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
import so015_feature_ablation as ab, so021_post_onset as s21, so029_gru_stream as s29
from so005_explore_targets import default_data_dir
from so008_extract_features import default_feature_path
from so008_countdown_experiment import causal_features
from so016_extract_features import default_extra_path
from so021_extract_postonset import default_post_path

S = ab.load_setup(default_data_dir(), default_feature_path())
ss = S.sessions
mains50 = (ss.qc_50hz_peak_channels.to_numpy() >= ss.qc_60hz_peak_channels.to_numpy())
sub_m = {}
for s, m in zip(S.subject_idx, mains50):
    sub_m.setdefault(s, []).append(m)
sub50 = {s: np.mean(v) >= 0.5 for s, v in sub_m.items()}
rec50 = np.array([sub50[s] for s in S.subject_idx])
print("recordings 50 Hz-subjects:", int(rec50.sum()), "60 Hz:", int((~rec50).sum()))

e = np.load(default_extra_path(), allow_pickle=False)
extra_names = [str(x) for x in e["names"]]
X_blk, _, _ = causal_features(S.rec, S.t, e["feat"], extra_names)
X_ctrl = np.concatenate([S.X_eeg, S.X_time, X_blk], axis=1)
z = np.load(default_post_path(), allow_pickle=False)
P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
C = s21.build_combined(S, extra_names, e["feat"], P)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
hp = dict(s29.HP)
is_post = C["is_post"]
tgt = dict(y=np.where(is_post, 0.0, C["y"]).astype(np.float32), wl=np.where(is_post, 0.0, C["w"] / S.w.mean()).astype(np.float32),
           lab=C["lab"].astype(np.float32), cw=C["cw"].astype(np.float32))
bounds = np.concatenate([[0], np.flatnonzero(np.diff(C["rec"])) + 1, [len(C["rec"])]])
seqs = {r: np.arange(bounds[r], bounds[r + 1]) for r in range(S.n_rec)}
tgt_d = {k: torch.tensor(v, device=dev) for k, v in tgt.items()}
seqs_d = {r: torch.tensor(a, device=dev) for r, a in seqs.items()}

def score(pred, te_rec):
    return float(S.scorer.per_recording(pred)[te_rec].mean())

for name, te_rec in (("train 60Hz -> test 50Hz", rec50), ("train 50Hz -> test 60Hz", ~rec50)):
    tr_rec = ~te_rec
    tr_pre, te_pre = tr_rec[S.rec], te_rec[S.rec]
    # trees control
    p_tr = np.zeros(len(S.y)); p_tr[te_pre] = ab.fit_predict(X_ctrl, S.y, S.w, tr_pre, te_pre, 33)
    # GRU, 3 networks
    F = torch.tensor(s29.features(C, s29.scale(C, tr_rec[C["rec"]])), device=dev)
    outs = []
    for off in hp["seeds"]:
        net = s29.train_net(F, tgt_d, seqs_d, np.flatnonzero(tr_rec), 33 + off, hp, dev)
        o = np.zeros(len(S.y))
        for r in np.flatnonzero(te_rec):
            rows = np.flatnonzero(S.rec == r)
            o[rows] = s29.predict(net, F, torch.tensor(C["pre_pos"][rows], device=dev), dev)
        outs.append(o)
    p_g = np.clip(np.mean(outs, axis=0), 0, 600)
    print(f"{name}: n_test_rec {int(te_rec.sum())}  trees(eeg_time_extra) {score(p_tr, te_rec):.2f}  GRU raw {score(p_g, te_rec):.2f}  "
          f"avg {score(0.5*p_tr+0.5*p_g, te_rec):.2f}", flush=True)
