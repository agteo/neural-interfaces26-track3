"""Exploratory: repeat-1 guarded blend. pred = bag + clip(gru - bag, -D, +D), then the SO-027 table (5 cross-fit seeds).
Inputs: SO-028 screen `nearfar_bag` (repeat 1) and SO-030 GRU out-of-fold predictions (repeat 1)."""
import sys, numpy as np
sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
import so015_feature_ablation as ab, so026_phase as s26, so027_phase_table as t27
from so005_explore_targets import default_data_dir
from so008_extract_features import default_feature_path
S = ab.load_setup(default_data_dir(), default_feature_path())
R = '../experiments/results/'
bag = np.load(R + 'SO-028/oof_predictions-screen.npz'); gru = np.load(R + 'SO-030/oof_predictions.npz')
ph = s26.phase_of(S.t)[:, 0].astype(float)
def macro(raw):
    acc = {p: np.zeros(len(S.y)) for p in 'US'}
    for s in range(5):
        fw = (np.random.default_rng([33, 27, s]).permutation(S.n_sub) % t27.N_CROSS)[S.subject_idx][S.rec]
        out = t27.recalibrate(S, raw, True, fw, ph, ph)
        for p in 'US': acc[p] += out[p] / 5
    u = S.scorer.per_recording(acc['U']).mean(); s_ = S.scorer.per_recording(acc['S'])[S.eligible].mean()
    return (u + s_) / 2, u, s_
B = {p: bag[f'{p}_nearfar_bag_r1'].astype(float) for p in 'US'}
G = {p: np.clip(gru[f'{p}_gru_r1'].astype(float), 0, 600) for p in 'US'}
print('bag+table      %.2f (U %.2f S %.2f)' % macro(B))
print('gru+table      %.2f (U %.2f S %.2f)' % macro(G))
print('blend0.5+table %.2f (U %.2f S %.2f)' % macro({p: .5 * B[p] + .5 * G[p] for p in 'US'}))
for D in (10, 20, 30, 60, 100):
    print('guard D=%3d     %.2f (U %.2f S %.2f)' % ((D,) + macro({p: B[p] + np.clip(G[p] - B[p], -D, D) for p in 'US'})))
