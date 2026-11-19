"""Exploratory: tables fitted on the true phase but applied with a wrong phase (random 5-25 s shift per recording),
for the trees (SO-028 `nearfar_bag`, repeat 1) and the GRU (SO-030, repeat 1). Also the tables with no phase axis."""
import sys, numpy as np
sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
import so015_feature_ablation as ab, so026_phase as s26, so027_phase_table as t27
from so005_explore_targets import default_data_dir, WIN_S
from so008_extract_features import default_feature_path
S = ab.load_setup(default_data_dir(), default_feature_path())
R = '../experiments/results/'
bag = np.load(R + 'SO-028/oof_predictions-screen.npz'); gru = np.load(R + 'SO-030/oof_predictions.npz')
ph = s26.phase_of(S.t)[:, 0].astype(float)
shift = np.random.default_rng([33, 28]).integers(1, 6, S.n_rec) * WIN_S
ph_bad = np.mod(-S.t + shift[S.rec], 30.0)
def macro(raw, use_phase, ph_app):
    acc = {p: np.zeros(len(S.y)) for p in 'US'}
    for s in range(5):
        fw = (np.random.default_rng([33, 27, s]).permutation(S.n_sub) % t27.N_CROSS)[S.subject_idx][S.rec]
        out = t27.recalibrate(S, raw, use_phase, fw, ph, ph_app)
        for p in 'US': acc[p] += out[p] / 5
    u = S.scorer.per_recording(acc['U']).mean(); s_ = S.scorer.per_recording(acc['S'])[S.eligible].mean()
    return (u + s_) / 2
for name, raw in (('trees nearfar_bag', {p: bag[f'{p}_nearfar_bag_r1'].astype(float) for p in 'US'}),
                  ('GRU', {p: np.clip(gru[f'{p}_gru_r1'].astype(float), 0, 600) for p in 'US'})):
    none = {p: raw[p] for p in 'US'}
    u = S.scorer.per_recording(none['U']).mean(); s_ = S.scorer.per_recording(none['S'])[S.eligible].mean()
    print(f'{name:18s} raw {(u+s_)/2:.2f} | table, true phase {macro(raw, True, ph):.2f} | table, WRONG phase {macro(raw, True, ph_bad):.2f} | table, no phase axis {macro(raw, False, ph):.2f}', flush=True)
