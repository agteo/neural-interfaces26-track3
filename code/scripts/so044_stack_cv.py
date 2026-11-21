"""SO-044: the stack of the two small gains under the start-cut CV: SO-036's near/far-scored 3-seed tree bag + SO-040's six-network cut-trained GRU, blended 0.5 / 0.5.

Separately, SO-036 found +0.3 to +0.4 s from the near/far scorer on the trees and SO-040 +0.14 to +0.31 s from six networks instead of three, each below its own bar. This run
checks that they add up before a package is built. Same folds, same cut augmentation (uncut + 2 copies, D up to 600 s, no time columns), D in {0, 180, 360} s.

    tree          SO-034 `aug_nt` (reproduced from the first 231 columns)
    tree_nf       SO-036 `aug_nfbag`: 237 columns (six N2-score + six near/far-score columns), 3-seed bag (reproduced against SO-036)
    gru_s3        mean of 3 cut-trained GRUs (seeds 0 / 1000 / 2000; SO-037's gru_aug_nt)
    gru_s6        mean of 6 (plus seeds 3000 / 4000 / 5000; SO-040)
    blend_nf_s3   0.5 * gru_s3 + 0.5 * tree_nf        (informational)
    blend_nf_s6   0.5 * gru_s6 + 0.5 * tree_nf        (the stack; the candidate)
    blend_ref     SO-037 `blend_aug_nt` (3 networks + plain trees), per recording from SO-037's resume cache

Rule in experiments/configs/SO-044.md.

    python scripts/run.py so044 --test
    python scripts/run.py so044
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so024_build_submission as b24  # noqa: E402
import so025_state_scores as s25  # noqa: E402
import so029_gru_stream as s29  # noqa: E402
import so034_startcut as s34  # noqa: E402
import so036_nearfar_cut as s36  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import CAP_S, WIN_S, default_data_dir, window_weights  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

TREE = "tree"
TREE_NF = "tree_nf"
GRUS = ["gru_s3", "gru_s6"]
BLENDS = ["blend_nf_s3", "blend_nf_s6"]
REF_BLEND = "blend_ref"
VARIANTS = [TREE, TREE_NF, REF_BLEND] + GRUS + BLENDS
CANDS = BLENDS
EXTRA_SEEDS = (3000, 4000, 5000)
EVAL_D = s34.EVAL_D
N_AUG, D_MAX_AUG = s34.N_AUG, s34.D_MAX_AUG
P_UNCUT = 1.0 / 3.0
GROUP_TOL = 0.3
RES = s34.RES
HP = dict(s29.HP)


# ------------------------------------------------------------------ GRU with start cuts
def make_net(d_in, hp, device):
    return s29.Net(d_in, hp["hidden"], hp["dropout"]).to(device)


def batch_tensors(F_inst, t_c, tgt, seqs, recs, D_of, use_time, device):
    xs, ys = [], {k: [] for k in ("y", "wl", "lab", "cw")}
    for r in recs:
        rows = seqs[r]
        m = int(round(D_of[r] / WIN_S))
        rows = rows[m:]
        x = F_inst[rows]
        if use_time:
            x = torch.cat([x, torch.log(t_c[rows] - float(D_of[r]))[:, None]], dim=1)
        xs.append(x)
        for k in ys:
            ys[k].append(tgt[k][rows])
    pad = lambda a: nn.utils.rnn.pad_sequence(a, batch_first=True)  # noqa: E731
    return (pad(xs),) + tuple(pad(ys[k]) for k in ("y", "wl", "lab", "cw"))


def train_net(F_inst, t_c, tgt, seqs, tr_recs, seed, hp, device, mode, onset):
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    use_time = mode != "aug_nt"
    net = make_net(F_inst.shape[1] + int(use_time), hp, device)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    recs = np.asarray(tr_recs)
    for _ in range(hp["epochs"]):
        net.train()
        order = gen.permutation(recs)
        D_of = np.zeros(len(onset))
        if mode != "ctrl":
            d = gen.integers(0, D_MAX_AUG // int(WIN_S) + 1, len(onset)) * WIN_S
            d = np.where(gen.random(len(onset)) < P_UNCUT, 0.0, d)
            D_of = np.where(d < onset - 2 * WIN_S, d, 0.0)
        for b in range(0, len(order), hp["batch"]):
            x, y, wl, lab, cw = batch_tensors(F_inst, t_c, tgt, seqs, order[b:b + hp["batch"]], D_of, use_time, device)
            x = x + hp["noise"] * torch.randn_like(x)
            cd, n2 = net(x)
            l1 = (wl * (cd - y).abs()).sum() / wl.sum().clamp_min(1e-9)
            m = (lab >= 0).float() * cw
            bce = (m * nn.functional.binary_cross_entropy_with_logits(n2, lab.clamp_min(0), reduction="none")).sum()
            loss = l1 / hp["l1_scale"] + hp["n2_weight"] * bce / m.sum().clamp_min(1e-9)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), hp["clip"])
            opt.step()
    return net.eval(), use_time


@torch.no_grad()
def gru_predict(net, use_time, F_inst, S_t, rows_pre, D, device):
    """Countdown outputs for the pre-onset rows of one recording after removing its first D s (rows t <= D)."""
    keep = S_t > D + 1e-9
    x = F_inst[rows_pre[torch.tensor(keep, device=device)]]
    if use_time:
        t = torch.tensor((S_t[keep] - D).astype(np.float32), device=device)
        x = torch.cat([x, torch.log(t)[:, None]], dim=1)
    return net(x[None])[0][0].cpu().numpy()


# ------------------------------------------------------------------ one fold
def fold_scores(S, C, tgt, seqs, extra_feat, extra_names, fold, k, proto, rep, seed, n_inner, hp, device, n_eeg) -> dict:
    te_rec, tr_rec = fold == k, fold != k
    te_pre, tr_pre = te_rec[S.rec], tr_rec[S.rec]
    # --- trees: SO-034 `aug_nt`, reproduced
    rng = np.random.default_rng([seed, 21, rep, "US".index(proto), k])
    inner = s21.inner_folds(proto, tr_rec, S.subject_idx, n_inner, rng)
    tr_c, te_c = tr_rec[C["rec"]], te_rec[C["rec"]]
    sc = {}
    for name, (fn, usable) in s25.scorers(C, None, NF_INPUTS, [s25.NEARFAR], seed + rep).items():
        v = np.zeros(len(C["rec"]))
        for j in range(n_inner):
            in_j = (inner == j)[C["rec"]]
            if in_j.any():
                v[in_j] = fn(np.flatnonzero(tr_c & ~in_j & usable), np.flatnonzero(in_j))
        v[te_c] = fn(np.flatnonzero(tr_c & usable), np.flatnonzero(te_c))
        sc[name] = v
    s = sc["n2"]
    s_pre = s[C["pre_pos"]]
    onset = S.sessions["n2_onset"].to_numpy(float)
    aug_rng = np.random.default_rng([seed, 34, rep, "US".index(proto), k])
    copies = [np.zeros(S.n_rec)]
    for _ in range(N_AUG):
        d = aug_rng.integers(0, D_MAX_AUG // int(WIN_S) + 1, S.n_rec) * WIN_S
        copies.append(np.where(d < onset - 2 * WIN_S, d, 0.0))
    s_nf = sc["nearfar"][C["pre_pos"]]
    parts = []
    for D_r in copies:
        kept, X = s36.cut_matrix(S, extra_feat, extra_names, s_pre, s_nf, D_r)
        coef = window_weights(S.rec[kept], S.y[kept], S.n_rec)
        keep_tr = tr_pre[kept]
        parts.append((X[keep_tr], S.y[kept][keep_tr], coef[keep_tr]))
    Xtr = np.concatenate([p[0] for p in parts])
    ytr = np.concatenate([p[1] for p in parts])
    wtr = np.concatenate([p[2] for p in parts])
    del parts
    mask = np.ones(len(ytr), bool)
    n_ref = 231
    tree_model = b24.fit_regressor(Xtr[:, :n_ref], ytr, wtr, mask, seed + rep)
    nf_models = [b24.fit_regressor(Xtr, ytr, wtr, mask, seed + rep + off) for off in s36.BAG_SEEDS]
    del Xtr, ytr, wtr

    # --- GRUs: three trainings (uncut / cut with time / cut without time), 3 seeds each
    F_inst = torch.tensor(s29.scale(C, tr_c).astype(np.float32), device=device)
    t_c = torch.tensor(C["t"].astype(np.float32), device=device)
    tr_recs = np.flatnonzero(tr_rec)
    seeds_all = tuple(hp["seeds"]) + (EXTRA_SEEDS if len(hp["seeds"]) > 1 else EXTRA_SEEDS[:1])
    all_nets = [train_net(F_inst, t_c, tgt, seqs, tr_recs, seed + rep + off, hp, device, "aug_nt", onset) for off in seeds_all]
    nets = {"gru_s3": all_nets[:len(hp["seeds"])], "gru_s6": all_nets}

    out = {}
    starts = np.concatenate([[0], np.cumsum(np.bincount(S.rec, minlength=S.n_rec))])
    for D in EVAL_D:
        kept, X = s36.cut_matrix(S, extra_feat, extra_names, s_pre, s_nf, np.full(S.n_rec, float(D)))
        coefk = window_weights(S.rec[kept], S.y[kept], S.n_rec)
        sel = te_pre[kept]
        rows = np.flatnonzero(kept)[sel]                       # S-row indices of the delivered test windows
        pred = {TREE: np.clip(tree_model.predict(X[sel][:, :n_ref]), 0.0, CAP_S),
                TREE_NF: np.clip(np.mean([m.predict(X[sel]) for m in nf_models], axis=0), 0.0, CAP_S)}
        for v in GRUS:
            vec = np.full(len(S.y), np.nan)
            for r in np.flatnonzero(te_rec):
                sl = np.arange(starts[r], starts[r + 1])
                keep_r = S.t[sl] > D + 1e-9
                if not keep_r.any():
                    continue
                rows_pre = torch.tensor(C["pre_pos"][sl], device=device)
                p = np.mean([gru_predict(net, ut, F_inst, S.t[sl], rows_pre, D, device) for net, ut in nets[v]], axis=0)
                vec[sl[keep_r]] = p
            pred[v] = np.clip(vec[rows], 0.0, CAP_S)
        for b, g in zip(BLENDS, GRUS):
            pred[b] = np.clip(0.5 * pred[g] + 0.5 * pred[TREE_NF], 0.0, CAP_S)
        rec_k = S.rec[kept][sel]
        n_win = np.bincount(rec_k, minlength=S.n_rec)
        for v in [TREE, TREE_NF] + GRUS + BLENDS:
            per = np.bincount(rec_k, weights=coefk[sel] * np.abs(pred[v] - S.y[kept][sel]), minlength=S.n_rec)
            out[f"{v}|{D}"] = np.where(n_win > 0, per, np.nan)[te_rec]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--out", type=Path, default=RES / "SO-044")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--ignore-busy", action="store_true")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    hp = dict(HP)
    if args.test:
        ab.FAST.update(step=8, iter_cap=10)
        hp.update(epochs=2, hidden=32, seeds=(0,))
        args.folds, args.inner, args.boot = 2, 2, 100
        args.device = "cpu" if args.device == "auto" else args.device
        args.out, args.allow_uncommitted = ab.TEST_ROOT / "SO-044", True
        print(f"TEST MODE: output goes to {args.out}; not a result.", flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def say(t: str = "") -> None:
        lines.append(t)
        print(t, flush=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t)
    extra_names = [str(x) for x in e["names"]]
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(x) for x in z["names"]] == list(S.base_names) and [str(x) for x in z["names_extra"]] == extra_names
    C = s21.build_combined(S, extra_names, e["feat"], P)
    assert np.allclose(C["t"][C["pre_pos"]], S.t), "combined pre-onset rows do not line up with the windows"
    n_eeg = S.X_eeg.shape[1]
    device = s29.pick_device(args.device, args.ignore_busy, say)

    is_post = C["is_post"]
    y_c = np.where(is_post, 0.0, C["y"]).astype(np.float32)
    wl_c = np.where(is_post, 0.0, C["w"] / S.w.mean()).astype(np.float32)
    tgt = {k: torch.tensor(v, device=device) for k, v in
           dict(y=y_c, wl=wl_c, lab=C["lab"].astype(np.float32), cw=C["cw"].astype(np.float32)).items()}
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(C["rec"])) + 1, [len(C["rec"])]])
    seqs = {r: torch.tensor(np.arange(bounds[r], bounds[r + 1]), device=device) for r in range(S.n_rec)}
    say(f"SO-044  start-cut CV of GRU variants blended with SO-035 trees: {S.n_rec} recordings, {len(S.y)} windows; "
        f"{len(hp['seeds'])} networks per variant and fold, {hp['epochs']} epochs, {hp['hidden']} units")

    h = hashlib.blake2b(digest_size=8)
    h.update(s29.resume_key(S, C, args.folds, args.seed, hp).encode())
    h.update(repr((VARIANTS, EVAL_D, N_AUG, D_MAX_AUG, P_UNCUT, ab.FAST["step"], ab.FAST["iter_cap"])).encode())
    cache = ab.RESUME_ROOT / ("so044_" + h.hexdigest())
    cache.mkdir(parents=True, exist_ok=True)
    say(f"resume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds saved")

    dirs37 = sorted(ab.RESUME_ROOT.glob("so037_*"), key=lambda p: -len(list(p.glob("r*_f*.npz"))))
    ref_dir = None if args.test else dirs37[0]
    globals()["NF_INPUTS"] = s25.nearfar_inputs(C)
    res = {f"{v}|{D}": {p: np.full(S.n_rec, np.nan) for p in "US"} for v in VARIANTS for D in EVAL_D}
    t0 = time.time()
    for rep, fold_sets in fold_stream(S, 1, args.folds, args.seed):
        for proto in "US":
            fold = fold_sets[proto]
            for k in range(args.folds):
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                te = fold == k
                if path.exists():
                    with np.load(path) as zf:
                        part = {key: zf[key] for key in zf.files}
                else:
                    part = fold_scores(S, C, tgt, seqs, e["feat"], extra_names, fold, k, proto, rep, args.seed,
                                       args.inner, hp, device, n_eeg)
                    np.savez(path, **part)
                if ref_dir is not None:
                    ref37 = np.load(ref_dir / path.name)
                    for D in EVAL_D:
                        part[f"{REF_BLEND}|{D}"] = ref37[f"blend_aug_nt|{D}"]
                else:
                    for D in EVAL_D:
                        part[f"{REF_BLEND}|{D}"] = part[f"{TREE}|{D}"]
                for key, v in part.items():
                    res[key][proto][te] = v
                say(f"  protocol {proto} fold {k + 1}/{args.folds} ({time.time() - t0:.0f} s)")

    def macro(key, sel=None):
        sel = np.ones(S.n_rec, bool) if sel is None else sel
        u = float(np.nanmean(res[key]["U"][sel]))
        s_ = float(np.nanmean(res[key]["S"][S.eligible & sel]))
        return u, s_, (u + s_) / 2

    summary: dict = {"absolute": {}, "gain": {}}
    say("\nW-bMAE (s), repeat 1, held-out streams cut by D (unseen / seen / macro)")
    for D in EVAL_D:
        say(f"  D = {D} s")
        for v in VARIANTS:
            u, s_, m = macro(f"{v}|{D}")
            summary["absolute"][f"{v}|{D}"] = dict(unseen=u, seen=s_, macro=m)
            say(f"    {v:11s} {u:7.2f} {s_:7.2f} {m:7.2f}")
    if not args.test:
        old = json.loads((RES / "SO-034" / "summary.json").read_text())["absolute"]
        worst = max(abs(summary["absolute"][f"{TREE}|{D}"]["macro"] - old[f"aug_nt|{D}"]["macro"]) for D in EVAL_D)
        say(f"\nREPRODUCTION of SO-034 `aug_nt` macro at D = 0/180/360: max |diff| = {worst:.2e} s -> "
            f"{'OK' if worst < 1e-6 else 'MISMATCH (look for a change of draws or settings)'}")
        summary["reproduction_max_abs_diff"] = worst
        old36 = json.loads((RES / "SO-036" / "summary.json").read_text())["absolute"]
        worst36 = max(abs(summary["absolute"][f"{TREE_NF}|{D}"]["macro"] - old36[f"aug_nfbag|{D}"]["macro"]) for D in EVAL_D)
        say(f"REPRODUCTION of SO-036 `aug_nfbag` macro at D = 0/180/360: max |diff| = {worst36:.2e} s -> "
            f"{'OK' if worst36 < 1e-6 else 'MISMATCH (look for a change of draws or settings)'}")
        summary["reproduction_so036_max_abs_diff"] = worst36


    boot = ab.make_boot(S, args.boot, args.seed)
    say(chr(10) + "Gain over SO-037 `blend_aug_nt` (s; positive = better), 95% sleeper-level bootstrap interval")
    for D in EVAL_D:
        for v in CANDS:
            d = {p: np.nan_to_num(res[f"{REF_BLEND}|{D}"][p] - res[f"{v}|{D}"][p]) for p in "US"}
            g = boot(d["U"], d["S"])
            gm = g["macro"]
            summary["gain"][f"{v}|{D}"] = dict(macro=macro(f"{REF_BLEND}|{D}")[2] - macro(f"{v}|{D}")[2], ci=[float(x) for x in gm["ci"]],
                                              unseen=[float(x) for x in g["unseen"]["ci"]], seen=[float(x) for x in g["seen"]["ci"]])
            say(f"  D = {D:3d} {v:11s} macro {macro(f'{REF_BLEND}|{D}')[2] - macro(f'{v}|{D}')[2]:+.2f} [{gm['ci'][0]:+.2f}, {gm['ci'][1]:+.2f}]  "
                f"unseen [{g['unseen']['ci'][0]:+.2f}, {g['unseen']['ci'][1]:+.2f}]  seen [{g['seen']['ci'][0]:+.2f}, {g['seen']['ci'][1]:+.2f}]")

    say(chr(10) + "Decision rule (SO-044 record)")
    verdict = {}
    for v in CANDS:
        gain = {D: macro(f"{REF_BLEND}|{D}")[2] - macro(f"{v}|{D}")[2] for D in EVAL_D}
        lo = {D: summary["gain"][f"{v}|{D}"]["ci"][0] for D in EVAL_D}
        c1 = all(gain[D] >= 0.4 and lo[D] > 0 for D in (180, 360))
        c2 = gain[0] >= -0.3
        c3 = all(macro(f"{v}|{D}")[i] <= macro(f"{REF_BLEND}|{D}")[i] + 0.3 for D in EVAL_D for i in (0, 1))
        verdict[v] = bool(c1 and c2 and c3)
        say(f"  {v}: 1 gain >= 0.4 with lower end > 0 at D = 180 and 360: {'PASS' if c1 else 'FAIL'}; 2 D = 0 loss <= 0.3: {'PASS' if c2 else 'FAIL'}; "
            f"3 neither group worse than SO-037 `blend_aug_nt` by more than 0.3 at any D: {'PASS' if c3 else 'FAIL'}")
    summary["rule"] = verdict
    say("  -> " + ("CANDIDATE: " + ", ".join(v for v, ok in verdict.items() if ok) if any(verdict.values()) else "no variant passes: SO-037 `blend_aug_nt` stays"))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post, "seed": args.seed})
    print(f"outputs: {args.out}")
    if args.test:
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
