"""SO-029: a causal GRU over the per-window feature stream, trained end to end on pre- and post-onset rows, blended
with SO-028's `nearfar_bag` and recalibrated by SO-027's phase table.

    nearfar_bag + table   comparator: SO-028's saved repeat-1 predictions, table recomputed (must equal 42.38)
    gru                   mean of 3 networks (one GRU layer, two heads: countdown and N2-likeness)
    gru+table             attribution
    blend                 0.5 * gru + 0.5 * nearfar_bag (weight fixed before the run)
    blend+table           the candidate

Training streams are pre-onset rows followed by the post-onset rows of the same recording; the network is causal, so
the post-onset rows cannot change a pre-onset output, and at inference the stream stops at onset. The countdown head
is supervised on pre-onset steps only (the metric's own window weights, absolute error); the N2 head on SO-021's rows
(pre-onset >= 90 s remaining = 0, post-onset = 1) with SO-021's equal weight per recording and class.

    python scripts/run.py so029 --screen   # repeat 1: 10 folds
    python scripts/run.py so029 --test     # tiny settings, scratch output, never a result

The script takes turns with other jobs: it refuses to start on a GPU that is more than 40% busy (``--ignore-busy``
overrides, ``--device cpu`` avoids the GPU).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root: benchmark_utils
import so015_feature_ablation as ab  # noqa: E402
import so021_post_onset as s21  # noqa: E402
import so026_phase as s26  # noqa: E402
import so027_phase_table as t27  # noqa: E402
from provenance import require_committed, write_provenance  # noqa: E402
from so005_explore_targets import REPO, default_data_dir  # noqa: E402
from so008_countdown_experiment import EARLY_ONSET_S  # noqa: E402
from so008_extract_features import default_feature_path  # noqa: E402
from so016_extract_features import default_extra_path  # noqa: E402
from so020_latent_onset_filter import fold_stream  # noqa: E402
from so021_extract_postonset import default_post_path  # noqa: E402

GRU, BLEND, TAB = "gru", "blend", "+table"
BASE = "nearfar_bag"
COMPARATOR = BASE + TAB
CANDIDATE = BLEND + TAB
HP = dict(hidden=128, dropout=0.1, lr=2e-3, weight_decay=1e-2, epochs=30, batch=16, noise=0.1, clip=1.0,
          n2_weight=0.5, l1_scale=100.0, seeds=(0, 1000, 2000), blend_w=0.5)
GPU_BUSY_PCT = 40
SCREEN_GAIN = 0.5
REPRO_TOL = 0.03          # SO-028 tabled float64 predictions in memory and saved float32; read back, the table differs by 0.015 s
CAP = 600.0
SO028_DIR = REPO.parent / "experiments" / "results" / "SO-028"


# ------------------------------------------------------------------ device
def gpu_util() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return float(out[0])
    except Exception:
        return None


def pick_device(choice: str, ignore_busy: bool, say) -> torch.device:
    if choice == "cpu" or not torch.cuda.is_available():
        if choice == "cuda":
            raise SystemExit("--device cuda was requested but CUDA is not available")
        say("device: cpu")
        return torch.device("cpu")
    util = gpu_util()
    if util is not None and util > GPU_BUSY_PCT and not ignore_busy:
        raise SystemExit(f"the GPU is {util:.0f}% busy (limit {GPU_BUSY_PCT}%): wait for the other job, or pass "
                         "--device cpu or --ignore-busy")
    say(f"device: cuda ({torch.cuda.get_device_name(0)}, {util if util is not None else '?'}% busy at start)")
    return torch.device("cuda")


# ------------------------------------------------------------------ network
class Net(nn.Module):
    def __init__(self, d_in: int, hidden: int, dropout: float):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.countdown = nn.Linear(hidden, 1)
        self.n2 = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return CAP * torch.sigmoid(self.countdown(h).squeeze(-1)), self.n2(h).squeeze(-1)


def features(C, X_inst_scaled) -> np.ndarray:
    return np.concatenate([X_inst_scaled, np.log(C["t"])[:, None].astype(np.float32)], axis=1).astype(np.float32)


def scale(C, tr_c: np.ndarray) -> np.ndarray:
    """z-score the 53 instantaneous columns with the training recordings' pre-onset rows; NaN -> 0; clip."""
    ref = C["X_inst"][tr_c & ~C["is_post"]]
    with np.errstate(all="ignore"):
        mu, sd = np.nanmean(ref, axis=0), np.nanstd(ref, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    z = (C["X_inst"] - mu) / sd
    return np.clip(np.nan_to_num(z, nan=0.0), -8.0, 8.0)


def collate(F, tgt, seqs, recs, device):
    rows = [seqs[r] for r in recs]
    pad = lambda a, v=0.0: nn.utils.rnn.pad_sequence(a, batch_first=True, padding_value=v)  # noqa: E731
    x = pad([F[i] for i in rows])
    return (x,) + tuple(pad([tgt[k][i] for i in rows]) for k in ("y", "wl", "lab", "cw"))


def train_net(F, tgt, seqs, tr_recs, seed, hp, device) -> Net:
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    net = Net(F.shape[1], hp["hidden"], hp["dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    recs = np.asarray(tr_recs)
    for _ in range(hp["epochs"]):
        net.train()
        order = gen.permutation(recs)
        for b in range(0, len(order), hp["batch"]):
            x, y, wl, lab, cw = collate(F, tgt, seqs, order[b:b + hp["batch"]], device)
            x = x + hp["noise"] * torch.randn_like(x)  # padded steps carry no loss
            cd, n2 = net(x)
            l1 = (wl * (cd - y).abs()).sum() / wl.sum().clamp_min(1e-9)
            m = (lab >= 0).float() * cw
            bce = (m * nn.functional.binary_cross_entropy_with_logits(n2, lab.clamp_min(0), reduction="none")).sum()
            loss = l1 / hp["l1_scale"] + hp["n2_weight"] * bce / m.sum().clamp_min(1e-9)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), hp["clip"])
            opt.step()
    return net.eval()


@torch.no_grad()
def predict(net, F, rows, device) -> np.ndarray:
    return net(F[rows][None])[0][0].cpu().numpy()


def causality_check(S, C, F_all, hp, device, say) -> None:
    """A random network: the first 20 countdown outputs do not change when later rows are replaced."""
    torch.manual_seed(0)
    net = Net(F_all.shape[1], hp["hidden"], hp["dropout"]).to(device).eval()
    F = torch.tensor(F_all, device=device)
    rng = np.random.default_rng([33, 29])
    counts = np.bincount(S.rec, minlength=S.n_rec)
    for r in rng.choice(np.flatnonzero(counts >= 40), size=12, replace=False):
        rows = torch.tensor(np.flatnonzero(C["rec"] == r), device=device)  # pre- AND post-onset rows
        a = predict(net, F, rows, device)[:20]
        G = F.clone()
        G[rows[20:]] = torch.randn_like(G[rows[20:]]) * 5
        b = predict(net, G, rows, device)[:20]
        if not np.allclose(a, b, atol=1e-5):
            raise SystemExit("causality check failed: an output depends on later rows")
    say("CHECK: the first 20 outputs of 12 streams (pre- and post-onset rows) do not change when later rows are "
        "replaced -> OK")


# ------------------------------------------------------------------ cross-validation
def fold_predictions(S, C, tgt_d, seqs_d, fold, k, device, hp, seed, rep) -> dict:
    te_rec = fold == k
    F = torch.tensor(features(C, scale(C, (~te_rec)[C["rec"]])), device=device)
    tr_recs = np.flatnonzero(~te_rec)
    preds = []
    for off in hp["seeds"]:
        net = train_net(F, tgt_d, seqs_d, tr_recs, seed + rep + off, hp, device)
        out = np.zeros(int(te_rec[S.rec].sum()))
        pos = 0
        for r in np.flatnonzero(te_rec):
            rows_s = np.flatnonzero(S.rec == r)
            out[pos:pos + len(rows_s)] = predict(net, F, torch.tensor(C["pre_pos"][rows_s], device=device), device)
            pos += len(rows_s)
        preds.append(out)
    return {GRU: np.mean(preds, axis=0)}


def resume_key(S, C, folds, seed, hp) -> str:
    h = hashlib.blake2b(digest_size=8)
    h.update(repr((sorted(hp.items()), folds, seed)).encode())
    for arr in (S.y, S.w, S.rec, S.subject_idx, C["X_inst"], C["lab"], C["cw"]):
        h.update(np.ascontiguousarray(arr).data)
    return h.hexdigest()


def run_cv(S, C, tgt_d, seqs_d, repeats, folds, seed, hp, device, cache, say):
    oof = {p: np.zeros((repeats, len(S.y))) for p in "US"}
    started, first = time.time(), None
    for rep, fold_sets in fold_stream(S, repeats, folds, seed):
        for proto in "US":
            fold = fold_sets[proto]
            for k in range(folds):
                te_pre = (fold == k)[S.rec]
                path = cache / f"r{rep}_{proto}_f{k}.npz"
                chunk = ab.load_chunk(path, [GRU], int(te_pre.sum()))
                cached = chunk is not None
                if chunk is None:
                    t0 = time.time()
                    chunk = fold_predictions(S, C, tgt_d, seqs_d, fold, k, device, hp, seed, rep)
                    ab.save_chunk(path, chunk)
                    if first is None:
                        first = time.time() - t0
                        say(f"  timing: one fold ({len(hp['seeds'])} networks, {hp['epochs']} epochs) took "
                            f"{first:.0f} s; {2 * folds * repeats} folds are about "
                            f"{2 * folds * repeats * first / 60:.0f} min")
                oof[proto][rep][te_pre] = chunk[GRU]
                say(f"  repeat {rep + 1}/{repeats} protocol {proto} fold {k + 1}/{folds} "
                    f"({time.time() - started:.0f} s){'  [from resume cache]' if cached else ''}")
    return oof, first


# ------------------------------------------------------------------ evaluation
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=default_data_dir())
    parser.add_argument("--features", type=Path, default=default_feature_path())
    parser.add_argument("--extra", type=Path, default=default_extra_path())
    parser.add_argument("--post", type=Path, default=default_post_path())
    parser.add_argument("--base-oof", type=Path, default=SO028_DIR / "oof_predictions-screen.npz")
    parser.add_argument("--out", type=Path, default=REPO.parent / "experiments" / "results" / "SO-029")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--table-seeds", type=int, default=5)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--ignore-busy", action="store_true")
    parser.add_argument("--screen", action="store_true", help="stage 1: repeat 1 (the only stage written)")
    parser.add_argument("--allow-uncommitted", action="store_true")
    parser.add_argument("--test", action="store_true",
                        help="quick check: 2 folds, 1 network of 2 epochs and 32 units, 2 table seeds, 100 bootstrap "
                        "draws, on the CPU; output in C:\\bch\\tests\\SO-029")
    args = parser.parse_args()
    hp = dict(HP)
    if args.test:
        hp.update(epochs=2, hidden=32, seeds=(0,))
        args.folds, args.boot, args.table_seeds = 2, 100, 2
        args.device = "cpu" if args.device == "auto" else args.device  # `--test --device cuda` checks the GPU path
        args.out = ab.TEST_ROOT / "SO-029"
        args.allow_uncommitted = True
        print(f"TEST MODE: output goes to {args.out}; this checks that the script runs, it is not a result.",
              flush=True)
    require_committed(args.allow_uncommitted)
    args.out.mkdir(parents=True, exist_ok=True)
    for path, how in ((args.post, "so021_extract_postonset.py"), (args.base_oof, "so028_lattice.py --screen")):
        if not path.exists():
            raise SystemExit(f"{path} not found: run `python scripts\\{how}` first")
    full = args.folds == 5 and args.seed == 33 and not args.test
    stage = "test" if args.test else "screen"
    repeats = 1

    lines: list[str] = []

    def say(text: str = "") -> None:
        lines.append(text)
        print(text, flush=True)

    S = ab.load_setup(args.data, args.features)
    e = np.load(args.extra, allow_pickle=False)
    assert np.array_equal(e["rec"], S.rec) and np.allclose(e["t"], S.t), "extra-feature cache does not match"
    extra_names = [str(x) for x in e["names"]]
    z = np.load(args.post, allow_pickle=False)
    P = {k: z[k] for k in ("rec", "t", "tau", "feat", "feat_extra")}
    assert [str(x) for x in z["names"]] == list(S.base_names) and [str(x) for x in z["names_extra"]] == extra_names
    C = s21.build_combined(S, extra_names, e["feat"], P)
    device = pick_device(args.device, args.ignore_busy, say)

    # per-row targets in combined order; rows of one recording are contiguous (sorted by recording, then time)
    is_post = C["is_post"]
    y_c = np.where(is_post, 0.0, C["y"]).astype(np.float32)
    wl_c = np.where(is_post, 0.0, C["w"] / S.w.mean()).astype(np.float32)
    tgt = dict(y=y_c, wl=wl_c, lab=C["lab"].astype(np.float32), cw=C["cw"].astype(np.float32))
    bounds = np.concatenate([[0], np.flatnonzero(np.diff(C["rec"])) + 1, [len(C["rec"])]])
    assert len(bounds) - 1 == S.n_rec
    seqs = {r: np.arange(bounds[r], bounds[r + 1]) for r in range(S.n_rec)}

    say(f"SO-029  causal GRU over the feature stream, blended with nearfar_bag + table ({stage} run)")
    say(f"{S.n_rec} recordings / {S.n_sub} subjects / {len(S.y)} pre-onset + {int(is_post.sum())} post-onset rows; "
        f"{repeats} x {args.folds}-fold CV per protocol; networks per fold: {len(hp['seeds'])}, {hp['epochs']} epochs, "
        f"{hp['hidden']} units")
    causality_check(S, C, features(C, scale(C, np.ones(len(C["rec"]), bool))), hp, device, say)

    h = hashlib.blake2b(digest_size=8)
    h.update(resume_key(S, C, args.folds, args.seed, hp).encode())
    cache = ab.RESUME_ROOT / ("so029_" + h.hexdigest())
    cache.mkdir(parents=True, exist_ok=True)
    say(f"\nresume cache {cache}: {len(list(cache.glob('r*_f*.npz')))} folds already saved "
        "(re-run the same command after a freeze to continue)")
    tgt_d = {k: torch.tensor(v, device=device) for k, v in tgt.items()}
    seqs_d = {r: torch.tensor(a, device=device) for r, a in seqs.items()}
    oof_g, first = run_cv(S, C, tgt_d, seqs_d, repeats, args.folds, args.seed, hp, device, cache, say)

    # ---- evaluation: comparator and candidates from the saved SO-028 predictions
    zb = np.load(args.base_oof)
    assert np.array_equal(zb["rec"], S.rec) and np.allclose(zb["y"], S.y)
    base = {p: zb[f"{p}_{BASE}_r1"].astype(np.float64) for p in "US"}
    ph = s26.phase_of(S.t)[:, 0].astype(float)
    held = {"U": np.ones(len(S.y), bool), "S": S.eligible[S.rec]}
    raw = {GRU: {p: oof_g[p][0] for p in "US"}, BASE: base}
    w_blend = hp["blend_w"]
    raw[BLEND] = {p: w_blend * raw[GRU][p] + (1 - w_blend) * base[p] for p in "US"}
    for w in (0.3, 0.7):
        raw[f"{BLEND}{int(10 * w)}"] = {p: w * raw[GRU][p] + (1 - w) * base[p] for p in "US"}
    preds = {v: {p: np.clip(a, 0, CAP) for p, a in d.items()} for v, d in raw.items()}
    for v in list(raw):
        if v != BASE:
            acc = {p: np.zeros(len(S.y)) for p in "US"}
            for s in range(args.table_seeds):
                fw = (np.random.default_rng([args.seed, 27, s]).permutation(S.n_sub) % t27.N_CROSS)[S.subject_idx][S.rec]
                out = t27.recalibrate(S, preds[v], True, fw, ph, ph)
                for p in "US":
                    acc[p] += out[p] / args.table_seeds
            preds[v + TAB] = acc
    # the comparator needs the table too (the base alone is not recalibrated above)
    acc = {p: np.zeros(len(S.y)) for p in "US"}
    for s in range(args.table_seeds):
        fw = (np.random.default_rng([args.seed, 27, s]).permutation(S.n_sub) % t27.N_CROSS)[S.subject_idx][S.rec]
        out = t27.recalibrate(S, preds[BASE], True, fw, ph, ph)
        for p in "US":
            acc[p] += out[p] / args.table_seeds
    preds[COMPARATOR] = acc

    def per_rec(v):
        return {p: np.bincount(S.rec, weights=S.scorer.coef * np.abs(preds[v][p] - S.y), minlength=S.n_rec)
                for p in "US"}

    names = [v for v in preds]
    pr = {v: per_rec(v) for v in names}

    def macro(v, sel=None):
        sel = np.ones(S.n_rec, bool) if sel is None else sel
        u = float(pr[v]["U"][sel].mean())
        s = float(pr[v]["S"][S.eligible & sel].mean())
        return dict(unseen=u, seen=s, macro=(u + s) / 2)

    summary: dict = {"stage": stage, "fold_seconds": first, "hp": {k: (list(v) if isinstance(v, tuple) else v)
                                                                   for k, v in hp.items()}, "absolute": {}}
    ref = json.loads((SO028_DIR / "summary-screen.json").read_text())["absolute"][COMPARATOR]["macro"]
    got = macro(COMPARATOR)["macro"]
    ok = abs(got - ref) < REPRO_TOL
    summary["reproduction_ok"] = bool(ok)
    say(f"\nREPRODUCTION {COMPARATOR} repeat-1 macro: {got:.4f} vs {ref:.4f} (SO-028 screen) -> "
        f"{'OK' if ok else 'MISMATCH'}")
    if full and not ok:
        raise SystemExit("reproduction check failed: the comparator is not SO-028's")

    say("\nW-bMAE in seconds (lower is better), repeat 1")
    say(f"  {'variant':18s} {'unseen':>8s} {'seen':>8s} {'macro':>8s}")
    for v in names:
        a = macro(v)
        summary["absolute"][v] = a
        tag = "  (comparator)" if v == COMPARATOR else "  *" if v == CANDIDATE else ""
        say(f"  {v:18s} {a['unseen']:8.2f} {a['seen']:8.2f} {a['macro']:8.2f}{tag}")

    boot = ab.make_boot(S, args.boot, args.seed)

    def gain(new, old):
        return boot(pr[old]["U"] - pr[new]["U"], pr[old]["S"] - pr[new]["S"])

    say("\nGain over the comparator (s; positive = better), 95% sleeper-level bootstrap CI")
    say(f"  {'comparison':26s} {'unseen':>22s} {'seen':>22s} {'macro':>22s}")
    gains = {}
    for v in names:
        if v in (COMPARATOR, BASE):
            continue
        g = gain(v, COMPARATOR)
        gains[v] = g
        say(f"  {v:26s} {ab.fmt(g)}")
    summary["gain"] = gains

    edges = S.bin_idx
    say("\nMAE per true-time bin (s) and mean signed error (prediction - truth), mean of the two protocols")
    say(f"  {'variant':18s} " + " ".join(f"{b:>10s}" for b in s21.BIN_LABELS) + "   |   signed error")
    summary["bin_mae"], summary["bin_bias"] = {}, {}
    for v in (BASE, GRU, COMPARATOR, CANDIDATE):
        mae = np.mean([[np.abs(preds[v][p] - S.y)[held[p] & (edges == b)].mean() for b in range(4)]
                       for p in "US"], axis=0)
        bias = np.mean([[(preds[v][p] - S.y)[held[p] & (edges == b)].mean() for b in range(4)]
                        for p in "US"], axis=0)
        summary["bin_mae"][v], summary["bin_bias"][v] = [float(x) for x in mae], [float(x) for x in bias]
        say(f"  {v:18s} " + " ".join(f"{x:10.1f}" for x in mae) + "   |   " + " ".join(f"{x:+7.1f}" for x in bias))

    onset = S.sessions["n2_onset"].to_numpy(float)
    r30 = np.mod(onset, 30.0)
    on_grid = np.isclose(r30, 0) | np.isclose(r30, 30.0)
    d_early = (np.mean((pr[CANDIDATE]["U"] - pr[COMPARATOR]["U"])[S.early]) +
               np.mean((pr[CANDIDATE]["S"] - pr[COMPARATOR]["S"])[S.early & S.eligible])) / 2
    say(f"\nEarly-onset recordings (onset <= {EARLY_ONSET_S:.0f} s): candidate change vs comparator (positive = worse) "
        f"{d_early:+.2f} s")
    say("Subsets, macro: " + "; ".join(
        f"{lbl} ({int(sel.sum())}) comparator {macro(COMPARATOR, sel)['macro']:.2f} candidate "
        f"{macro(CANDIDATE, sel)['macro']:.2f}" for lbl, sel in (("on-grid", on_grid), ("off-grid", ~on_grid),
                                                               ("test split", S.is_test))))

    g = gains[CANDIDATE]["macro"]
    verdict = g["gain"] >= SCREEN_GAIN and g["ci"][0] > 0
    say(f"\nSTAGE 1 screen (repeat 1): `{CANDIDATE}` macro gain {g['gain']:+.2f} s [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}] "
        f"(need >= {SCREEN_GAIN} and the lower end above 0)")
    say(f"  -> {'CONTINUE: write stage 2' if verdict else 'STOP: record the screen as the result'}")
    summary["rule"] = {"screen": bool(verdict)}
    summary["candidate_macro"] = macro(CANDIDATE)["macro"]

    (args.out / "summary-screen.json").write_text(json.dumps(summary, indent=2))
    (args.out / "report-screen.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(args.out / "oof_predictions-screen.npz", rec=S.rec, t=S.t, y=S.y,
                        **{f"{p}_{GRU}_r1": oof_g[p][0].astype(np.float32) for p in "US"})
    write_provenance(args.out, extra={"features": args.features, "extra": args.extra, "post": args.post,
                                      "base_oof": args.base_oof, "seed": args.seed},
                     name="provenance-screen.json")
    print(f"outputs: {args.out}")
    if args.test:
        shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    main()
