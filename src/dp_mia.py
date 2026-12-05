"""Stage 3A/B: per-speaker DP-SGD inside FedAvg / FedProx + speaker-level membership inference.

DP unit = speaker (group_id): a speaker's recordings form one "bag"; the per-sample gradient is the
gradient of the bag's mean recording loss (Opacus GradSampleModule on [S, R, D] tensors), clipped to C
and noised with N(0, sigma^2 C^2) per step. Poisson sampling, RDP accounting per client, delta = 1/N_spk.
eps = inf -> identical bag training without clipping / noise.

Usage:
  python src/dp_mia.py --part diag   -> results/dp_results.csv     (diagnosis AUC vs eps; within + loco)
  python src/dp_mia.py --part mia    -> results/mia_results.csv    (attack AUC vs eps)
"""
import argparse
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from opacus import GradSampleModule
from opacus.accountants.utils import get_noise_multiplier
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, summarize, speaker_agg, metrics  # noqa: E402
import fl_sim as F  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
EPS = [1.0, 2.0, 4.0, 8.0, math.inf]
CLIP = 1.0
EXP_BATCH = 16


# ----------------------------------------------------------------------------- bags
def to_bags(t, groups):
    """t = (x, h, y) recording tensors; groups = array of DP units. -> X[S,R,dx], H[S,R,dh], M[S,R], Y[S]."""
    x, h, y = t
    uniq = pd.unique(groups)
    idx = [np.where(groups == g)[0] for g in uniq]
    R = max(len(i) for i in idx)
    S = len(uniq)
    X = torch.zeros(S, R, x.shape[1]); H = torch.zeros(S, R, h.shape[1]); M = torch.zeros(S, R)
    Y = torch.zeros(S)
    for s, i in enumerate(idx):
        X[s, :len(i)] = x[i]; H[s, :len(i)] = h[i]; M[s, :len(i)] = 1; Y[s] = y[i[0]]
    return X, H, M, Y


def bag_loss(model, X, H, M, Y, pw):
    logit = model(X, H)                                   # [B, R]
    yb = Y[:, None].expand_as(logit)
    l = nn.functional.binary_cross_entropy_with_logits(logit, yb, reduction="none", pos_weight=pw)
    return (l * M).sum(1) / M.sum(1).clamp(min=1)         # [B] per-speaker loss


def sigma_for(eps, S, steps):
    if math.isinf(eps):
        return 0.0
    q = min(1.0, EXP_BATCH / S)
    return get_noise_multiplier(target_epsilon=eps, target_delta=1.0 / S, sample_rate=q, steps=steps,
                                accountant="rdp", epsilon_tolerance=0.01)


def dp_local_train(model, bags, epochs, sigma, gen, global_params=None, mu=0.0, private=True):
    X, H, M, Y = bags
    S = len(Y)
    q = min(1.0, EXP_BATCH / S)
    steps = epochs * max(1, round(1 / q))
    pw = F.pos_weight(Y)
    gsm = GradSampleModule(model)
    opt = torch.optim.Adam(gsm.parameters(), lr=F.HP["lr"], weight_decay=F.HP["wd"])
    gsm.train()
    params = [p for p in gsm.parameters() if p.requires_grad]
    for _ in range(steps):
        sel = torch.rand(S, generator=gen) < q
        opt.zero_grad(set_to_none=True)
        for p in params:
            p.grad_sample = None
        if sel.sum() > 0:
            loss = bag_loss(gsm, X[sel], H[sel], M[sel], Y[sel], pw)
            loss.sum().backward()
            gs = [p.grad_sample.reshape(p.grad_sample.shape[0], -1) for p in params]
            if private:
                norms = torch.cat(gs, 1).norm(dim=1)
                factor = (CLIP / (norms + 1e-6)).clamp(max=1.0)
            else:
                factor = torch.ones(gs[0].shape[0])
            for p in params:
                g = torch.einsum("b,b...->...", factor, p.grad_sample)
                p.grad = g
        else:
            for p in params:
                p.grad = torch.zeros_like(p)
        denom = q * S if private else max(int(sel.sum()), 1)
        for p in params:
            if private:
                p.grad = p.grad + torch.normal(0.0, sigma * CLIP, p.shape, generator=gen)
            p.grad = p.grad / denom
            if global_params is not None and mu > 0:
                p.grad = p.grad + mu * (p.detach() - global_params[id(p)])
        opt.step()
    for p in params:
        p.grad_sample = None
    return gsm._module


def fed_train_dp(train_bags, eps, mu, gen, rounds=None):
    rounds = rounds or F.HP["rounds"]
    make = lambda: F.GatedFusion(p=F.HP["dropout"])
    gm = make()
    sig = {}
    for c, b in train_bags.items():
        S = len(b[3])
        steps = rounds * F.HP["local_epochs"] * max(1, round(1 / min(1.0, EXP_BATCH / S)))
        sig[c] = sigma_for(eps, S, steps)
    for _ in range(rounds):
        gw = F.get_w(gm)
        res = []
        for c, b in train_bags.items():
            lm = make(); F.set_w(lm, gw)
            gp = {id(p): p.detach().clone() for p in lm.parameters()} if mu > 0 else None
            lm = dp_local_train(lm, b, F.HP["local_epochs"], sig[c], gen, gp, mu, private=not math.isinf(eps))
            res.append((F.get_w(lm), len(b[3])))
        F.set_w(gm, F.flwr_aggregate(res) if F.flwr_aggregate else
                [sum(w[i] * n for w, n in res) / sum(n for _, n in res) for i in range(len(res[0][0]))])
    return gm, sig


def run(train, tests, eps, mu, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tr, te = F.prepare(train, tests, use_lo=False)
    bags = {c: to_bags(tr[c], train[c][0].group_id.values) for c in tr}
    model, sig = fed_train_dp(bags, eps, mu, gen)
    return {c: F.predict(model, d) for c, d in te.items()}, sig


# ----------------------------------------------------------------------------- diagnosis vs eps
def part_diag(seeds, regimes):
    C = F.load_clients()
    rows = []
    for regime in regimes:
        for meth, mu in [("fedavg", 0.0), ("fedprox", F.HP["prox_mu"])]:
            for eps in EPS:
                t0 = time.time()
                per = {c: [] for c in C}
                sigs = []
                for s in seeds:
                    if regime == "within":
                        folds = {c: list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(
                            C[c][0], C[c][0].label, C[c][0].group_id)) for c in C}
                        oof = {c: np.zeros(len(C[c][0])) for c in C}
                        for k in range(5):
                            pr, sig = run({c: F.sub(C[c], folds[c][k][0]) for c in C},
                                          {c: F.sub(C[c], folds[c][k][1]) for c in C}, eps, mu, s * 100 + k)
                            sigs.append(sig)
                            for c in C:
                                oof[c][folds[c][k][1]] = pr[c]
                        for c in C:
                            per[c].append(speaker_agg(C[c][0], oof[c]))
                    else:
                        for held in C:
                            pr, sig = run({c: C[c] for c in C if c != held}, {held: C[held]}, eps, mu, s)
                            sigs.append(sig)
                            per[held].append(speaker_agg(C[held][0], pr[held]))
                el = time.time() - t0
                msig = np.mean([v for d in sigs for v in d.values()])
                for c, lst in per.items():
                    Y = lst[0].y.values
                    P = np.stack([d.loc[lst[0].index, "p"].values for d in lst])
                    r = summarize(Y, P)
                    rows.append({"regime": regime, "method": meth, "epsilon": eps, "client": c,
                                 "mean_noise_multiplier": msig, "seconds": el, **r})
                    print(f"{regime:6s} {meth:8s} eps={eps:<4} {c:8s} AUC {r['auc']:.3f} "
                          f"[{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] BAcc {r['bacc']:.3f} sigma~{msig:.2f} ({el:.0f}s)",
                          flush=True)
                pd.DataFrame(rows).to_csv(ROOT / "results" / "dp_results.csv", index=False, float_format="%.4f")


# ----------------------------------------------------------------------------- membership inference
def conf_score(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    py = np.where(y == 1, p, 1 - p)
    return np.log(py) - np.log(1 - py)


def part_mia(n_models=8):
    C = F.load_clients()
    # universe of DP units across clients
    units = []
    for c, (m, _) in C.items():
        for g in pd.unique(m.group_id):
            units.append((c, g))
    U = len(units)
    rows = []
    for eps in EPS:
        t0 = time.time()
        rng = np.random.default_rng(1234)
        IN = np.zeros((n_models, U), bool)
        SC = np.zeros((n_models, U))
        for t in range(n_models):
            inmask = {}
            for c, (m, _) in C.items():
                gs = pd.unique(m.group_id)
                chosen = set(rng.choice(gs, size=len(gs) // 2, replace=False))
                inmask[c] = chosen
            for u, (c, g) in enumerate(units):
                IN[t, u] = g in inmask[c]
            train = {c: F.sub(C[c], np.where(C[c][0].group_id.isin(inmask[c]).values)[0]) for c in C}
            pr, _ = run(train, C, eps, 0.0, 5000 + t)
            for u, (c, g) in enumerate(units):
                k = (C[c][0].group_id == g).values
                SC[t, u] = conf_score(pr[c][k], C[c][0].label.values[k]).mean()
        # (i) threshold attack: per target model AUC of score, members vs non-members
        thr = [metrics(IN[t], SC[t])["auc"] for t in range(n_models)]
        # (ii) LiRA-lite online, leave-one-model-out, global variances
        lira = []
        for t in range(n_models):
            sh = [i for i in range(n_models) if i != t]
            s_in = np.where(IN[sh], SC[sh], np.nan)
            s_out = np.where(~IN[sh], SC[sh], np.nan)
            mu_in = np.nanmean(s_in, 0); mu_out = np.nanmean(s_out, 0)
            sd_in = np.nanstd(s_in) + 1e-6; sd_out = np.nanstd(s_out) + 1e-6
            mu_in = np.where(np.isnan(mu_in), np.nanmean(s_in), mu_in)
            mu_out = np.where(np.isnan(mu_out), np.nanmean(s_out), mu_out)
            x = SC[t]
            lr = (-0.5 * ((x - mu_in) / sd_in) ** 2 - np.log(sd_in)) - (-0.5 * ((x - mu_out) / sd_out) ** 2 - np.log(sd_out))
            lira.append(metrics(IN[t], lr)["auc"])
        r = dict(epsilon=eps, n_units=U, n_models=n_models,
                 threshold_attack_auc=np.mean(thr), threshold_attack_auc_sd=np.std(thr),
                 lira_attack_auc=np.mean(lira), lira_attack_auc_sd=np.std(lira), seconds=time.time() - t0)
        rows.append(r)
        print(f"MIA eps={eps:<4} threshold AUC {r['threshold_attack_auc']:.3f}±{r['threshold_attack_auc_sd']:.3f}  "
              f"LiRA AUC {r['lira_attack_auc']:.3f}±{r['lira_attack_auc_sd']:.3f} ({r['seconds']:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results" / "mia_results.csv", index=False, float_format="%.4f")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["diag", "mia"], required=True)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--regimes", nargs="+", default=["within", "loco"])
    ap.add_argument("--eps", nargs="+", type=float, default=None)
    args = ap.parse_args()
    global EPS
    if args.eps:
        EPS = args.eps
    if args.part == "diag":
        part_diag(list(range(args.seeds)), args.regimes)
    else:
        part_mia()


if __name__ == "__main__":
    main()
