"""E1-fed: federated simulation across three PD speech clients.

Clients: MDVR-KCL (EN, read + spontaneous), Italian PVS read (IT, elderly HC vs PD), Iyer /a/ (EN, phone).
Inputs per recording: x = WavLM-base-plus layer-mean (768), h = eGeMAPS (88), l = VoxLingua107 ECAPA (256).

Methods
  local         each client trains on its own data only
  central       pooled training (upper reference, no privacy)
  fedavg        FedAvg  (weighted by n_k, aggregation via flwr.server.strategy.aggregate)
  fedprox       FedProx (mu = 0.01)
  fedavg_lo     FedAvg + FedLO (language-orthogonal projection of x, stats from training HC only)
  central_lo    central + FedLO (ablation)
  hybrid_central / hybrid_fedavg   re-implementation of the Sensors 2025 hybrid head
                (early concat -> 512 residual dense block -> attention block -> 128 -> 2)
Head for our methods: gated fusion  g = sigmoid(W_g [x~; h]),  z = g*A x~ + (1-g)*B h  -> linear.

Regimes
  within   per-client StratifiedGroupKFold(5) by speaker; each fold trains on all clients' train folds
  loco     leave-one-client-out: train on 2 clients, test on the unseen client/language

Speaker-level AUC / F1 / BAcc, 5 seeds, speaker bootstrap CIs, paired DeLong fedavg_lo vs fedavg.
Standardisation uses federated (summed) mean/var of the training clients - exact, no raw data shared.
The training loop takes an optional `dp` hook so DP-SGD (Opacus, per-speaker) can be added next.

Flower note: the round logic mirrors Flower's FedAvg/FedProx strategies and reuses Flower's
aggregate(); Ray-based flwr.simulation was not used (Windows, 8 GB RAM, CPU only).

Usage: python src/fl_sim.py [--seeds 5] -> results/fl_results.csv, results/fl_delong.csv
"""
import argparse
import copy
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_features, summarize, speaker_agg, delong  # noqa: E402
import fedlo  # noqa: E402

try:
    from flwr.server.strategy.aggregate import aggregate as flwr_aggregate
except Exception:  # pragma: no cover
    flwr_aggregate = None

warnings.filterwarnings("ignore")
torch.set_num_threads(4)

CLIENTS = {"mdvr_en": ("mdvr_kcl", None), "pvs_it": ("italian_pvs_read", None), "iyer_en": ("iyer_figshare", None)}
HP = dict(lr=1e-3, wd=1e-4, batch=32, central_epochs=60, rounds=30, local_epochs=2, prox_mu=0.01, dropout=0.3)


# ----------------------------------------------------------------------------- models
class GatedFusion(nn.Module):
    def __init__(self, dx=768, dh=88, d=64, p=0.3):
        super().__init__()
        self.A, self.B = nn.Linear(dx, d), nn.Linear(dh, d)
        self.G = nn.Linear(dx + dh, d)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(d, 1)

    def forward(self, x, h):
        g = torch.sigmoid(self.G(torch.cat([x, h], -1)))
        z = g * torch.relu(self.A(x)) + (1 - g) * torch.relu(self.B(h))
        return self.out(self.drop(z)).squeeze(-1)


class Hybrid(nn.Module):
    """Sensors 2025 style: early concat -> 512 residual dense block -> attention block -> 128 -> 2."""
    def __init__(self, dx=768, dh=88, p=0.3):
        super().__init__()
        self.inp = nn.Linear(dx + dh, 512)
        self.res = nn.Sequential(nn.ReLU(), nn.Dropout(p), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512))
        self.att = nn.Linear(512, 512)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(p), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x, h):
        z = self.inp(torch.cat([x, h], 1))
        z = z + self.res(z)
        z = z * torch.sigmoid(self.att(z))          # feature-wise attention gate
        lo = self.head(z)
        return lo[:, 1] - lo[:, 0]       # logit of PD (2-way softmax == sigmoid of the difference)


# ----------------------------------------------------------------------------- data
def load_clients():
    C = {}
    for c, (name, task) in CLIENTS.items():
        m, f = load_features(name)
        if task:
            k = (m.task == task).values
            m, f = m[k].reset_index(drop=True), {a: b[k] for a, b in f.items()}
        C[c] = (m, f)
    return C


def fed_standardizer(parts):
    """Exact federated mean/std: clients send n, sum, sum of squares."""
    n = sum(len(p) for p in parts)
    s = sum(p.sum(0) for p in parts)
    ss = sum((p.astype(np.float64) ** 2).sum(0) for p in parts)
    mu = s / n
    sd = np.sqrt(np.maximum(ss / n - mu ** 2, 1e-8))
    return lambda a: ((a - mu) / sd).astype(np.float32)


def prepare(train, tests, use_lo):
    """train: dict client -> (meta, feats) ; tests: dict client -> (meta, feats).
    Returns tensors per client after (optional) FedLO and federated standardisation."""
    lo = None
    if use_lo:
        lo = fedlo.fit_federated([(f["langid"][m.label.values == 0], f["wavlm"][m.label.values == 0])
                                  for m, f in train.values()], lam=1.0, k=32)
    X = lambda f: f["wavlm"] if lo is None else fedlo.transform(lo, f["langid"], f["wavlm"])
    zx = fed_standardizer([X(f) for _, f in train.values()])
    zh = fed_standardizer([f["egemaps"] for _, f in train.values()])
    pack = lambda m, f: (torch.from_numpy(zx(X(f))), torch.from_numpy(zh(f["egemaps"])),
                         torch.from_numpy(m.label.values.astype(np.float32)))
    return {c: pack(*v) for c, v in train.items()}, {c: pack(*v) for c, v in tests.items()}


# ----------------------------------------------------------------------------- training
def pos_weight(y):
    p = float(y.sum()); n = float(len(y) - p)
    return torch.tensor(n / max(p, 1.0))


def train_epochs(model, data, epochs, gen, global_params=None, mu=0.0, dp=None):
    x, h, y = data
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight(y))
    if dp is not None:                       # hook for the DP-SGD stage (Opacus)
        model, opt, data = dp(model, opt, data)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), HP["batch"]):
            b = perm[i:i + HP["batch"]]
            if len(b) < 2:
                continue
            loss = lossf(model(x[b], h[b]), y[b])
            if global_params is not None and mu > 0:
                loss = loss + mu / 2 * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def get_w(m):
    return [p.detach().cpu().numpy().copy() for p in m.state_dict().values()]


def set_w(m, ws):
    m.load_state_dict({k: torch.from_numpy(np.asarray(w)) for k, w in zip(m.state_dict().keys(), ws)})


def fed_train(make, train, gen, mu=0.0):
    gm = make()
    for _ in range(HP["rounds"]):
        res = []
        gw = get_w(gm)
        for c, d in train.items():
            lm = make(); set_w(lm, gw)
            gp = [p.detach().clone() for p in lm.parameters()] if mu > 0 else None
            train_epochs(lm, d, HP["local_epochs"], gen, gp, mu)
            res.append((get_w(lm), len(d[2])))
        if flwr_aggregate is not None:
            set_w(gm, flwr_aggregate(res))
        else:
            tot = sum(n for _, n in res)
            set_w(gm, [sum(w[i] * n for w, n in res) / tot for i in range(len(res[0][0]))])
    return gm


def central_train(make, train, gen):
    cat = [torch.cat([d[i] for d in train.values()]) for i in range(3)]
    return train_epochs(make(), cat, HP["central_epochs"], gen)


@torch.inference_mode()
def predict(model, d):
    model.eval()
    return torch.sigmoid(model(d[0], d[1])).numpy()


METHODS = {
    "local":          dict(model="gated", lo=False, mode="local"),
    "central":        dict(model="gated", lo=False, mode="central"),
    "central_lo":     dict(model="gated", lo=True, mode="central"),
    "fedavg":         dict(model="gated", lo=False, mode="fed", mu=0.0),
    "fedprox":        dict(model="gated", lo=False, mode="fed", mu=HP["prox_mu"]),
    "fedavg_lo":      dict(model="gated", lo=True, mode="fed", mu=0.0),
    "hybrid_central": dict(model="hybrid", lo=False, mode="central"),
    "hybrid_fedavg":  dict(model="hybrid", lo=False, mode="fed", mu=0.0),
}


def run_method(spec, train, tests, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    make = (lambda: GatedFusion(p=HP["dropout"])) if spec["model"] == "gated" else (lambda: Hybrid(p=HP["dropout"]))
    tr, te = prepare(train, tests, spec["lo"])
    if spec["mode"] == "local":
        return {c: predict(central_train(make, {c: tr[c]}, gen), te[c]) for c in te if c in tr}
    model = central_train(make, tr, gen) if spec["mode"] == "central" else fed_train(make, tr, gen, spec.get("mu", 0.0))
    return {c: predict(model, d) for c, d in te.items()}


def sub(mf, idx):
    m, f = mf
    return m.iloc[idx].reset_index(drop=True), {a: b[idx] for a, b in f.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--regimes", nargs="+", default=["within", "loco"])
    args = ap.parse_args()
    C = load_clients()
    seeds = list(range(args.seeds))
    rows, dl_rows, timing = [], [], []
    store = {}  # (regime, method, client) -> (Y, P[seed, spk])
    for regime in args.regimes:
        for meth in args.methods:
            if regime == "loco" and meth == "local":
                continue
            t0 = time.time()
            per_client = {c: [] for c in C}
            for s in seeds:
                if regime == "within":
                    folds = {c: list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(
                        C[c][0], C[c][0].label, C[c][0].group_id)) for c in C}
                    oof = {c: np.zeros(len(C[c][0])) for c in C}
                    for k in range(5):
                        train = {c: sub(C[c], folds[c][k][0]) for c in C}
                        tests = {c: sub(C[c], folds[c][k][1]) for c in C}
                        pr = run_method(METHODS[meth], train, tests, s * 100 + k)
                        for c in C:
                            oof[c][folds[c][k][1]] = pr[c]
                    for c in C:
                        per_client[c].append(speaker_agg(C[c][0], oof[c]))
                else:
                    for held in C:
                        train = {c: C[c] for c in C if c != held}
                        pr = run_method(METHODS[meth], train, {held: C[held]}, s)
                        per_client[held].append(speaker_agg(C[held][0], pr[held]))
            el = time.time() - t0
            timing.append(dict(regime=regime, method=meth, seconds=el))
            for c, lst in per_client.items():
                Y = lst[0].y.values
                P = np.stack([d.loc[lst[0].index, "p"].values for d in lst])
                store[(regime, meth, c)] = (Y, P)
                r = summarize(Y, P)
                rows.append({"regime": regime, "method": meth, "client": c, **r})
                print(f"{regime:6s} {meth:15s} {c:8s} AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] "
                      f"F1 {r['f1']:.3f} BAcc {r['bacc']:.3f}  ({el:.0f}s)", flush=True)
    for regime in args.regimes:
        for c in C:
            for a, b in [("fedavg_lo", "fedavg"), ("central_lo", "central")]:
                if (regime, a, c) in store and (regime, b, c) in store:
                    Y, Pa = store[(regime, a, c)]
                    _, Pb = store[(regime, b, c)]
                    a1, a2, z, p = delong(Y, Pa.mean(0), Pb.mean(0))
                    dl_rows.append(dict(regime=regime, client=c, method_a=a, method_b=b,
                                        auc_a=a1, auc_b=a2, z=z, p=p))
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "results" / "fl_results.csv", index=False, float_format="%.4f")
    pd.DataFrame(dl_rows).to_csv(ROOT / "results" / "fl_delong.csv", index=False, float_format="%.4f")
    pd.DataFrame(timing).to_csv(ROOT / "results" / "fl_timings.csv", index=False, float_format="%.1f")
    macro = res.groupby(["regime", "method"])[["auc", "f1", "bacc"]].mean().round(3)
    print(macro.to_string())
    print(pd.DataFrame(dl_rows).round(4).to_string())


if __name__ == "__main__":
    main()
