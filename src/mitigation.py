"""Stage 4: federated mitigation of site / recording-condition shortcuts (see PREREGISTRATION_stage4.md).

Method 1: per-client reference standardisation (hc_z, hc_center, sil_z, sil_center) + nested-selected variant.
Method 2: federated domain-adversarial head (gradient reversal on client id), lambda by within-training-client CV.
Leave-one-client-out, 5 seeds, fixed calibration subset (5 HC speakers per client, rng 2026) excluded from test for all.

Usage: python src/mitigation.py -> results/mitigation_*.csv
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, summarize, speaker_agg, delong, metrics  # noqa: E402
import fl_sim as F  # noqa: E402
import fedlo_silence as FS  # noqa: E402
import baselines  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
DX = 768
NORMS = ["hc_z", "hc_center", "sil_z", "sil_center"]
LAMS = [0.01, 0.1, 0.3, 1.0]
SEEDS = [0, 1, 2, 3, 4]
INNER_SEEDS = [0, 1]
N_CAL = 5


# ----------------------------------------------------------------------------- data
def load_all():
    C = {c: FS.load_client(n) for c, (n, _) in F.CLIENTS.items()}
    rng = np.random.default_rng(2026)
    cal = {}
    for c, (m, d) in C.items():
        hc_groups = pd.unique(m.group_id[m.label == 0])
        cal[c] = set(rng.choice(hc_groups, size=N_CAL, replace=False))
    return C, cal


def subset(md, mask):
    m, d = md
    idx = np.where(mask)[0]
    return m.iloc[idx].reset_index(drop=True), {k: v[idx] for k, v in d.items()}


def calib_mask(md, cal_groups):
    return md[0].group_id.isin(cal_groups).values


# ----------------------------------------------------------------------------- preprocessing
def pooled_std(parts):
    n = sum(len(p) for p in parts)
    mu = sum(p.sum(0) for p in parts) / n
    var = sum(((p - mu) ** 2).sum(0) for p in parts) / n
    return np.sqrt(np.maximum(var, 1e-8))


def client_ref(md, variant, ref_mask=None):
    """Local reference statistics of one client. ref_mask restricts HC reference rows (calibration subset)."""
    m, d = md
    if variant.startswith("hc"):
        r = (m.label.values == 0) if ref_mask is None else ref_mask
        X = d["x"][r]
    else:  # silence statistics: label-free, all recordings with real edge silence
        X = d["l"][d["has"]]
    return X.mean(0), X.std(0) + 1e-6


def make_preproc(train, variant, test_refs=None):
    """Returns f(client, md) -> standardised x (float32). variant in {'global'} | NORMS.
    test_refs: {client: ref_mask} for unseen clients (calibration HC rows)."""
    test_refs = test_refs or {}
    if variant == "global":
        z = F.fed_standardizer([d["x"] for _, d in train.values()])
        return lambda c, md: z(md[1]["x"])
    sd_pool = pooled_std([d["x"] for _, d in train.values()])
    cache = {}

    def f(c, md):
        if c not in cache:
            mu, sd = client_ref(md, variant, test_refs.get(c))
            cache[c] = (mu, sd if variant.endswith("_z") else sd_pool)
        mu, sd = cache[c]
        return ((md[1]["x"] - mu) / sd).astype(np.float32)
    return f


def to_t(x, y):
    x = torch.from_numpy(np.asarray(x, np.float32))
    return x[:, :DX].contiguous(), x[:, DX:].contiguous(), torch.from_numpy(y.astype(np.float32))


# ----------------------------------------------------------------------------- models
class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class GatedDANN(F.GatedFusion):
    def __init__(self, n_dom=2, lam=0.0, **kw):
        super().__init__(**kw)
        self.dom = nn.Linear(self.out.in_features, max(n_dom, 2))
        self.lam = lam

    def embed(self, x, h):
        g = torch.sigmoid(self.G(torch.cat([x, h], -1)))
        return g * torch.relu(self.A(x)) + (1 - g) * torch.relu(self.B(h))

    def forward(self, x, h, return_dom=False):
        z = self.embed(x, h)
        out = self.out(self.drop(z)).squeeze(-1)
        if return_dom:
            return out, self.dom(GRL.apply(z, self.lam))
        return out


def local_train(model, data, dom_id, epochs, gen, gp=None, mu=0.0, adv=False):
    x, h, y = data
    opt = torch.optim.Adam(model.parameters(), lr=F.HP["lr"], weight_decay=F.HP["wd"])
    lossf = nn.BCEWithLogitsLoss(pos_weight=F.pos_weight(y))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), F.HP["batch"]):
            b = perm[i:i + F.HP["batch"]]
            if len(b) < 2:
                continue
            if adv:
                out, dl = model(x[b], h[b], return_dom=True)
                loss = lossf(out, y[b]) + nn.functional.cross_entropy(dl, torch.full((len(b),), dom_id))
            else:
                loss = lossf(model(x[b], h[b]), y[b])
            if gp is not None and mu > 0:
                loss = loss + mu / 2 * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), gp))
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def fed(train_t, gen, mu=0.0, lam=None):
    """train_t: {client: tensors}. lam=None -> plain gated fusion; else DANN with GRL coefficient lam."""
    n_dom = len(train_t)
    make = lambda: GatedDANN(n_dom=n_dom, lam=lam or 0.0, p=F.HP["dropout"])
    gm = make()
    for _ in range(F.HP["rounds"]):
        gw = F.get_w(gm)
        res = []
        for j, (c, d) in enumerate(train_t.items()):
            lm = make(); F.set_w(lm, gw)
            gp = [p.detach().clone() for p in lm.parameters()] if mu > 0 else None
            local_train(lm, d, j, F.HP["local_epochs"], gen, gp, mu, adv=lam is not None)
            res.append((F.get_w(lm), len(d[2])))
        F.set_w(gm, F.flwr_aggregate(res))
    return gm


def run(train, tests, variant, seed, mu=0.0, lam=None, test_refs=None):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    pre = make_preproc(train, variant, test_refs)
    tr = {c: to_t(pre(c, md), md[0].label.values) for c, md in train.items()}
    model = fed(tr, gen, mu, lam)
    preds = {c: F.predict(model, to_t(pre(c, md), md[0].label.values)) for c, md in tests.items()}
    return preds, model, pre


# ----------------------------------------------------------------------------- selection
def select_norm(C, cal, trn):
    sc = {}
    for v in NORMS:
        a_ = []
        for a, b in [(trn[0], trn[1]), (trn[1], trn[0])]:
            cm = calib_mask(C[b], cal[b])
            test_meta = C[b][0][~cm].reset_index(drop=True)
            for s in INNER_SEEDS:
                # reference rows index the FULL client table (calibration HC of the validation client)
                pr, _, _ = run({a: C[a]}, {b: C[b]}, v, s, test_refs={b: cm} if v.startswith("hc") else None)
                ag = speaker_agg(test_meta, pr[b][~cm])
                a_.append(metrics(ag.y.values, ag.p.values)["auc"])
        sc[v] = float(np.mean(a_))
    best = sorted(NORMS, key=lambda v: (-round(sc[v], 6), NORMS.index(v)))[0]
    return best, sc


def select_lam(C, trn):
    sc = {}
    for lam in LAMS:
        aucs = []
        for s in INNER_SEEDS:
            folds = {c: list(StratifiedGroupKFold(3, shuffle=True, random_state=s).split(
                C[c][0], C[c][0].label, C[c][0].group_id)) for c in trn}
            for k in range(3):
                tr = {c: subset(C[c], np.isin(np.arange(len(C[c][0])), folds[c][k][0])) for c in trn}
                va = {c: subset(C[c], np.isin(np.arange(len(C[c][0])), folds[c][k][1])) for c in trn}
                pr, _, _ = run(tr, va, "global", s, lam=lam)
                for c in trn:
                    a = speaker_agg(va[c][0], pr[c])
                    aucs.append(metrics(a.y.values, a.p.values)["auc"])
        sc[lam] = float(np.nanmean(aucs))
    best = sorted(LAMS, key=lambda l: (-round(sc[l], 6), l))[0]
    return best, sc


# ----------------------------------------------------------------------------- probes
@torch.inference_mode()
def codes(model, x):
    model.eval()
    t = torch.from_numpy(np.asarray(x, np.float32))
    return model.embed(t[:, :DX], t[:, DX:]).numpy()


def silence_through(pre, c, md):
    """Apply the method's per-client affine preprocessing to the silence features of client c."""
    m, d = md
    fake = (m, {**d, "x": d["l"]})
    # make_preproc caches stats per client from the SPEECH table; reuse them by calling on the real table first
    pre(c, md)
    return pre(c, fake)


def site_auc(Z, site, groups):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    P = cross_val_predict(clf, Z, site, groups=groups, method="predict_proba",
                          cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))
    return roc_auc_score(site, P, multi_class="ovr", average="macro")


# ----------------------------------------------------------------------------- main
def main():
    C, cal = load_all()
    names = list(C)
    res, dl, probes, sel = [], [], [], []
    t_all = time.time()
    for held in names:
        trn = [c for c in names if c != held]
        train = {c: C[c] for c in trn}
        cm = calib_mask(C[held], cal[held])
        test_meta = C[held][0][~cm].reset_index(drop=True)
        t0 = time.time()
        best_norm, sc_norm = select_norm(C, cal, trn)
        best_lam, sc_lam = select_lam(C, trn)
        sel.append(dict(held_out=held, norm_selected=best_norm, norm_scores=str(sc_norm),
                        dann_lambda=best_lam, dann_scores=str(sc_lam), seconds=time.time() - t0))
        print(f"[{held}] selected norm={best_norm} {sc_norm} | DANN lambda={best_lam} {sc_lam} ({time.time() - t0:.0f}s)",
              flush=True)
        pd.DataFrame(sel).to_csv(ROOT / "results" / "mitigation_selection.csv", index=False)
        methods = [("fedavg", "global", 0.0, None), ("fedprox", "global", F.HP["prox_mu"], None)]
        for v in NORMS:
            methods += [(f"fedavg_{v}", v, 0.0, None), (f"fedprox_{v}", v, F.HP["prox_mu"], None)]
        methods += [("fedavg_dann", "global", 0.0, best_lam), ("fedprox_dann", "global", F.HP["prox_mu"], best_lam)]
        store, enc = {}, {}
        for name, v, mu, lam in methods:
            P = []
            for s in SEEDS:
                pr, model, pre = run(train, {held: C[held]}, v, s, mu, lam,
                                     test_refs={held: cm} if v.startswith("hc") else None)
                P.append(speaker_agg(test_meta, pr[held][~cm]))
                if s == 0:
                    enc[name] = (model, pre)
            Y = P[0].y.values
            Pm = np.stack([d.loc[P[0].index, "p"].values for d in P])
            store[name] = (Y, Pm)
            r = summarize(Y, Pm)
            sel_tag = " (selected)" if name.endswith(best_norm) else ""
            res.append(dict(held_out=held, method=name, n_calibration_hc=N_CAL, n_test_speakers=len(Y),
                             norm_selected=(v == best_norm), dann_lambda=lam, **r))
            print(f"[{held}] {name:20s} AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] "
                  f"F1 {r['f1']:.3f} BAcc {r['bacc']:.3f}{sel_tag}", flush=True)
        for name in store:
            for base in ("fedavg", "fedprox"):
                if name in ("fedavg", "fedprox"):
                    continue
                Y, Pa = store[name]; _, Pb = store[base]
                a1, a2, z, p = delong(Y, Pa.mean(0), Pb.mean(0))
                dl.append(dict(held_out=held, method=name, vs=base, auc_method=a1, auc_base=a2, z=z, p=p))
        # probes
        site = np.concatenate([[j] * len(C[c][0]) for j, c in enumerate(names)])
        groups = np.concatenate([C[c][0].group_id.values for c in names])
        for name, (model, pre) in enc.items():
            row = dict(held_out=held, method=name)
            refs = {}
            Z = np.vstack([codes(model, pre(c, C[c])) for c in names])
            row["site_decodability_auc"] = site_auc(Z, site, groups)
            m, d = C[held]
            if d["has"].mean() > 0.5:
                zs = codes(model, silence_through(pre, held, C[held]))[d["has"]]
                mk = m[d["has"]].reset_index(drop=True)
                r = baselines.evaluate(mk, zs)
                row.update(silence_probe_auc=r["auc"], silence_probe_ci_lo=r["auc_ci_lo"], silence_probe_ci_hi=r["auc_ci_hi"])
            probes.append(row)
            print(f"[{held}] probe {name:20s} site AUC {row['site_decodability_auc']:.3f} "
                  f"silence AUC {row.get('silence_probe_auc', float('nan')):.3f}", flush=True)
        pd.DataFrame(res).to_csv(ROOT / "results" / "mitigation_unseen.csv", index=False, float_format="%.4f")
        pd.DataFrame(dl).to_csv(ROOT / "results" / "mitigation_delong.csv", index=False, float_format="%.4f")
        pd.DataFrame(probes).to_csv(ROOT / "results" / "mitigation_probes.csv", index=False, float_format="%.4f")
    print(f"total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
