"""Stage 5 parts 1-2: SC-FiLM (silence-conditioned FiLM) + label-free threshold calibration.
See PREREGISTRATION_stage5.md.

Usage: python src/scfilm.py -> results/scfilm_*.csv, results/calibration.csv
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, summarize, speaker_agg, delong, metrics  # noqa: E402
import fl_sim as F  # noqa: E402
import mitigation as M  # noqa: E402
import baselines  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
GRID = list(itertools.product(["rec", "site"], [8, 32]))
SEEDS = [0, 1, 2, 3, 4]
INNER_SEEDS = [0, 1]
DX = 768


# ----------------------------------------------------------------------------- conditioning
def cond_builder(train, level, k):
    """Federated silence standardiser + PCA basis from training clients' sufficient statistics."""
    parts = [d["l"][d["has"]] for _, d in train.values()]
    zl = F.fed_standardizer(parts)
    Z = [zl(p).astype(np.float64) for p in parts]
    n = sum(len(z) for z in Z)
    mu = sum(z.sum(0) for z in Z) / n
    cov = sum(z.T @ z for z in Z) / n - np.outer(mu, mu)
    ev, V = np.linalg.eigh((cov + cov.T) / 2)
    P = V[:, ::-1][:, :k]

    def s_of(md):
        m, d = md
        L = zl(d["l"]).astype(np.float64)
        has = d["has"]
        L[~has] = L[has].mean(0)
        if level == "rec":
            S = (L - mu) @ P
        else:
            fp = np.concatenate([(L[has].mean(0) - mu) @ P, L[has].std(0) @ P])
            S = np.repeat(fp[None], len(L), 0)
        return S.astype(np.float32)
    dim = k if level == "rec" else 2 * k
    return s_of, dim


class SCFiLM(F.GatedFusion):
    def __init__(self, dcond, p=0.3):
        super().__init__(p=p)
        dfull = 768 + 88
        self.gam = nn.Sequential(nn.Linear(dcond, 32), nn.ReLU(), nn.Linear(32, dfull))
        self.bet = nn.Sequential(nn.Linear(dcond, 32), nn.ReLU(), nn.Linear(32, dfull))
        for net in (self.gam, self.bet):
            nn.init.zeros_(net[2].weight); nn.init.zeros_(net[2].bias)

    def modulate(self, x, h, s):
        xx = torch.cat([x, h], -1)
        xx = (1 + torch.tanh(self.gam(s))) * xx + self.bet(s)
        return xx[..., :DX], xx[..., DX:]

    def embed(self, x, h, s):
        x, h = self.modulate(x, h, s)
        g = torch.sigmoid(self.G(torch.cat([x, h], -1)))
        return g * torch.relu(self.A(x)) + (1 - g) * torch.relu(self.B(h))

    def forward(self, x, h, s):
        return self.out(self.drop(self.embed(x, h, s))).squeeze(-1)


def local_train(model, data, epochs, gen, gp=None, mu=0.0):
    x, h, y, s = data
    opt = torch.optim.Adam(model.parameters(), lr=F.HP["lr"], weight_decay=F.HP["wd"])
    lossf = nn.BCEWithLogitsLoss(pos_weight=F.pos_weight(y))
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), F.HP["batch"]):
            b = perm[i:i + F.HP["batch"]]
            if len(b) < 2:
                continue
            loss = lossf(model(x[b], h[b], s[b]), y[b])
            if gp is not None and mu > 0:
                loss = loss + mu / 2 * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), gp))
            opt.zero_grad(); loss.backward(); opt.step()


def tens(pre, s_of, c, md):
    x = torch.from_numpy(pre(c, md))
    return (x[:, :DX].contiguous(), x[:, DX:].contiguous(),
            torch.from_numpy(md[0].label.values.astype(np.float32)), torch.from_numpy(s_of(md)))


def run_film(train, tests, cfg, seed, mu=0.0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    pre = M.make_preproc(train, "sil_center")
    s_of, dim = cond_builder(train, *cfg)
    tr = {c: tens(pre, s_of, c, md) for c, md in train.items()}
    make = lambda: SCFiLM(dim, p=F.HP["dropout"])
    gm = make()
    for _ in range(F.HP["rounds"]):
        gw = F.get_w(gm)
        res = []
        for c, d in tr.items():
            lm = make(); F.set_w(lm, gw)
            gp = [p.detach().clone() for p in lm.parameters()] if mu > 0 else None
            local_train(lm, d, F.HP["local_epochs"], gen, gp, mu)
            res.append((F.get_w(lm), len(d[2])))
        F.set_w(gm, F.flwr_aggregate(res))
    gm.eval()
    out = {}
    with torch.inference_mode():
        for c, md in tests.items():
            x, h, _, s = tens(pre, s_of, c, md)
            out[c] = torch.sigmoid(gm(x, h, s)).numpy()
    return out, gm, pre, s_of


# ----------------------------------------------------------------------------- calibration
def em_prior(p, pi_s, iters=100, tol=1e-6):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pi = pi_s
    for _ in range(iters):
        w1, w0 = pi / pi_s, (1 - pi) / (1 - pi_s)
        q = w1 * p / (w1 * p + w0 * (1 - p))
        new = q.mean()
        if abs(new - pi) < tol:
            pi = new
            break
        pi = new
    w1, w0 = pi / pi_s, (1 - pi) / (1 - pi_s)
    return w1 * p / (w1 * p + w0 * (1 - p)), pi


def cls_metrics(y, yhat):
    y = y.astype(bool); yhat = yhat.astype(bool)
    sens = (yhat & y).sum() / max(y.sum(), 1)
    spec = (~yhat & ~y).sum() / max((~y).sum(), 1)
    tp, fp, fn = (yhat & y).sum(), (yhat & ~y).sum(), (~yhat & y).sum()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return dict(bacc=(sens + spec) / 2, f1=f1, sens=sens, spec=spec, pred_pos_rate=yhat.mean())


def calibrate(y, p, pi_train):
    rows = []
    rows.append(dict(calib="fixed0.5", **cls_metrics(y, p >= 0.5)))
    thr = np.quantile(p, 1 - pi_train)
    rows.append(dict(calib="quantile", **cls_metrics(y, p >= thr)))
    q, pi_hat = em_prior(p, pi_train)
    rows.append(dict(calib="em_prior", pi_hat=pi_hat, **cls_metrics(y, q >= 0.5)))
    t80 = np.quantile(p[y == 0], 0.80)
    rows.append(dict(calib="oracle_sens_at_spec0.80", sens=float((p[y == 1] > t80).mean()), spec=0.80))
    return rows


# ----------------------------------------------------------------------------- main
def main():
    C, cal = M.load_all()
    names = list(C)
    lam_sel = pd.read_csv(ROOT / "results" / "mitigation_selection.csv").set_index("held_out").dann_lambda.to_dict()
    res, dl, sel, cal_rows, probes = [], [], [], [], []
    t_all = time.time()
    for held in names:
        trn = [c for c in names if c != held]
        train = {c: C[c] for c in trn}
        cm = M.calib_mask(C[held], cal[held])
        test_meta = C[held][0][~cm].reset_index(drop=True)
        # pi_train at speaker level
        spk = pd.concat([C[c][0].groupby("speaker_id").label.first() for c in trn])
        pi_train = float(spk.mean())
        # nested selection
        t0 = time.time()
        sc = {}
        for cfg in GRID:
            aucs = []
            for a, b in [(trn[0], trn[1]), (trn[1], trn[0])]:
                cmb = M.calib_mask(C[b], cal[b])
                tm = C[b][0][~cmb].reset_index(drop=True)
                for s in INNER_SEEDS:
                    pr, *_ = run_film({a: C[a]}, {b: C[b]}, cfg, s)
                    ag = speaker_agg(tm, pr[b][~cmb])
                    aucs.append(metrics(ag.y.values, ag.p.values)["auc"])
            sc[cfg] = float(np.mean(aucs))
        best = sorted(GRID, key=lambda g: (-round(sc[g], 6), g[0] != "rec", g[1]))[0]
        sel.append(dict(held_out=held, selected=str(best), scores=str(sc), seconds=time.time() - t0))
        print(f"[{held}] SC-FiLM selected {best} {sc} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(sel).to_csv(ROOT / "results" / "scfilm_selection.csv", index=False)
        # final runs
        lam = lam_sel[held]
        methods = [("fedprox", "global", F.HP["prox_mu"], None), ("fedavg_sil_center", "sil_center", 0.0, None),
                   ("fedprox_sil_center", "sil_center", F.HP["prox_mu"], None),
                   ("fedavg_dann", "global", 0.0, lam), ("fedprox_dann", "global", F.HP["prox_mu"], lam),
                   ("fedavg_scfilm", "film", 0.0, None), ("fedprox_scfilm", "film", F.HP["prox_mu"], None)]
        store, enc = {}, {}
        for name, v, mu, lm in methods:
            P = []
            for s in SEEDS:
                if v == "film":
                    pr, model, pre, s_of = run_film(train, {held: C[held]}, best, s, mu)
                    if s == 0:
                        enc[name] = ("film", model, pre, s_of)
                else:
                    pr, model, pre = M.run(train, {held: C[held]}, v, s, mu, lm)
                    if s == 0:
                        enc[name] = ("plain", model, pre, None)
                P.append(speaker_agg(test_meta, pr[held][~cm]))
            Y = P[0].y.values
            Pm = np.stack([d.loc[P[0].index, "p"].values for d in P])
            store[name] = (Y, Pm)
            r = summarize(Y, Pm)
            res.append(dict(held_out=held, method=name, config=str(best) if v == "film" else "", **r))
            print(f"[{held}] {name:20s} AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] BAcc {r['bacc']:.3f}",
                  flush=True)
            if name in ("fedprox", "fedavg_sil_center", "fedprox_sil_center", "fedavg_scfilm", "fedprox_scfilm"):
                for row in calibrate(Y, Pm.mean(0), pi_train):
                    cal_rows.append(dict(held_out=held, method=name, pi_train=pi_train,
                                         pi_true=float(Y.mean()), **row))
        for a, bs in [("fedavg_scfilm", ["fedprox", "fedavg_sil_center", "fedavg_dann"]),
                      ("fedprox_scfilm", ["fedprox", "fedprox_sil_center", "fedprox_dann"])]:
            for b in bs:
                Y, Pa = store[a]; _, Pb = store[b]
                a1, a2, z, p = delong(Y, Pa.mean(0), Pb.mean(0))
                dl.append(dict(held_out=held, method=a, vs=b, auc_method=a1, auc_base=a2, z=z, p=p))
        # probes
        site = np.concatenate([[j] * len(C[c][0]) for j, c in enumerate(names)])
        groups = np.concatenate([C[c][0].group_id.values for c in names])
        for name, (kind, model, pre, s_of) in enc.items():
            if kind == "film":
                model.eval()
                with torch.inference_mode():
                    def cd(c, md, xx=None):
                        x = torch.from_numpy(pre(c, md) if xx is None else xx)
                        return model.embed(x[:, :DX], x[:, DX:], torch.from_numpy(s_of(md))).numpy()
                    Z = np.vstack([cd(c, C[c]) for c in names])
                    zs = cd(held, C[held], M.silence_through(pre, held, C[held]))
            else:
                Z = np.vstack([M.codes(model, pre(c, C[c])) for c in names])
                zs = M.codes(model, M.silence_through(pre, held, C[held]))
            row = dict(held_out=held, method=name, site_decodability_auc=M.site_auc(Z, site, groups))
            m, d = C[held]
            if d["has"].mean() > 0.5:
                r = baselines.evaluate(m[d["has"]].reset_index(drop=True), zs[d["has"]])
                row.update(silence_probe_auc=r["auc"], silence_probe_ci_lo=r["auc_ci_lo"], silence_probe_ci_hi=r["auc_ci_hi"])
            probes.append(row)
        pd.DataFrame(res).to_csv(ROOT / "results" / "scfilm_unseen.csv", index=False, float_format="%.4f")
        pd.DataFrame(dl).to_csv(ROOT / "results" / "scfilm_delong.csv", index=False, float_format="%.4f")
        pd.DataFrame(probes).to_csv(ROOT / "results" / "scfilm_probes.csv", index=False, float_format="%.4f")
        pd.DataFrame(cal_rows).to_csv(ROOT / "results" / "calibration.csv", index=False, float_format="%.4f")
    print(f"total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
