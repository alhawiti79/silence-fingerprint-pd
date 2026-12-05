"""Stage 3C: FedLO-silence (variant b) with pre-registered nested selection (PREREGISTRATION_stage3.md).

l = standardised [silence WavLM layer-mean ; silence eGeMAPS] of the same recording (client-mean imputed when the
recording has < 0.3 s of edge silence); x = standardised [speech WavLM layer-mean ; speech eGeMAPS].
Sufficient statistics from training clients -> PCA(k) of l -> ridge W -> x~ = x - W^T P^T (l - mu_l).
Selection of (variant, k, lambda) per held-out client by inner leave-one-training-client-out only.

Usage: python src/fedlo_silence.py -> results/fedlo_silence_*.csv
"""
import itertools
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, FEAT, summarize, speaker_agg, delong, metrics  # noqa: E402
import fedlo  # noqa: E402
import fl_sim as F  # noqa: E402
import baselines  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
GRID = list(itertools.product(["hc", "all"], [8, 16, 32, 64], [0.1, 1.0, 10.0]))
INNER_SEEDS = [0, 1]
SEEDS = [0, 1, 2, 3, 4]
DX = 768


def load_client(name):
    meta = pd.read_parquet(FEAT / f"{name}_meta.parquet")
    z = np.load(FEAT / f"{name}_feats.npz")
    s = np.load(FEAT / f"{name}_silence_feats.npz")
    if "group_id" not in meta:
        meta["group_id"] = meta["speaker_id"]
    keep = (meta["group"] != "YHC").values if "group" in meta else np.ones(len(meta), bool)
    x = np.hstack([z["wavlm"].mean(1), np.nan_to_num(z["egemaps"])])
    l = np.hstack([s["wavlm"], s["egemaps"]]).astype(np.float64)
    has = np.isfinite(l).all(1)
    l[~has] = np.nanmean(l[has], 0)          # client-local imputation with its own mean silence vector
    return meta[keep].reset_index(drop=True), {"x": x[keep], "l": np.nan_to_num(l[keep]), "has": has[keep]}


def standardizers(train):
    zx = F.fed_standardizer([d["x"] for _, d in train.values()])
    zl = F.fed_standardizer([d["l"] for _, d in train.values()])
    return zx, zl


def fit_proj(train, zx, zl, variant, k, lam):
    parts = []
    for m, d in train.values():
        sel = d["has"] & ((m.label.values == 0) if variant == "hc" else True)
        parts.append((zl(d["l"][sel]), zx(d["x"][sel])))
    return fedlo.fit_federated(parts, lam=lam, k=k)


def tensors(m, d, zx, zl, proj):
    x = zx(d["x"])
    if proj is not None:
        x = fedlo.transform(proj, zl(d["l"]), x)
    x = torch.from_numpy(np.asarray(x, np.float32))
    return x[:, :DX].contiguous(), x[:, DX:].contiguous(), torch.from_numpy(m.label.values.astype(np.float32))


def train_eval(train, tests, cfg, seed, mu=0.0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    zx, zl = standardizers(train)
    proj = fit_proj(train, zx, zl, *cfg) if cfg is not None else None
    tr = {c: tensors(m, d, zx, zl, proj) for c, (m, d) in train.items()}
    te = {c: tensors(m, d, zx, zl, proj) for c, (m, d) in tests.items()}
    model = F.fed_train(lambda: F.GatedFusion(p=F.HP["dropout"]), tr, gen, mu)
    return {c: F.predict(model, t) for c, t in te.items()}


def spk_auc(m, p):
    a = speaker_agg(m, p)
    return metrics(a.y.values, a.p.values)["auc"]


def main():
    C = {c: load_client(n) for c, (n, _) in F.CLIENTS.items()}
    names = list(C)
    sel_rows, res_rows, dl_rows, sc_rows = [], [], [], []
    t_all = time.time()
    for held in names:
        trn = [c for c in names if c != held]
        # ---------------- nested selection on the training clients only
        t0 = time.time()
        scores = []
        for cfg in GRID:
            aucs = []
            for a, b in [(trn[0], trn[1]), (trn[1], trn[0])]:
                for s in INNER_SEEDS:
                    p = train_eval({a: C[a]}, {b: C[b]}, cfg, s)[b]
                    aucs.append(spk_auc(C[b][0], p))
            scores.append((cfg, float(np.mean(aucs))))
            sel_rows.append(dict(held_out=held, variant=cfg[0], k=cfg[1], lam=cfg[2], inner_auc=np.mean(aucs)))
        # tie-break: highest AUC, then smaller k, larger lambda, hc first
        best = sorted(scores, key=lambda t: (-round(t[1], 6), t[0][1], -t[0][2], t[0][0] != "hc"))[0][0]
        print(f"[{held}] selected {best} (inner AUC {dict(scores)[best]:.3f}) in {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(sel_rows).to_csv(ROOT / "results" / "fedlo_silence_selection.csv", index=False, float_format="%.4f")
        # ---------------- final unseen-client evaluation
        train = {c: C[c] for c in trn}
        preds = {}
        for meth, cfg, mu in [("fedavg", None, 0.0), ("fedprox", None, F.HP["prox_mu"]),
                              ("fedavg_flos", best, 0.0), ("fedprox_flos", best, F.HP["prox_mu"])]:
            P = []
            for s in SEEDS:
                p = train_eval(train, {held: C[held]}, cfg, s, mu)[held]
                P.append(speaker_agg(C[held][0], p))
            Y = P[0].y.values
            Pm = np.stack([d.loc[P[0].index, "p"].values for d in P])
            preds[meth] = (Y, Pm)
            r = summarize(Y, Pm)
            res_rows.append(dict(held_out=held, method=meth, config=str(cfg), **r))
            print(f"[{held}] {meth:13s} AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] "
                  f"F1 {r['f1']:.3f} BAcc {r['bacc']:.3f}", flush=True)
        for a, b in [("fedavg_flos", "fedavg"), ("fedavg_flos", "fedprox"), ("fedprox_flos", "fedprox")]:
            Y, Pa = preds[a]; _, Pb = preds[b]
            a1, a2, z, p = delong(Y, Pa.mean(0), Pb.mean(0))
            dl_rows.append(dict(held_out=held, method_a=a, method_b=b, auc_a=a1, auc_b=a2, z=z, p=p))
        # ---------------- shortcut test on the held-out client's silence (only clients with real silence)
        m, d = C[held]
        if d["has"].mean() > 0.5:
            zx, zl = standardizers(train)
            proj_out = fit_proj(train, zx, zl, *best)
            proj_in = fit_proj({held: C[held]}, *standardizers({held: C[held]}), *best)
            zl_in = standardizers({held: C[held]})[1]
            keep = d["has"]
            mk = m[keep].reset_index(drop=True)
            L_out = zl(d["l"][keep]); L_in = zl_in(d["l"][keep])
            rm = lambda L, pj: L - (L - pj["mu_l"]) @ pj["P"] @ pj["P"].T
            X = zx(d["x"]); Xt = fedlo.transform(proj_out, zl(d["l"]), X)
            for label, feats_ in [("silence_unprojected", L_out),
                                  ("silence_minus_P_out_of_client", rm(L_out, proj_out)),
                                  ("silence_minus_P_in_client", rm(L_in, proj_in)),
                                  ("speech_removed_component_x_minus_xtilde", (X - Xt)[keep])]:
                r = baselines.evaluate(mk, np.asarray(feats_, np.float64))
                sc_rows.append(dict(held_out=held, config=str(best), probe=label, **r))
                print(f"[{held}] shortcut probe {label:42s} AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}]",
                      flush=True)
        pd.DataFrame(res_rows).to_csv(ROOT / "results" / "fedlo_silence_unseen.csv", index=False, float_format="%.4f")
        pd.DataFrame(dl_rows).to_csv(ROOT / "results" / "fedlo_silence_delong.csv", index=False, float_format="%.4f")
        pd.DataFrame(sc_rows).to_csv(ROOT / "results" / "fedlo_silence_shortcut.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(dl_rows).round(4).to_string())
    print(f"total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
