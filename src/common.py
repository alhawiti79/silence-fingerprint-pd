"""Shared evaluation utilities: metrics, speaker bootstrap CIs, DeLong test, data loading."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "features"


def metrics(y, p):
    """Numpy AUC (Mann-Whitney, ties handled), F1 and balanced accuracy at threshold 0.5."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return dict(auc=np.nan, f1=np.nan, bacc=np.nan)
    r = rankdata(p)
    auc = (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    yh = p >= 0.5
    tp, fp, fn = (yh & y).sum(), (yh & ~y).sum(), (~yh & y).sum()
    tn = nneg - fp
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return dict(auc=auc, f1=f1, bacc=0.5 * (tp / npos + tn / nneg))


def summarize(Y, P, n_boot=1000, seed=0):
    """Y: (n_spk,), P: (n_seeds, n_spk) speaker-level probabilities.
    Point = mean over seeds; CI = percentile bootstrap over speakers of the seed-mean metric."""
    P = np.atleast_2d(P)
    point = pd.DataFrame([metrics(Y, p) for p in P])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(Y), len(Y))
        if len(np.unique(Y[idx])) < 2:
            continue
        boots.append(pd.DataFrame([metrics(Y[idx], p[idx]) for p in P]).mean())
    boots = pd.DataFrame(boots)
    out = {"n_speakers": len(Y), "n_pd": int(np.sum(Y)), "n_hc": int(len(Y) - np.sum(Y))}
    for m in ["auc", "f1", "bacc"]:
        out[m] = point[m].mean()
        out[f"{m}_seed_sd"] = point[m].std() if len(P) > 1 else 0.0
        out[f"{m}_ci_lo"], out[f"{m}_ci_hi"] = np.percentile(boots[m], [2.5, 97.5])
    return out


def _midrank_auc_components(pos, neg):
    m, n = len(pos), len(neg)
    allp = np.concatenate([pos, neg])
    r = rankdata(allp)
    rx, ry = rankdata(pos), rankdata(neg)
    v10 = (r[:m] - rx) / n
    v01 = 1 - (r[m:] - ry) / m
    return v10.mean(), v10, v01


def delong(y, p1, p2):
    """Paired DeLong test for two correlated AUCs. Returns auc1, auc2, z, two-sided p."""
    y = np.asarray(y).astype(bool)
    a1, v10a, v01a = _midrank_auc_components(p1[y], p1[~y])
    a2, v10b, v01b = _midrank_auc_components(p2[y], p2[~y])
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    S = s10 / y.sum() + s01 / (~y).sum()
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return a1, a2, 0.0, 1.0
    z = (a1 - a2) / np.sqrt(var)
    return a1, a2, z, 2 * norm.sf(abs(z))


def load_features(name):
    """Returns meta (with group_id) and dict of arrays: wavlm (layer-mean 768), wavlm13, egemaps, langid."""
    meta = pd.read_parquet(FEAT / f"{name}_meta.parquet")
    z = np.load(FEAT / f"{name}_feats.npz")
    if "group_id" not in meta:
        meta["group_id"] = meta["speaker_id"]
    if "group" not in meta:
        meta["group"] = np.where(meta.label == 1, "PD", "HC")
    feats = {"wavlm13": z["wavlm"], "wavlm": z["wavlm"].mean(1), "egemaps": np.nan_to_num(z["egemaps"]),
             "langid": z["langid"]}
    keep = (meta["group"] != "YHC").values  # young controls excluded (age confound)
    meta = meta[keep].reset_index(drop=True)
    feats = {k: v[keep] for k, v in feats.items()}
    return meta, feats


def speaker_agg(meta, p):
    df = pd.DataFrame({"spk": meta.speaker_id.values, "y": meta.label.values, "p": p})
    return df.groupby("spk").agg(y=("y", "first"), p=("p", "mean"))
