"""Speaker-independent baselines.

Per dataset (and per task where a dataset has several tasks, plus all tasks pooled):
  StratifiedGroupKFold(5) grouped by speaker, repeated over 5 seeds.
  Model: StandardScaler + L2 logistic regression, C tuned by inner grouped 3-fold CV.
  Feature sets: (i) WavLM mean over 13 layers (768-d), (ii) eGeMAPS (88-d), (iii) concat.
Speaker-level score = mean P(PD) over that speaker's recordings in the test fold.
Metrics: AUC, F1 (thr 0.5), balanced accuracy. Point estimate = mean over seeds;
95% CI = percentile bootstrap over speakers (1000 resamples, metric averaged over seeds).

Usage: python src/baselines.py  ->  results/baselines.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pd_datasets import ROOT  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 1000
CS = np.logspace(-4, 1, 6)


def load(name):
    meta = pd.read_parquet(ROOT / "features" / f"{name}_meta.parquet")
    z = np.load(ROOT / "features" / f"{name}_feats.npz")
    wavlm = z["wavlm"].mean(axis=1)
    eg = np.nan_to_num(z["egemaps"])
    if "group_id" not in meta:
        meta["group_id"] = meta["speaker_id"]
    keep = np.ones(len(meta), bool)
    if "group" in meta:  # Italian PVS: drop young healthy controls (age confound)
        keep = (meta["group"] != "YHC").values
    meta = meta[keep].reset_index(drop=True)
    wavlm, eg = wavlm[keep], eg[keep]
    return meta, {"wavlm_layermean": wavlm, "egemaps": eg, "concat": np.hstack([wavlm, eg])}


def fit_predict(Xtr, ytr, gtr, Xte, seed):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    n_inner = min(3, len(np.unique(gtr[ytr == 1])), len(np.unique(gtr[ytr == 0])))
    if n_inner >= 2:
        model = GridSearchCV(model, {"logisticregression__C": CS}, scoring="roc_auc",
                             cv=StratifiedGroupKFold(n_inner, shuffle=True, random_state=seed))
        model.fit(Xtr, ytr, groups=gtr)
    else:
        model.fit(Xtr, ytr)
    return model.predict_proba(Xte)[:, 1]


def speaker_oof(meta, X, seed):
    y, g = meta.label.values, meta.group_id.values  # CV grouping unit
    p = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, g):
        p[te] = fit_predict(X[tr], y[tr], g[tr], X[te], seed)
    df = pd.DataFrame({"spk": meta.speaker_id.values, "y": y, "p": p}).groupby("spk").agg(y=("y", "first"), p=("p", "mean"))
    return df


def metrics(y, p):
    """Fast numpy AUC (Mann-Whitney with ties), F1 and balanced accuracy at 0.5."""
    y = y.astype(bool)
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


def evaluate(meta, X):
    per_seed = [speaker_oof(meta, X, s) for s in SEEDS]
    spk = per_seed[0].index
    Y = per_seed[0].y.values
    P = np.stack([d.loc[spk, "p"].values for d in per_seed])  # seeds x speakers
    point = pd.DataFrame([metrics(Y, P[i]) for i in range(len(SEEDS))])
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(Y), len(Y))
        if len(np.unique(Y[idx])) < 2:
            continue
        boots.append(pd.DataFrame([metrics(Y[idx], P[i, idx]) for i in range(len(SEEDS))]).mean())
    boots = pd.DataFrame(boots)
    out = {"n_speakers": len(Y), "n_pd": int(Y.sum()), "n_hc": int((1 - Y).sum())}
    for m in ["auc", "f1", "bacc"]:
        out[m] = point[m].mean()
        out[f"{m}_seed_sd"] = point[m].std()
        out[f"{m}_ci_lo"], out[f"{m}_ci_hi"] = np.percentile(boots[m], [2.5, 97.5])
    return out


def main():
    names = sorted(p.name.replace("_meta.parquet", "") for p in (ROOT / "features").glob("*_meta.parquet"))
    rows = []
    for name in names:
        meta, feats = load(name)
        tasks = sorted(meta.task.unique())
        subsets = [("all", np.ones(len(meta), bool))]
        if len(tasks) > 1:
            subsets += [(t, (meta.task == t).values) for t in tasks]
        for tname, mask in subsets:
            m = meta[mask].reset_index(drop=True)
            for fname, X in feats.items():
                r = evaluate(m, X[mask])
                r = {"dataset": name, "task": tname, "features": fname, "n_recordings": int(mask.sum()), **r}
                print(f"{name:14s} {tname:20s} {fname:16s} AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] "
                      f"F1 {r['f1']:.3f} BAcc {r['bacc']:.3f}", flush=True)
                rows.append(r)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "baselines.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
