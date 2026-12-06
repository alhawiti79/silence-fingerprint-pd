"""Shortcut audit for multi-site speech-based disease detection.

Three checks, all speaker-independent (grouped by speaker) and model-agnostic (logistic regression):
  (a) silence-only probe   - can the label be predicted from non-speech (leading/trailing silence) alone?
  (b) site decodability    - can the recording site be predicted from the speech features?
  (c) leave-one-site-out   - AUC on an unseen site vs within-site cross-validated AUC.

Input (generic mode):
  --meta  table (.csv or .parquet) with columns: site, speaker_id, label (1 = patient, 0 = control)
  --feats .npz with array 'speech' (n_rec x d) and optionally 'silence' (n_rec x d', NaN rows = no silence)
Input (project mode):
  --project  uses this repository's extracted features (MDVR-KCL, Italian PVS read, Iyer).

Output: <out>.csv with all numbers and <out>.txt with a plain-language verdict.
Example:
  python src/audit.py --project --out results/audit
  python src/audit.py --meta my_meta.csv --feats my_feats.npz --out my_audit
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import summarize, speaker_agg  # noqa: E402
from baselines import evaluate, fit_predict  # noqa: E402

warnings.filterwarnings("ignore")
THRESH = dict(silence_auc_lo=0.60, site_auc=0.90, loso_gap=0.10)


def load_project():
    import fedlo_silence as FS
    import fl_sim as F
    metas, S, Q = [], [], []
    for c, (name, _) in F.CLIENTS.items():
        m, d = FS.load_client(name)
        m = m.copy(); m["site"] = c
        metas.append(m)
        S.append(d["x"])
        q = d["l"].copy(); q[~d["has"]] = np.nan
        Q.append(q)
    return pd.concat(metas, ignore_index=True), np.vstack(S), np.vstack(Q)


def load_generic(meta_path, feats_path):
    meta = pd.read_parquet(meta_path) if meta_path.endswith(".parquet") else pd.read_csv(meta_path)
    z = np.load(feats_path)
    sil = z["silence"] if "silence" in z.files else None
    return meta, z["speech"], sil


def site_probe(meta, X):
    sites = pd.factorize(meta.site)[0]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
    P = cross_val_predict(clf, X, sites, groups=meta.group_id, method="predict_proba",
                          cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))
    if P.shape[1] == 2:
        return roc_auc_score(sites, P[:, 1])
    return roc_auc_score(sites, P, multi_class="ovr", average="macro")


def loso(meta, X, seeds=(0, 1, 2, 3, 4)):
    rows = []
    for s in meta.site.unique():
        te = (meta.site == s).values
        mt = meta[te].reset_index(drop=True)
        P = []
        for sd in seeds:
            p = fit_predict(X[~te], meta.label.values[~te], meta.group_id.values[~te], X[te], sd)
            P.append(speaker_agg(mt, p))
        Y = P[0].y.values
        r_out = summarize(Y, np.stack([d.loc[P[0].index, "p"].values for d in P]))
        r_in = evaluate(mt, X[te])
        rows.append(dict(site=s, loso_auc=r_out["auc"], loso_ci_lo=r_out["auc_ci_lo"], loso_ci_hi=r_out["auc_ci_hi"],
                         within_auc=r_in["auc"], within_ci_lo=r_in["auc_ci_lo"], within_ci_hi=r_in["auc_ci_hi"],
                         gap=r_in["auc"] - r_out["auc"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", action="store_true")
    ap.add_argument("--meta"); ap.add_argument("--feats")
    ap.add_argument("--out", default="audit")
    a = ap.parse_args()
    meta, X, Sil = load_project() if a.project else load_generic(a.meta, a.feats)
    meta = meta.reset_index(drop=True)
    if "group_id" not in meta:
        meta["group_id"] = meta["speaker_id"]
    rows, verdict = [], []
    # (a) silence-only probe per site
    if Sil is not None:
        for s in meta.site.unique():
            k = (meta.site == s).values & np.isfinite(Sil).all(1)
            if k.sum() < 20 or meta.label[k].nunique() < 2:
                rows.append(dict(check="silence_probe", site=s, note=f"skipped ({int(k.sum())} recordings with silence)"))
                continue
            r = evaluate(meta[k].reset_index(drop=True), Sil[k])
            rows.append(dict(check="silence_probe", site=s, auc=r["auc"], ci_lo=r["auc_ci_lo"], ci_hi=r["auc_ci_hi"],
                             n_speakers=r["n_speakers"]))
            if r["auc_ci_lo"] > THRESH["silence_auc_lo"]:
                verdict.append(f"[FLAG] {s}: the label is predictable from silence alone (AUC {r['auc']:.2f}, "
                               f"95% CI {r['auc_ci_lo']:.2f}-{r['auc_ci_hi']:.2f}). Recording conditions differ between groups.")
    # (b) site decodability
    if meta.site.nunique() > 1:
        sa = site_probe(meta, X)
        rows.append(dict(check="site_decodability", site="all", auc=sa))
        if sa > THRESH["site_auc"]:
            verdict.append(f"[FLAG] Recording site is decodable from the speech features (macro AUC {sa:.2f}); "
                           f"pooled or federated models can exploit site identity.")
        # (c) leave-one-site-out
        for r in loso(meta, X):
            rows.append(dict(check="leave_one_site_out", site=r["site"], auc=r["loso_auc"], ci_lo=r["loso_ci_lo"],
                             ci_hi=r["loso_ci_hi"], within_auc=r["within_auc"], gap=r["gap"]))
            if r["gap"] > THRESH["loso_gap"]:
                verdict.append(f"[FLAG] {r['site']}: AUC drops from {r['within_auc']:.2f} (within-site CV) to "
                               f"{r['loso_auc']:.2f} on an unseen site (gap {r['gap']:.2f}).")
    if not verdict:
        verdict.append("No shortcut flag raised at the configured thresholds.")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False, float_format="%.4f")
    txt = "Shortcut audit\n" + f"thresholds: {THRESH}\n\n" + "\n".join(verdict) + "\n"
    out.with_suffix(".txt").write_text(txt, encoding="utf-8")
    print(pd.DataFrame(rows).round(3).to_string())
    print(txt)


if __name__ == "__main__":
    main()
