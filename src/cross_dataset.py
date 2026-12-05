"""E4: cross-dataset / cross-language tests on read speech.

Sources: MDVR-KCL ReadText (English), Italian PVS read text B1+B2 (elderly HC vs PD).
  * train EN -> test IT, train IT -> test EN  (leave-one-language-out)
  * pooled training with grouped 5-fold CV, scored per dataset
Each with WavLM layer-mean, eGeMAPS, concat; and a "+LO" variant where the WavLM part is
projected with the language-orthogonal map fitted on the TRAINING healthy controls only.
LR with inner grouped CV for C; 5 seeds (inner-CV shuffles); speaker bootstrap CIs.

Usage: python src/cross_dataset.py -> results/cross_dataset.csv
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_features, summarize, speaker_agg  # noqa: E402
from baselines import fit_predict  # noqa: E402
import fedlo  # noqa: E402

warnings.filterwarnings("ignore")
SEEDS = [0, 1, 2, 3, 4]


def get(name, task=None):
    meta, f = load_features(name)
    if task:
        k = (meta.task == task).values
        meta, f = meta[k].reset_index(drop=True), {a: b[k] for a, b in f.items()}
    return meta, f


def feats(f, lo_model=None):
    x = f["wavlm"] if lo_model is None else fedlo.transform(lo_model, f["langid"], f["wavlm"])
    return {"wavlm_layermean": x, "egemaps": f["egemaps"], "concat": np.hstack([x, f["egemaps"]])}


def lo_fit(parts):
    """parts: list of (meta, feats) training sets; fit on their HC only."""
    return fedlo.fit_federated([(f["langid"][m.label.values == 0], f["wavlm"][m.label.values == 0])
                                for m, f in parts], lam=1.0, k=32)


def main():
    D = {"en_mdvr_read": get("mdvr_kcl", "ReadText"), "it_pvs_read": get("italian_pvs_read")}
    rows = []
    names = list(D)
    # 1) leave-one-language-out
    for tr in names:
        for te in names:
            if tr == te:
                continue
            (mtr, ftr), (mte, fte) = D[tr], D[te]
            for lo in (False, True):
                lm = lo_fit([D[tr]]) if lo else None
                Ftr, Fte = feats(ftr, lm), feats(fte, lm)
                for fn in Ftr:
                    P, Y = [], None
                    for s in SEEDS:
                        p = fit_predict(Ftr[fn], mtr.label.values, mtr.group_id.values, Fte[fn], s)
                        a = speaker_agg(mte, p)
                        P.append(a.p.values); Y = a.y.values
                    r = summarize(Y, np.stack(P))
                    rows.append({"setting": "cross", "train": tr, "test": te, "features": fn + ("+LO" if lo else ""), **r})
                    print(f"{tr:>13s} -> {te:13s} {fn + ('+LO' if lo else ''):20s} AUC {r['auc']:.3f} "
                          f"[{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] BAcc {r['bacc']:.3f}", flush=True)
    # 2) pooled training, grouped CV within each dataset, folds trained on both
    for lo in (False, True):
        out = {n: [] for n in names}
        for s in SEEDS:
            folds = {n: list(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(
                D[n][0], D[n][0].label, D[n][0].group_id)) for n in names}
            preds = {n: {fn: np.zeros(len(D[n][0])) for fn in ("wavlm_layermean", "egemaps", "concat")} for n in names}
            for k in range(5):
                tr_parts = [(D[n][0].iloc[folds[n][k][0]].reset_index(drop=True),
                             {a: b[folds[n][k][0]] for a, b in D[n][1].items()}) for n in names]
                lm = lo_fit(tr_parts) if lo else None
                Ftr = [feats(f, lm) for _, f in tr_parts]
                ytr = np.concatenate([m.label.values for m, _ in tr_parts])
                gtr = np.concatenate([m.group_id.values for m, _ in tr_parts])
                for fn in preds[names[0]]:
                    Xtr = np.vstack([F[fn] for F in Ftr])
                    for n in names:
                        te = folds[n][k][1]
                        Xte = feats({a: b[te] for a, b in D[n][1].items()}, lm)[fn]
                        preds[n][fn][te] = fit_predict(Xtr, ytr, gtr, Xte, s)
            for n in names:
                out[n].append({fn: speaker_agg(D[n][0], preds[n][fn]) for fn in preds[n]})
        for n in names:
            for fn in out[n][0]:
                Y = out[n][0][fn].y.values
                P = np.stack([o[fn].loc[out[n][0][fn].index, "p"].values for o in out[n]])
                r = summarize(Y, P)
                rows.append({"setting": "pooled_cv", "train": "+".join(names), "test": n,
                             "features": fn + ("+LO" if lo else ""), **r})
                print(f"{'pooled':>13s} -> {n:13s} {fn + ('+LO' if lo else ''):20s} AUC {r['auc']:.3f} "
                      f"[{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] BAcc {r['bacc']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "cross_dataset.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
