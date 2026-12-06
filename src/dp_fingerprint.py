"""Stage 5 part 3: differential privacy for one-shot silence fingerprints (PREREGISTRATION_stage5.md §3).

Released object per client: mean of per-speaker silence vectors (856-d) in a fixed public scaling (pooled stats of the
OTHER clients), each speaker vector L2-clipped to C (median norm of the other clients' speaker vectors).
Replace-one sensitivity 2C/n, analytic Gaussian mechanism (Balle & Wang 2018), delta = 1/n.

Usage: python src/dp_fingerprint.py -> results/dp_fingerprint_utility.csv, results/dp_fingerprint_attack.csv
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, summarize, speaker_agg, metrics  # noqa: E402
import fl_sim as F  # noqa: E402
import mitigation as M  # noqa: E402

warnings.filterwarnings("ignore")
torch.set_num_threads(4)
EPS = [0.5, 1.0, 2.0, 4.0, 8.0, np.inf]
SEEDS = [0, 1, 2, 3, 4]


def analytic_sigma(eps, delta, sens):
    if np.isinf(eps):
        return 0.0
    def ok(s):
        a, b = sens / (2 * s), eps * s / sens
        return norm.cdf(a - b) - np.exp(eps) * norm.cdf(-a - b) <= delta
    lo, hi = 1e-6 * sens, 1e3 * sens
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def speaker_vectors(md):
    m, d = md
    rows = np.where(d["has"])[0]
    g = m.group_id.values[rows]
    uniq = pd.unique(g)
    V = np.stack([d["l"][rows[g == u]].mean(0) for u in uniq])
    return uniq, V


def public_scaling(C, c):
    others = [speaker_vectors(C[o])[1] for o in C if o != c]
    A = np.vstack(others)
    mu, sd = A.mean(0), A.std(0) + 1e-6
    clip = float(np.median(np.linalg.norm((A - mu) / sd, axis=1)))
    return mu, sd, clip


def release(V, mu, sd, clip, eps, rng):
    Z = (V - mu) / sd
    nrm = np.linalg.norm(Z, axis=1, keepdims=True)
    Z = Z * np.minimum(1.0, clip / np.maximum(nrm, 1e-12))
    n = len(Z)
    sig = analytic_sigma(eps, 1.0 / n, 2 * clip / n)
    m = Z.mean(0) + rng.normal(0, sig, Z.shape[1]) if sig > 0 else Z.mean(0)
    return m, sig


def utility(C, cal):
    rows = []
    names = list(C)
    pub = {c: public_scaling(C, c) for c in names}
    for held in names:
        trn = [c for c in names if c != held]
        train = {c: C[c] for c in trn}
        cm = M.calib_mask(C[held], cal[held])
        test_meta = C[held][0][~cm].reset_index(drop=True)
        sd_pool = M.pooled_std([d["x"] for _, d in train.values()])
        for eps in EPS:
            t0 = time.time()
            P, sigs = [], []
            for s in SEEDS:
                rng = np.random.default_rng(10_000 + s)
                mus = {}
                for c in names:
                    mu, sd, clip = pub[c]
                    _, V = speaker_vectors(C[c])
                    m, sig = release(V, mu, sd, clip, eps, rng)
                    mus[c] = m * sd + mu            # back to raw silence-feature space
                    sigs.append(sig)
                pre = lambda c, md: ((md[1]["x"] - mus[c]) / sd_pool).astype(np.float32)
                torch.manual_seed(s)
                gen = torch.Generator().manual_seed(s)
                tr = {c: M.to_t(pre(c, md), md[0].label.values) for c, md in train.items()}
                model = M.fed(tr, gen, 0.0, None)
                p = F.predict(model, M.to_t(pre(held, C[held]), C[held][0].label.values))
                P.append(speaker_agg(test_meta, p[~cm]))
            Y = P[0].y.values
            Pm = np.stack([d.loc[P[0].index, "p"].values for d in P])
            r = summarize(Y, Pm)
            rows.append(dict(held_out=held, epsilon=eps, mean_sigma=float(np.mean(sigs)), seconds=time.time() - t0, **r))
            print(f"[utility] {held:8s} eps={eps:<4} AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f},{r['auc_ci_hi']:.3f}] "
                  f"sigma~{np.mean(sigs):.3f}", flush=True)
            pd.DataFrame(rows).to_csv(ROOT / "results" / "dp_fingerprint_utility.csv", index=False, float_format="%.4f")


def attack(C, n_splits=20):
    rows = []
    for c, md in C.items():
        if md[1]["has"].mean() < 0.3:
            continue
        mu, sd, clip = public_scaling(C, c)
        _, V = speaker_vectors(md)
        Z = (V - mu) / sd
        for eps in EPS:
            aucs, sigs = [], []
            for sp in range(n_splits):
                rng = np.random.default_rng(777 + sp)
                idx = rng.permutation(len(V))
                h = len(V) // 2
                mem, rest = idx[:h], idx[h:]
                ref, non = rest[: len(rest) // 2], rest[len(rest) // 2:]
                m, sig = release(V[mem], mu, sd, clip, eps, rng)
                sigs.append(sig)
                rbar = Z[ref].mean(0)
                score = lambda i: (Z[i] - rbar) @ (m - rbar)
                y = np.r_[np.ones(len(mem)), np.zeros(len(non))]
                s_ = np.r_[[score(i) for i in mem], [score(i) for i in non]]
                aucs.append(metrics(y, s_)["auc"])
            rows.append(dict(client=c, epsilon=eps, n_speakers_with_silence=len(V), n_members=len(V) // 2,
                             attack_auc=float(np.mean(aucs)), attack_auc_sd=float(np.std(aucs)), mean_sigma=float(np.mean(sigs))))
            print(f"[attack] {c:8s} eps={eps:<4} tracing AUC {np.mean(aucs):.3f}±{np.std(aucs):.3f}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "dp_fingerprint_attack.csv", index=False, float_format="%.4f")


def main():
    C, cal = M.load_all()
    t0 = time.time()
    attack(C)
    utility(C, cal)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
