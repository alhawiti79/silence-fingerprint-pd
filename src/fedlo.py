"""FedLO: Federated Language-Orthogonal projection.

Each client k computes, on its HEALTHY CONTROLS only, the sufficient statistics
    n_k, sum(l), sum(x), L_k^T L_k, L_k^T X_k
(l = language-ID embedding, x = speech embedding). The server sums them (stand-in for
secure aggregation), forms centred second moments, optionally projects l onto the top-k
principal directions of the pooled l-covariance (shared basis, derived from the same
aggregated statistics, so it needs no extra round), and solves a ridge regression
    W = (S_LL + lam I)^{-1} S_LX.
Every client (including unseen ones) then applies  x~ = x - W^T (P^T (l - mu_l))  locally.
Because the statistics are additive, the federated W is identical to the centralised W.

Optional DP on statistics: per-record L2 clipping (C_l, C_x) then Gaussian noise with std
sigma * sensitivity added by each client to each statistic before upload.
"""
import numpy as np


def clip_rows(A, c):
    if c is None:
        return A
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return A * np.minimum(1.0, c / np.maximum(n, 1e-12))


def client_stats(L, X, clip_l=None, clip_x=None, sigma=0.0, rng=None):
    L = clip_rows(np.asarray(L, np.float64), clip_l)
    X = clip_rows(np.asarray(X, np.float64), clip_x)
    s = {"n": float(len(L)), "sl": L.sum(0), "sx": X.sum(0), "LL": L.T @ L, "LX": L.T @ X}
    if sigma > 0:
        rng = rng or np.random.default_rng()
        cl, cx = clip_l or 1.0, clip_x or 1.0
        s["n"] += rng.normal(0, sigma)
        s["sl"] = s["sl"] + rng.normal(0, sigma * cl, s["sl"].shape)
        s["sx"] = s["sx"] + rng.normal(0, sigma * cx, s["sx"].shape)
        E = rng.normal(0, sigma * cl * cl, s["LL"].shape)
        s["LL"] = s["LL"] + np.triu(E) + np.triu(E, 1).T          # keep symmetric
        s["LX"] = s["LX"] + rng.normal(0, sigma * cl * cx, s["LX"].shape)
    return s


def aggregate(stats):
    return {k: sum(s[k] for s in stats) for k in stats[0]}


def solve(S, lam=1.0, k=32):
    n = max(S["n"], 1.0)
    mu_l, mu_x = S["sl"] / n, S["sx"] / n
    C_ll = S["LL"] / n - np.outer(mu_l, mu_l)
    C_lx = S["LX"] / n - np.outer(mu_l, mu_x)
    if k is not None and k < C_ll.shape[0]:
        evals, evecs = np.linalg.eigh((C_ll + C_ll.T) / 2)
        P = evecs[:, ::-1][:, :k]
    else:
        P = np.eye(C_ll.shape[0])
    A = P.T @ C_ll @ P
    B = P.T @ C_lx
    reg = lam * np.trace(A) / A.shape[0]
    W = np.linalg.solve(A + reg * np.eye(A.shape[0]), B)
    return {"mu_l": mu_l, "mu_x": mu_x, "P": P, "W": W}


def transform(model, L, X):
    Z = (np.asarray(L, np.float64) - model["mu_l"]) @ model["P"]
    return (np.asarray(X, np.float64) - Z @ model["W"]).astype(np.float32)


def fit_federated(clients, lam=1.0, k=32, **dp):
    """clients: list of (L_hc, X_hc) arrays held by each client."""
    return solve(aggregate([client_stats(L, X, **dp) for L, X in clients]), lam, k)


def fit_centralized(L, X, lam=1.0, k=32):
    """Reference implementation directly on pooled data (no sufficient statistics)."""
    L = np.asarray(L, np.float64); X = np.asarray(X, np.float64)
    mu_l, mu_x = L.mean(0), X.mean(0)
    Lc, Xc = L - mu_l, X - mu_x
    C_ll = Lc.T @ Lc / len(L)
    if k is not None and k < L.shape[1]:
        evals, evecs = np.linalg.eigh(C_ll)
        P = evecs[:, ::-1][:, :k]
    else:
        P = np.eye(L.shape[1])
    Z = Lc @ P
    A = Z.T @ Z / len(L)
    reg = lam * np.trace(A) / A.shape[0]
    W = np.linalg.solve(A + reg * np.eye(A.shape[0]), Z.T @ Xc / len(L))
    return {"mu_l": mu_l, "mu_x": mu_x, "P": P, "W": W}


def equivalence_check(clients, lam=1.0, k=32):
    fed = fit_federated(clients, lam, k)
    cen = fit_centralized(np.vstack([c[0] for c in clients]), np.vstack([c[1] for c in clients]), lam, k)
    # eigenvector signs are arbitrary: compare the projection operator P W, which is sign invariant
    M_f, M_c = fed["P"] @ fed["W"], cen["P"] @ cen["W"]
    Lall = np.vstack([c[0] for c in clients]); Xall = np.vstack([c[1] for c in clients])
    return {"max_abs_diff_PW": float(np.abs(M_f - M_c).max()),
            "max_abs_diff_transformed_x": float(np.abs(transform(fed, Lall, Xall) - transform(cen, Lall, Xall)).max()),
            "max_abs_PW": float(np.abs(M_c).max())}
