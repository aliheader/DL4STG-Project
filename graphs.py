"""Sensor graphs for graph-guided Chronos-2 mixing (Part 2, Step C).

Every graph is [N, N] with row = receiving sensor and column = sending sensor, weights in [0, 1] and
self-loop 1. Anything estimated from data (pcorr, homophily) uses the training period only.
"""
import numpy as np
import pandas as pd


def _finish(W):
    W = np.clip(np.asarray(W, np.float32), 0, 1).copy()
    np.fill_diagonal(W, 1.0)
    return W


def _top_neighbours(W, k):
    # keep the k largest positive incoming weights per row (self excluded), then self-loop 1
    off = np.asarray(W, np.float32).copy()
    np.fill_diagonal(off, 0)
    out = np.zeros_like(off)
    rows = np.arange(len(off))[:, None]
    idx = np.argsort(-off, axis=1, kind="stable")[:, :k]
    out[rows, idx] = off[rows, idx]
    return _finish(np.where(out > 0, out, 0))


# ---- physical graphs ----
def road(data):
    # DCRNN A[i, j] is the road distance kernel from i to j, so j upstream of i sends to i: receiver form A.T
    return _finish(data["A_dist"].T)


def road_rev(data):
    return _finish(data["A_dist"])


def dist(data):
    return _finish(data["A_dist"])                       # Beijing: symmetric Gaussian kernel on station distance


def wind(data, anchors):
    # time-varying: the wind graph of the last context hour t-1, already row = receiver -> [A, N, N]
    W = np.clip(data["A_wind"][np.asarray(anchors) - 1].astype(np.float32), 0, 1)
    W[:, np.arange(W.shape[1]), np.arange(W.shape[1])] = 1.0
    return W


def topk(W, k=8):
    return _top_neighbours(W, k)


def diffusion(data, t=1.0, k=8):
    # heat kernel on the symmetrised road graph, top-k neighbours per row, rows rescaled to max 1
    from scipy.linalg import expm
    A = np.asarray(data["A_dist"], np.float64)
    S = np.maximum(A, A.T)
    d = S.sum(1)
    Dm = np.diag(1 / np.sqrt(np.maximum(d, 1e-12)))
    K = expm(-t * (np.eye(len(S)) - Dm @ S @ Dm))
    K = _top_neighbours(K, k).astype(np.float64)
    off = K.copy(); np.fill_diagonal(off, 0)
    off /= np.maximum(off.max(1, keepdims=True), 1e-12)
    return _finish(off)


# ---- control ----
def random_like(W, seed):
    # same number of off-diagonal edges as W, placed uniformly at random off the diagonal,
    # with W's off-diagonal edge weights shuffled onto them; self-loop 1
    W = np.asarray(W, np.float32); N = len(W)
    off = ~np.eye(N, dtype=bool)
    w = W[off][W[off] > 0]
    r = np.random.default_rng(seed)
    flat = np.zeros(N * (N - 1), np.float32)
    flat[r.choice(N * (N - 1), size=len(w), replace=False)] = r.permutation(w)
    R = np.zeros((N, N), np.float32); R[off] = flat
    return _finish(R)


# ---- functional graph ----
def deseasonalise(data, sp):
    # training data minus the per-sensor time-of-week mean, NaN -> 0  ([T_train, N])
    X = data["X"][:sp["tr_end"]].astype(np.float64)
    t = data["times"][:sp["tr_end"]]
    step = (data["times"][1] - data["times"][0]).total_seconds() / 60
    slot = (t.dayofweek.values * (1440 // step) + (t.hour.values * 60 + t.minute.values) // step).astype(int)
    mean = pd.DataFrame(X).groupby(slot).transform("mean").values
    return np.nan_to_num(X - mean)


def pcorr(data, sp, k):
    from sklearn.covariance import LedoitWolf
    P = LedoitWolf().fit(deseasonalise(data, sp)).precision_
    d = np.sqrt(np.diag(P))
    pc = -P / np.outer(d, d)
    return _top_neighbours(np.where(pc > 0, pc, 0), k)


# ---- statistics ----
def series_corr(data, sp):
    Z = deseasonalise(data, sp)
    with np.errstate(invalid="ignore", divide="ignore"):
        Cr = np.corrcoef(Z.T)
    return np.nan_to_num(Cr)


def stats(name, W, corr, dataset, seed=None):
    """Edges per row (incoming, self excluded) and the homophily check: mean correlation of the deseasonalised
    training series over linked pairs vs over all pairs (= the expected value for random pairs).
    For a time-varying graph [A, N, N], pairs are weighted by how often they are linked."""
    W = np.asarray(W)
    W3 = W[None] if W.ndim == 2 else W
    N = W3.shape[-1]
    off = ~np.eye(N, dtype=bool)
    E = (W3 > 0) & off                                   # [A, N, N]
    per_row = E.sum(2).ravel()
    freq = E.mean(0)                                     # fraction of windows each pair is linked
    linked = float((freq * corr).sum() / freq.sum()) if freq.sum() else float("nan")
    return dict(dataset=dataset, graph=name, seed=seed if seed is not None else "",
                n_edges=float(E.sum((1, 2)).mean()), density=float(E.sum((1, 2)).mean() / (N * (N - 1))),
                edges_per_row_mean=float(per_row.mean()), edges_per_row_min=int(per_row.min()),
                edges_per_row_max=int(per_row.max()),
                corr_linked=linked, corr_random_pairs=float(corr[off].mean()))
