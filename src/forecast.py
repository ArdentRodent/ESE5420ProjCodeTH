"""Evaluation, and the two least-squares baselines: per-channel AR, and PCA followed by a VAR."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import solve
from scipy.signal import fftconvolve

HORIZONS = (1, 4, 16, 32)   # samples ahead, at 160 Hz
WARMUP = 600                # first forecast origin, after the filter's start-up
SEED = 0


def boot_idx(n_subjects, B=10_000, seed=SEED):
    """Bootstrap resamples of the subjects, the same for every method."""
    return np.random.default_rng(seed).integers(0, n_subjects, (B, n_subjects))


def origins(T, warmup=WARMUP, hmax=max(HORIZONS)):
    """Forecast origins, the same for every method and horizon."""
    return np.arange(warmup, T - hmax)


def r2(Y, Yhat):
    """R^2 pooled over all channels."""
    return 1 - ((Y - Yhat) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()


def persistence(Z, t0, h):
    """Forecast every future sample by the current one."""
    return Z[t0]


def evaluate(predict, Z, h):
    """R^2 of a forecast h samples ahead."""
    t0 = origins(len(Z))
    return r2(Z[t0 + h], predict(Z, t0, h))


def fit_ar_grid(Z_train, p_grid, horizons=HORIZONS):
    """Direct h-step AR(p) for each channel. Returns {(h, p): coefficients}, with the intercept last.
    The lags are nested, so one Gram matrix per channel serves every p."""
    t0 = origins(len(Z_train)); P = max(p_grid); C = Z_train.shape[1]
    out = {(h, p): np.empty((C, p + 1)) for h in horizons for p in p_grid}
    X = np.ones((len(t0), P + 1))                  # last column is the intercept
    for c in range(C):
        z = Z_train[:, c]
        # each row is z[t], z[t-1], ..., z[t-P+1]
        X[:, :P] = sliding_window_view(z, P)[t0 - P + 1, ::-1]
        Y = z[t0[:, None] + np.array(horizons)]    # one column per horizon
        G, b = X.T @ X, X.T @ Y
        for p in p_grid:
            idx = np.r_[:p, P]                     # first p lags and the intercept
            sol = np.linalg.solve(G[np.ix_(idx, idx)], b[idx])
            for j, h in enumerate(horizons):
                out[h, p][c] = sol[:, j]
    return out


def ar_predictor(coef):
    """Forecast function for fitted AR coefficients (a convolution along time)."""
    p = coef.shape[1] - 1
    return lambda Z, t0, h: fftconvolve(Z, coef[:, :p].T, axes=0)[t0] + coef[:, p]


# ---------- PCA + VAR ----------

def pca_basis(Z_train):
    """Principal axes of the z-scored channels, sorted by variance, and the variance fraction of each."""
    evals, V = np.linalg.eigh(Z_train.T @ Z_train / len(Z_train))
    order = evals.argsort()[::-1]
    return V[:, order], evals[order] / evals.sum()


def var_columns(r, p, R, P):
    """Columns of lag_matrix that hold the first r components at the first p lags, plus the intercept."""
    return np.r_[(np.arange(r)[:, None] * P + np.arange(p)).ravel(), R * P]


def lag_matrix(S, t0, P):
    """Regressors of the VAR: P lags of each component, one component after another, then an intercept."""
    X = np.ones((len(t0), S.shape[1] * P + 1))
    for j in range(S.shape[1]):
        X[:, j * P:(j + 1) * P] = sliding_window_view(S[:, j], P)[t0 - P + 1, ::-1]
    return X


def fit_var_grid(Z_train, V, r_grid, p_grid, horizons=HORIZONS):
    """Direct h-step VAR(p) on the first r principal components. Returns {(h, r, p): coefficients}.
    Smaller models are sub-blocks of the largest one's Gram matrix, so it is computed once."""
    t0 = origins(len(Z_train)); R, P = max(r_grid), max(p_grid)
    S = Z_train @ V[:, :R]
    X = lag_matrix(S, t0, P)
    Y = np.hstack([S[t0 + h] for h in horizons])
    G, b = X.T @ X, X.T @ Y
    out = {}
    for r in r_grid:
        for p in p_grid:
            idx = var_columns(r, p, R, P)
            sol = solve(G[np.ix_(idx, idx)], b[idx], assume_a="pos")
            for i, h in enumerate(horizons):
                out[h, r, p] = sol[:, i * R:i * R + r]
    return out


def score_var_grid(Z_val, V, coefs, horizons=HORIZONS):
    """R^2 over the 64 channels for every fitted VAR.
    Uses SSE = y'y - 2 B'X'y + B'X'X B, which avoids computing each forecast. The PCA basis is orthonormal,
    so the error over channels is the error of the r components plus the variance of the dropped ones."""
    R = max(k[1] for k in coefs); P = max(k[2] for k in coefs)
    t0 = origins(len(Z_val))
    S = Z_val @ V
    X = lag_matrix(S[:, :R], t0, P)
    G = X.T @ X
    out = {}
    for h in horizons:
        Y = S[t0 + h]
        b = X.T @ Y[:, :R]
        sq = (Y ** 2).sum(0)
        Zh = Z_val[t0 + h]
        sst = ((Zh - Zh.mean(0)) ** 2).sum()
        for (hh, r, p), B in coefs.items():
            if hh != h:
                continue
            idx = var_columns(r, p, R, P)
            sse = (sq[:r].sum() - 2 * (B * b[idx, :r]).sum()
                   + (B * (G[np.ix_(idx, idx)] @ B)).sum() + sq[r:].sum())
            out[h, r, p] = 1 - sse / sst
    return out
