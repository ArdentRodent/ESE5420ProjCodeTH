"""Linear state-space model fitted by subspace identification (canonical variate analysis).

Model:     x[t+1] = A x[t] + K e[t],   y[t] = C x[t] + e[t]
Forecast:  y_hat[t+h] = C A^(h-1) x[t+1|t], with x[t+1|t] from the Kalman filter
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import cholesky, solve_discrete_lyapunov, solve_triangular, svd

from .forecast import HORIZONS, WARMUP, origins, r2


def past_future(Y, t, s):
    """The s samples before each t, and the s samples from t onward, stacked into rows."""
    W = sliding_window_view(Y, s, axis=0)
    ms = Y.shape[1] * s
    return W[t - s].reshape(len(t), ms), W[t].reshape(len(t), ms)


def fit_ssid(Y, s, orders, warmup=WARMUP, lam=1e-10):
    """Fit every order from one SVD. Returns {order: (A, C, K)} and the canonical correlations.
    lam: ridge on the past and future covariances, relative to their mean diagonal. Filtered EEG needs it
    because its past covariance is nearly singular."""
    t = np.arange(max(s, warmup), len(Y) - s + 1)
    past, fut = past_future(Y, t, s)
    N = len(t)
    Cpp, Cff, Cfp = past.T @ past / N, fut.T @ fut / N, fut.T @ past / N
    ridge = lambda C: C + lam * np.trace(C) / len(C) * np.eye(len(C))
    Lp, Lf = cholesky(ridge(Cpp), lower=True), cholesky(ridge(Cff), lower=True)
    # The canonical correlations are the singular values of the whitened past-future covariance
    M = solve_triangular(Lf, solve_triangular(Lp, Cfp.T, lower=True).T, lower=True)
    _, cc, Vt = svd(M, full_matrices=False)
    # Orders are nested: the states of order n are the first n columns
    X = past @ solve_triangular(Lp, Vt[:max(orders)].T, lower=True, trans="T")
    y = Y[t]
    models = {}
    for n in orders:
        x = X[:, :n]
        C = np.linalg.lstsq(x, y, rcond=None)[0].T
        e = y - x @ C.T
        AK = np.linalg.lstsq(np.hstack([x[:-1], e[:-1]]), x[1:], rcond=None)[0].T
        models[n] = (AK[:, :n], C, AK[:, n:])
    return models, cc


def clip_unstable(A, rmax=0.999):
    """Shrink eigenvalues with modulus above rmax to rmax. Returns the matrix and how many were shrunk."""
    lam, W = np.linalg.eig(A)
    bad = np.abs(lam) > rmax
    if not bad.any():
        return A, 0
    lam[bad] *= rmax / np.abs(lam[bad])
    return (W @ np.diag(lam) @ np.linalg.inv(W)).real, int(bad.sum())


def stabilize(model, rmax=0.999):
    """Shrink unstable eigenvalues of A and of the filter matrix F = A - K C.
    Returns (A, C, K, F) and how many were shrunk in A and in F."""
    A, C, K = model
    A, na = clip_unstable(A, rmax)
    F, nf = clip_unstable(A - K @ C, rmax)
    return (A, C, K, F), na, nf


def kalman_states(Y, A, C, K, F=None):
    """Kalman-filter states x[t|t-1], one row per t, starting from zero: x[t+1|t] = F x[t|t-1] + K y[t]."""
    if F is None:
        F = A - K @ C
    KY = Y @ K.T
    Xp = np.zeros((len(Y) + 1, len(A)))
    for t in range(len(Y)):
        Xp[t + 1] = F @ Xp[t] + KY[t]
    return Xp


def score_ssm(Y, model, horizons=HORIZONS):
    """{h: R^2} of the iterated forecast. model is (A, C, K), or (A, C, K, F) from stabilize()."""
    A, C, K, *F = model
    Xp = kalman_states(Y, A, C, K, *F)
    t0 = origins(len(Y))
    return {h: r2(Y[t0 + h], Xp[t0 + 1] @ (C @ np.linalg.matrix_power(A, h - 1)).T) for h in horizons}


def simulate(n, m, T, rng, radius=(0.8, 0.98), snr=1.0, burn=1000):
    """Random system of known order n (n/2 damped oscillations) with m noisy outputs.
    Returns a function that simulates a new (T, m) recording each time it is called."""
    A = np.zeros((n, n))
    for i in range(n // 2):
        rad, th = rng.uniform(*radius), rng.uniform(0.05, np.pi - 0.05)
        A[2 * i:2 * i + 2, 2 * i:2 * i + 2] = rad * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = Q @ A @ Q.T
    C = rng.standard_normal((m, n))
    signal_var = np.diag(C @ solve_discrete_lyapunov(A, np.eye(n)) @ C.T).mean()
    noise_sd = np.sqrt(signal_var / snr)

    def run():
        W = rng.standard_normal((T + burn, n))
        x = np.zeros((T + burn, n))
        for t in range(T + burn - 1):
            x[t + 1] = A @ x[t] + W[t]
        return x[burn:] @ C.T + noise_sd * rng.standard_normal((T, m))
    return run


def simulated_runs(n, rng):
    """Two recordings of one simulated system, z-scored like runs 4 and 8 of the EEG."""
    run = simulate(n, m=64, T=19680, rng=rng)
    fit, val = run(), run()
    mu, sd = fit.mean(0), fit.std(0)
    return (fit - mu) / sd, (val - mu) / sd


def fit_direct(Y, model, horizons=HORIZONS):
    """Direct readout: least squares from the Kalman states to y[t+h], one matrix per horizon."""
    Xp = kalman_states(Y, *model)
    t0 = origins(len(Y))
    X = Xp[t0 + 1]
    L = cholesky(X.T @ X, lower=True)
    return {h: solve_triangular(L, solve_triangular(L, X.T @ Y[t0 + h], lower=True), lower=True, trans="T").T
            for h in horizons}


def score_direct(Y, model, D):
    """{h: R^2} of the direct readout."""
    Xp = kalman_states(Y, *model)
    t0 = origins(len(Y))
    return {h: r2(Y[t0 + h], Xp[t0 + 1] @ Dh.T) for h, Dh in D.items()}
