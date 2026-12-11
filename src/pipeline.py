"""Scores for one subject at a time, and the statistics behind the paper's tables."""
import json
import os

import numpy as np

from . import eeg_utils as eu, forecast as fc, ssid

# Hyperparameters of each method
PARAMS = {"AR": ["p"], "PCA+VAR": ["r", "p"], "SSM": ["r", "s", "lam"], "SSM direct": ["r", "s", "lam"]}


# ---------- fitting on run 4 and scoring ----------

def ssm_rows(s, Z_fit, Z_score, orders, depths, lams, direct=True):
    """R^2 of the state-space model, and of its direct readout, at every grid point."""
    rows = []
    for lam in lams:
        for depth in depths:
            models, _ = ssid.fit_ssid(Z_fit, depth, orders, lam=lam)    # one SVD serves every order
            for r, m in models.items():
                model, clip_A, clip_F = ssid.stabilize(m)
                setting = dict(subject=s, r=r, s=depth, lam=lam)
                rows += [dict(setting, method="SSM", h=h, r2=v, clip_A=clip_A, clip_F=clip_F)
                         for h, v in ssid.score_ssm(Z_score, model).items()]
                if direct:
                    D = ssid.fit_direct(Z_fit, model)
                    rows += [dict(setting, method="SSM direct", h=h, r2=v)
                             for h, v in ssid.score_direct(Z_score, model, D).items()]
    return rows


def validate_subject(s, grids, channels=None, direct=False):
    """Run-8 R^2 of every method on the full grids. channels: indices to keep (all by default)."""
    Z = eu.load_subject(s)
    if channels is not None:
        Z = {run: z[:, channels] for run, z in Z.items()}

    rows = [dict(subject=s, h=h, method="persist", r2=fc.evaluate(fc.persistence, Z[8], h)) for h in fc.HORIZONS]
    for (h, p), coef in fc.fit_ar_grid(Z[4], grids["p_ar"]).items():
        rows.append(dict(subject=s, h=h, method="AR", p=p, r2=fc.evaluate(fc.ar_predictor(coef), Z[8], h)))

    V, frac = fc.pca_basis(Z[4])
    scores = fc.score_var_grid(Z[8], V, fc.fit_var_grid(Z[4], V, grids["r_var"], grids["p_var"]))
    rows += [dict(subject=s, h=h, method="PCA+VAR", r=r, p=p, r2=v, pc1_frac=frac[0]) for (h, r, p), v in scores.items()]

    return rows + ssm_rows(s, Z[4], Z[8], grids["r_ssm"], grids["s"], grids["lam"], direct)


def validate_orders(s, orders, depths, lams):
    """Run-8 R^2 of the state-space model at orders beyond the original grid."""
    Z = eu.load_subject(s)
    return ssm_rows(s, Z[4], Z[8], orders, depths, lams)


def test_subject(s, models, grids, run=12):
    """R^2 on the test run for the models in `models` (see tuned_models) and nothing else."""
    Z = eu.load_subject(s, runs=(4, run))
    want = {m: [(h, dict(setting)) for method, h, setting in models if method == m] for m in PARAMS}

    rows = [dict(subject=s, h=h, method="persist", r2=fc.evaluate(fc.persistence, Z[run], h)) for h in fc.HORIZONS]
    coefs = fc.fit_ar_grid(Z[4], grids["p_ar"])
    rows += [dict(subject=s, h=h, method="AR", p=st["p"], r2=fc.evaluate(fc.ar_predictor(coefs[h, st["p"]]), Z[run], h))
             for h, st in want["AR"]]

    V, frac = fc.pca_basis(Z[4])
    coefs = fc.fit_var_grid(Z[4], V, grids["r_var"], grids["p_var"])
    coefs = {(h, st["r"], st["p"]): coefs[h, st["r"], st["p"]] for h, st in want["PCA+VAR"]}
    rows += [dict(subject=s, h=h, method="PCA+VAR", r=r, p=p, r2=v, pc1_frac=frac[0])
             for (h, r, p), v in fc.score_var_grid(Z[run], V, coefs).items()]

    # Fit each (lam, depth) once, then score only the orders and horizons that were tuned to it
    for lam, depth in sorted({(st["lam"], st["s"]) for m in ("SSM", "SSM direct") for _, st in want[m]}):
        horizons = {m: {} for m in ("SSM", "SSM direct")}               # {method: {order: horizons}}
        for m in horizons:
            for h, st in want[m]:
                if (st["lam"], st["s"]) == (lam, depth):
                    horizons[m].setdefault(st["r"], []).append(h)
        orders = sorted(set(horizons["SSM"]) | set(horizons["SSM direct"]))
        for r, m in ssid.fit_ssid(Z[4], depth, orders, lam=lam)[0].items():
            model, clip_A, clip_F = ssid.stabilize(m)
            setting = dict(subject=s, r=r, s=depth, lam=lam)
            if r in horizons["SSM"]:
                rows += [dict(setting, method="SSM", h=h, r2=v, clip_A=clip_A, clip_F=clip_F)
                         for h, v in ssid.score_ssm(Z[run], model, horizons["SSM"][r]).items()]
            if r in horizons["SSM direct"]:
                D = ssid.fit_direct(Z[4], model, horizons["SSM direct"][r])
                rows += [dict(setting, method="SSM direct", h=h, r2=v)
                         for h, v in ssid.score_direct(Z[run], model, D).items()]
    return rows


def ar_subject(s, p, grids, run=12):
    """R^2 on the test run of the per-channel AR at one window p."""
    Z = eu.load_subject(s, runs=(4, run))
    coefs = fc.fit_ar_grid(Z[4], grids["p_ar"])
    return [dict(subject=s, h=h, method="AR", p=p, r2=fc.evaluate(fc.ar_predictor(coefs[h, p]), Z[run], h))
            for h in fc.HORIZONS]


# ---------- diagnostics ----------

def largest_cc_drop(s, depth=10, lams=(1e-4, 1e-1)):
    """Largest drop between consecutive canonical correlations on run 4."""
    Z = eu.load_subject(s, runs=(4,))[4]
    return max(-np.diff(ssid.fit_ssid(Z, depth, [2], lam=lam)[1]).min() for lam in lams)


def unstable_fits(s, orders, depths, lam):
    """For each fit on run 4, whether the Kalman predictor A - KC is unstable."""
    Z = eu.load_subject(s, runs=(4,))[4]
    return [np.abs(np.linalg.eigvals(A - K @ C)).max() >= 1
            for depth in depths for A, C, K in ssid.fit_ssid(Z, depth, orders, lam=lam)[0].values()]


def run_change(s, run):
    """How a run differs from run 4: each channel's sd in run-4 units, and each principal component's variance ratio."""
    Z = eu.load_subject(s, runs=(4, run))
    V, _ = fc.pca_basis(Z[4])
    z4, z = Z[4][fc.WARMUP:], Z[run][fc.WARMUP:]
    return z.std(0), (z @ V).var(0) / (z4 @ V).var(0)


def channel_rows(ch_names):
    """Row of the 10-10 montage for each channel: 'Fc5.' -> 'FC', 'Fpz.' -> 'FP'."""
    return [n.strip(".").upper().rstrip("0123456789Z") for n in ch_names]


# ---------- tuning ----------

def best_setting(df, by, cols):
    """For each group in `by`, the values of `cols` with the highest mean R^2 over subjects."""
    best = df.groupby([*by, *cols]).r2.mean().groupby(level=list(range(len(by)))).idxmax()
    return {k[:len(by)]: {c: float(x) if c == "lam" else int(x) for c, x in zip(cols, k[len(by):])} for k in best}


def tune(df):
    """One setting per method and horizon ("settings"), and the best other settings at each order r ("curves")."""
    out = dict(settings={}, curves={})
    for method, cols in PARAMS.items():
        d = df[df.method == method]
        if d.empty:
            continue
        best = best_setting(d, ["h"], cols)
        out["settings"][method] = {f"h={h}": best[h,] for h in fc.HORIZONS}
        if method in ("PCA+VAR", "SSM"):
            best = best_setting(d, ["h", "r"], cols[1:])
            out["curves"][method] = {f"h={h}": {f"r={int(r)}": st for (hh, r), st in best.items() if hh == h}
                                     for h in fc.HORIZONS}
    return out


def freeze(tuned, path="results/frozen_settings.json"):
    """Save the tuned settings before the test run is scored. If they were saved already, check that they still match."""
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(tuned, f, indent=1)
    saved = load_frozen(path)
    assert all(saved[k] == tuned[k] for k in tuned), "tuning no longer gives the frozen settings"
    return saved


def load_frozen(path="results/frozen_settings.json"):
    # The settings file frozen before the test run names the direct readout "SSM direct (exploratory)"
    with open(path) as f:
        return json.loads(f.read().replace("SSM direct (exploratory)", "SSM direct"))


def tuned_models(frozen):
    """Every (method, h, setting) in the frozen settings. Only these are scored on the test run."""
    models = set()
    for part in ("main", "without_S021"):
        for method, by_h in frozen[part]["settings"].items():
            models |= {(method, int(h[2:]), tuple(sorted(st.items()))) for h, st in by_h.items()}
        for method, by_h in frozen[part]["curves"].items():
            models |= {(method, int(h[2:]), tuple(sorted({"r": int(r[2:]), **st}.items())))
                       for h, by_r in by_h.items() for r, st in by_r.items()}
    return sorted(models)


def n_params(method, r=None, p=None, m=64, **_):
    """Number of fitted parameters behind one horizon's forecast of m channels."""
    if method == "AR":
        return m * (p + 1)                  # p lags and an intercept per channel
    if method == "PCA+VAR":
        return m * r + r * (r * p + 1)      # PCA basis, then r equations
    if method == "SSM":
        return r * r + 2 * m * r            # A, C, and K
    return r * r + 3 * m * r                # A, C, K, and the direct readout


# ---------- statistics over subjects ----------

def subject_r2(df, subjects, method, h, **setting):
    """One model's R^2 for each subject, always in the same order so that comparisons are paired."""
    d = df[(df.method == method) & (df.h == h)]
    for col, val in setting.items():
        d = d[np.isclose(d[col], val)]
    return d.set_index("subject").r2.loc[list(subjects)].values


def tuned_r2(df, tuned, subjects, ar16=None):
    """{method: {h: R^2 per subject}} at the tuned settings. ar16: results that include the AR at p = 16."""
    out = {"persist": {h: subject_r2(df, subjects, "persist", h) for h in fc.HORIZONS}}
    for method, by_h in tuned["settings"].items():
        out[method] = {h: subject_r2(df, subjects, method, h, **by_h[f"h={h}"]) for h in fc.HORIZONS}
    if ar16 is not None:
        out["AR16"] = {h: subject_r2(ar16, subjects, "AR", h, p=16) for h in fc.HORIZONS}
    return out


def best_curve(df, subjects, method, h):
    """{r: R^2 per subject}, each order at its best setting in df itself (used on run 8)."""
    d = df[(df.method == method) & (df.h == h)]
    return {int(r): subject_r2(d, subjects, method, h, r=r, **st)
            for (r,), st in best_setting(d, ["r"], PARAMS[method][1:]).items()}


def tuned_curve(df, tuned, subjects, method, h):
    """{r: R^2 per subject}, each order at its tuned setting."""
    return {int(r[2:]): subject_r2(df, subjects, method, h, r=int(r[2:]), **st)
            for r, st in tuned["curves"][method][f"h={h}"].items()}


def interval(v):
    """95% bootstrap interval of the mean over subjects."""
    return np.percentile(v[fc.boot_idx(len(v))].mean(1), [2.5, 97.5])


def mean_ci(v):
    lo, hi = interval(v)
    return f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]"


def diff_ci(a, b):
    """Paired difference a - b, its interval, and how many subjects favor a."""
    return f"{mean_ci(a - b)}, {(a > b).sum()}"


def outperforms(a, b):
    """Whether the interval of a - b lies above 0."""
    return interval(a - b)[0] > 0


def tie_rule(curve):
    """Best order, and the smallest order not significantly worse than it (interval of the paired difference contains 0)."""
    best = max(curve, key=lambda r: curve[r].mean())
    not_worse = []
    for r, v in curve.items():
        lo, hi = interval(v - curve[best])
        if lo <= 0 <= hi:
            not_worse.append(r)
    return best, min(not_worse)
