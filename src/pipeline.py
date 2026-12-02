"""Per-subject scores of every method (run-8 validation grids, and the frozen settings on the test run) and the tables built from them. One call per subject, so subjects can run in parallel."""
import numpy as np
import pandas as pd

from . import eeg_utils as eu, forecast as fc, ssid


def channel_rows(ch_names):
    """Row of the 10-10 montage for each channel name: 'Fc5.' -> 'FC', 'F7..' -> 'F', 'Fpz.' -> 'FP'."""
    return [n.strip(".").upper().rstrip("0123456789Z") for n in ch_names]


def validate_subject(s, grids, channels=None, direct=False, data_dir="data_eeg"):
    """Fit on run 4, score on run 8: persistence, per-channel AR, PCA+VAR and the state-space model on every grid point.
    grids: dict with p_ar, r_var, p_var, r_ssm, s, lam. channels: optional channel indices; the others are dropped from
    both inputs and targets (z-scoring is per channel, so it is unaffected; PCA is refitted on the kept channels).
    direct=True adds the exploratory direct readout from the state-space model's Kalman states (method "SSM direct").
    Returns a list of row dicts; columns that a method does not use are absent (NaN in the DataFrame)."""
    Z = eu.load_subject(s, data_dir=data_dir)
    if channels is not None:
        Z = {r: z[:, channels] for r, z in Z.items()}
    rows = []
    coefs = fc.fit_ar_grid(Z[4], grids["p_ar"])
    for h in fc.HORIZONS:
        rows.append(dict(subject=s, h=h, method="persist", r2=fc.evaluate(fc.persistence, Z[8], h)))
        rows += [dict(subject=s, h=h, method="AR", p=p, r2=fc.evaluate(fc.ar_predictor(coefs[h, p]), Z[8], h))
                 for p in grids["p_ar"]]
    V, frac = fc.pca_basis(Z[4])
    scores = fc.score_var_grid(Z[8], V, fc.fit_var_grid(Z[4], V, grids["r_var"], grids["p_var"]))
    rows += [dict(subject=s, h=h, method="PCA+VAR", r=r, p=p, r2=v, pc1_frac=frac[0]) for (h, r, p), v in scores.items()]
    for lam in grids["lam"]:
        for depth in grids["s"]:
            models, _ = ssid.fit_ssid(Z[4], depth, grids["r_ssm"], lam=lam)     # all orders from one SVD
            for r, m in models.items():
                model, clip_A, clip_F = ssid.stabilize(m)
                rows += [dict(subject=s, h=h, method="SSM", r=r, s=depth, lam=lam, r2=v, clip_A=clip_A, clip_F=clip_F)
                         for h, v in ssid.score_ssm(Z[8], model).items()]
                if direct:
                    D = ssid.fit_direct(Z[4], model)                            # readout fitted on run 4 only
                    rows += [dict(subject=s, h=h, method="SSM direct", r=r, s=depth, lam=lam, r2=v)
                             for h, v in ssid.score_direct(Z[8], model, D).items()]
    return rows


def pc1_loading(s, data_dir="data_eeg"):
    """Run-4 first principal component of one subject: loadings (sign chosen so their mean is positive) and variance fraction."""
    V, frac = fc.pca_basis(eu.load_subject(s, runs=(4,), data_dir=data_dir)[4])
    return V[:, 0] * np.sign(V[:, 0].sum()), frac[0]      # an eigenvector's sign is arbitrary


# ---------- test run: frozen settings only ----------

KEYS = {"AR": ("p",), "PCA+VAR": ("r", "p"), "SSM": ("r", "s", "lam"), "SSM direct": ("r", "s", "lam")}


def frozen_models(frozen):
    """Every model the test-run analysis needs, as a sorted list of (method, h, setting) with setting a tuple of
    (name, value) pairs: the chosen setting per method and horizon and the per-r settings of the two curves,
    for both the 'main' and the 'without_S021' sets of results/frozen_settings.json. Nothing else is scored on the test run."""
    need = set()
    for part in ("main", "without_S021"):
        for name, by_h in frozen[part]["settings"].items():
            method = name.replace(" (exploratory)", "")
            need |= {(method, int(h[2:]), tuple(sorted(st.items()))) for h, st in by_h.items()}
        for method, by_h in frozen[part]["curves"].items():
            need |= {(method, int(h[2:]), tuple(sorted({"r": int(r[2:]), **st}.items())))
                     for h, by_r in by_h.items() for r, st in by_r.items()}
    return sorted(need)


def test_subject(s, models, grids, run=12, data_dir="data_eeg"):
    """Fit on run 4, score on `run`, only the models listed by frozen_models(). The fits are the ones validate_subject makes
    (same grids, so the same Gram matrices), which is why run=8 reproduces the validation rows. Returns a list of row dicts."""
    Z = eu.load_subject(s, runs=(4, run), data_dir=data_dir)
    Zt = Z[run]
    want = {m: [(h, dict(st)) for mm, h, st in models if mm == m] for m in KEYS}
    rows = [dict(subject=s, h=h, method="persist", r2=fc.evaluate(fc.persistence, Zt, h)) for h in fc.HORIZONS]
    coefs = fc.fit_ar_grid(Z[4], grids["p_ar"])
    rows += [dict(subject=s, h=h, method="AR", p=st["p"], r2=fc.evaluate(fc.ar_predictor(coefs[h, st["p"]]), Zt, h))
             for h, st in want["AR"]]
    V, frac = fc.pca_basis(Z[4])
    coefs = fc.fit_var_grid(Z[4], V, grids["r_var"], grids["p_var"])
    scores = fc.score_var_grid(Zt, V, {(h, st["r"], st["p"]): coefs[h, st["r"], st["p"]] for h, st in want["PCA+VAR"]})
    rows += [dict(subject=s, h=h, method="PCA+VAR", r=r, p=p, r2=v, pc1_frac=frac[0]) for (h, r, p), v in scores.items()]
    for lam, depth in sorted({(st["lam"], st["s"]) for m in ("SSM", "SSM direct") for _, st in want[m]}):
        hs = {m: {} for m in ("SSM", "SSM direct")}                              # {method: {r: horizons wanted}}
        for m in hs:
            for h, st in want[m]:
                if (st["lam"], st["s"]) == (lam, depth):
                    hs[m].setdefault(st["r"], []).append(h)
        models_r, _ = ssid.fit_ssid(Z[4], depth, sorted(set(hs["SSM"]) | set(hs["SSM direct"])), lam=lam)
        for r, m in models_r.items():
            model, clip_A, clip_F = ssid.stabilize(m)
            if r in hs["SSM"]:
                rows += [dict(subject=s, h=h, method="SSM", r=r, s=depth, lam=lam, r2=v, clip_A=clip_A, clip_F=clip_F)
                         for h, v in ssid.score_ssm(Zt, model, hs["SSM"][r]).items()]
            if r in hs["SSM direct"]:
                D = ssid.fit_direct(Z[4], model, hs["SSM direct"][r])            # readout fitted on run 4 only
                rows += [dict(subject=s, h=h, method="SSM direct", r=r, s=depth, lam=lam, r2=v)
                         for h, v in ssid.score_direct(Zt, model, D).items()]
    return rows


def n_params(method, r=None, p=None, m=64, **_):
    """Fitted parameters behind one horizon's forecast of m channels (intercepts included, z-scoring constants not)."""
    if method == "AR":
        return m * (p + 1)                       # p lags and an intercept per channel
    if method == "PCA+VAR":
        return m * r + r * (r * p + 1)           # basis, then r equations with r*p lags and an intercept
    if method == "SSM":
        return r * r + 2 * m * r                 # A, C and K
    if method == "SSM direct":
        return r * r + 3 * m * r                 # A, C, K and the readout D_h
    return 0                                     # persistence


def subject_r2(df, subj, method, h, **setting):
    """Per-subject R^2 of one model in `subj` order, so bootstrap position i is the same subject for every model."""
    q = df[(df.method == method) & (df.h == h)]
    for col, val in setting.items():
        q = q[np.isclose(q[col], val)]
    return q.set_index("subject").r2.loc[list(subj)].values


def frozen_tables(df, fs, subj):
    """Tables of the test-run analysis at frozen settings (no tuning on df). df: rows from test_subject;
    fs: frozen['main'] or frozen['without_S021']; subj: the subjects to include, which also fixes the bootstrap draws.
    Returns DataFrames: scores (mean R^2, 95% interval, setting, parameter count), diffs (paired differences, interval,
    wins), ties (each r of a curve against the best r) and matched (state space minus PCA+VAR at equal r)."""
    idx = fc.boot_idx(len(subj))
    ci = lambda v: np.percentile(v[idx].mean(1), [2.5, 97.5])
    def paired(a, b):
        d = a - b
        lo, hi = ci(d)
        return dict(diff=d.mean(), lo=lo, hi=hi, wins=int((d > 0).sum()), n=len(d), differ=bool(lo > 0 or hi < 0))
    names = {"AR": "AR", "PCA+VAR": "PCA+VAR", "SSM": "SSM", "SSM direct": "SSM direct (exploratory)"}
    scores, diffs, ties, matched = [], [], [], []
    for h in fc.HORIZONS:
        m = {"persist": subject_r2(df, subj, "persist", h)}
        scores.append(dict(h=h, method="persist", r2=m["persist"].mean(), **dict(zip(("lo", "hi"), ci(m["persist"]))), n_params=0))
        for k, name in names.items():
            st = fs["settings"][name][f"h={h}"]
            m[k] = subject_r2(df, subj, k, h, **st)
            scores.append(dict(h=h, method=k, r2=m[k].mean(), **dict(zip(("lo", "hi"), ci(m[k]))),
                               n_params=n_params(k, **st), **st))
        for a, b in [("AR", "persist"), ("PCA+VAR", "persist"), ("SSM", "persist"), ("PCA+VAR", "AR"), ("SSM", "AR"),
                     ("SSM", "PCA+VAR"), ("SSM direct", "SSM"), ("SSM direct", "AR"), ("SSM direct", "PCA+VAR")]:
            diffs.append(dict(h=h, first=a, second=b, **paired(m[a], m[b])))
        curves = {k: {int(r[2:]): subject_r2(df, subj, k, h, r=int(r[2:]), **st) for r, st in by_h[f"h={h}"].items()}
                  for k, by_h in fs["curves"].items()}
        for k, c in curves.items():
            best = max(c, key=lambda r: c[r].mean())
            for r, v in c.items():
                p = paired(v, c[best])
                ties.append(dict(h=h, method=k, r=r, r2=v.mean(), best_r=best, diff=p["diff"], lo=p["lo"], hi=p["hi"],
                                 tied=not p["differ"]))
        matched += [dict(h=h, r=r, **paired(curves["SSM"][r], curves["PCA+VAR"][r])) for r in curves["SSM"]]
    return tuple(pd.DataFrame(x) for x in (scores, diffs, ties, matched))


# ---------- added 2026-11-29 after the draft feedback ----------

def validate_orders(s, orders, depths, lams, data_dir="data_eeg"):
    """Run-8 scores of the state-space model and its direct readout at orders beyond the frozen grid (descriptive: these
    orders are fitted on run 4 and scored on run 8 only, never on run 12). Same fits as validate_subject, because CVA
    orders are nested: the order-n states are the first n canonical directions of one SVD."""
    Z = eu.load_subject(s, data_dir=data_dir)
    rows = []
    for lam in lams:
        for depth in depths:
            models, _ = ssid.fit_ssid(Z[4], depth, [r for r in orders if r <= Z[4].shape[1] * depth], lam=lam)
            for r, m in models.items():
                model, clip_A, clip_F = ssid.stabilize(m)
                rows += [dict(subject=s, h=h, method="SSM", r=r, s=depth, lam=lam, r2=v, clip_A=clip_A, clip_F=clip_F)
                         for h, v in ssid.score_ssm(Z[8], model).items()]
                D = ssid.fit_direct(Z[4], model)
                rows += [dict(subject=s, h=h, method="SSM direct", r=r, s=depth, lam=lam, r2=v)
                         for h, v in ssid.score_direct(Z[8], model, D).items()]
    return rows


def ar_subject(s, p, grids, run=12, data_dir="data_eeg"):
    """Per-channel AR at one window p (matched-memory comparison), fitted on run 4 and scored on `run` at every horizon.
    Fitted through fit_ar_grid on the full p grid, as everywhere else, so run=8 reproduces the validation rows."""
    Z = eu.load_subject(s, runs=(4, run), data_dir=data_dir)
    coefs = fc.fit_ar_grid(Z[4], grids["p_ar"])
    return [dict(subject=s, h=h, method="AR", p=p, r2=fc.evaluate(fc.ar_predictor(coefs[h, p]), Z[run], h))
            for h in fc.HORIZONS]
