"""The paper's figures, drawn at their printed size so the fonts stay readable. Run from the project root:
    python src/make_fig.py          validation (run 8): reads results/val_all.csv, writes docs/fig_key.pdf and .png
    python src/make_fig.py test     test (run 12): reads results/test_all.csv, writes docs/fig_test.pdf and .png
    python src/make_fig.py sim      simulation check at s = 10: writes docs/fig_sim.pdf and .png
    python src/make_fig.py ext      run 8, state space at r = 2 to 256 (results/val_all.csv + val_ssm_ext.csv): docs/fig_ext.pdf
    python src/make_fig.py test_no21  run 12 without subject 21, settings tuned without it: docs/overleaf_final/fig_test_no21.pdf
The first two plot R^2 for all 105 subjects against r, each point at its frozen setting (results/frozen_settings.json).
"sim" repeats the notebook's simulation (same seed and draw order) and caches its curves in results/ssid_sim_curves.csv.
docs/ is not tracked in git.
"""
import json, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
sys.path.insert(0, os.getcwd())                     # ssid uses relative imports, so src is imported as a package
from src import forecast as fc

# One color per method in every figure: the simulation figure shows the state-space model, so it is green.
BLUE, ORANGE, GREEN, GRAY, PURPLE = "#2a78d6", "#eb6834", "#2e9e5b", "#52514e", "#7a5195"
MODE = sys.argv[1] if len(sys.argv) > 1 else "val"
assert MODE in ("val", "test", "sim", "ext", "test_no21"), MODE

# Times with STIX math matches the NeurIPS body font; 7 to 8 pt at print size is close to \footnotesize.
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 2, "ytick.major.pad": 2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "grid.color": "#d9d9d9", "grid.linewidth": 0.4, "pdf.fonttype": 42})
CURVE = dict(lw=1.2, marker="o", ms=3.2, mec="white", mew=0.5, clip_on=False)

def save(fig, out, png=True):
    os.makedirs("docs", exist_ok=True)
    fig.savefig(out + ".pdf")
    if png:                                         # the PNG is a preview; the paper's folder takes only the PDF
        fig.savefig(out + ".png", dpi=300, facecolor="white")

def key_figure(test, drop=(), settings="main", out=None):
    """drop: subjects left out (bootstrap over the rest); settings: "main" or "without_S021" in frozen_settings.json."""
    res = pd.read_csv("results/test_all.csv" if test else "results/val_all.csv")
    res = res[~res.subject.isin(drop)]
    frozen = json.load(open("results/frozen_settings.json"))[settings]
    ar, persist, var, ssm = (res[res.method == m] for m in ("AR", "persist", "PCA+VAR", "SSM"))
    ar16 = pd.read_csv("results/test_ar16.csv") if test else None
    if test:
        ar16 = ar16[~ar16.subject.isin(drop)]
    subj = sorted(res.subject.unique())
    idx = fc.boot_idx(len(subj))
    band = lambda v: np.percentile(v[idx].mean(1), [2.5, 97.5])
    r_grid = [2, 4, 8, 16, 32, 48]
    x = range(len(r_grid))                          # evenly spaced positions: 32 and 48 collide on a log axis at this size

    def subject_r2(df, h, **setting):
        q = df[df.h == h]
        for col, val in setting.items():
            q = q[np.isclose(q[col], val)]
        return q.set_index("subject").r2.loc[subj].values

    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.8), constrained_layout=True)
    handles = {}
    for ax, h in zip(axes, fc.HORIZONS):
        a = subject_r2(ar, h, **frozen["settings"]["AR"][f"h={h}"])
        ax.axhspan(*band(a), color=ORANGE, alpha=0.18, linewidth=0)
        handles["AR, $p = 512$"] = ax.axhline(a.mean(), color=ORANGE, lw=1.2)
        if test:                                    # matched-memory reference, scored on run 12 after the frozen models
            a16 = subject_r2(ar16, h)
            ax.axhspan(*band(a16), color=ORANGE, alpha=0.10, linewidth=0)
            handles["AR, $p = 16$"] = ax.axhline(a16.mean(), color=ORANGE, lw=1.0, ls=(0, (4, 2)))
        for df, key, color in [(var, "PCA+VAR", BLUE), (ssm, "SSM", GREEN)]:
            curves = np.array([subject_r2(df, h, r=r, **frozen["curves"][key][f"h={h}"][f"r={r}"]) for r in r_grid])
            lo, hi = np.array([band(c) for c in curves]).T
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
            handles["State space" if key == "SSM" else key], = ax.plot(x, curves.mean(1), color=color, **CURVE)
        if test:                                    # direct readout: frozen on run 8 at one r per horizon, so one point with its interval
            st = frozen["settings"]["SSM direct (exploratory)"][f"h={h}"]
            d = subject_r2(res[res.method == "SSM direct"], h, **st)
            lo, hi = band(d)
            handles["Direct readout"] = ax.errorbar(r_grid.index(st["r"]), d.mean(), yerr=[[d.mean() - lo], [hi - d.mean()]],
                                                    fmt="D", color=PURPLE, ms=3.2, mec="white", mew=0.5, elinewidth=0.9,
                                                    capsize=1.5, capthick=0.7, zorder=3, clip_on=False)
        q = subject_r2(persist, h).mean()
        if q >= ax.get_ylim()[0] - 0.05:            # persistence is drawn only where it fits the panel's scale
            handles["Persistence"] = ax.axhline(q, color=GRAY, lw=0.9, ls=(0, (4, 2)), zorder=1.5)
        ax.set_xticks(x, [str(r) for r in r_grid]); ax.set_xlim(-0.4, 5.4)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
        ax.set_title(f"$h = {h}$ ({1000 * h / 160:.0f} ms)", pad=3)
        ax.grid(True)
    axes[0].set_ylabel("Test $R^2$" if test else "Validation $R^2$", labelpad=2)
    fig.supxlabel("Number of components or states $r$", fontsize=7.5)
    order = ["Persistence", "AR, $p = 512$"] + ["AR, $p = 16$"] * test + ["PCA+VAR", "State space"] + ["Direct readout"] * test   # Table 1's rows
    fig.legend([handles[k] for k in order], order, loc="outside upper center", ncol=len(order), frameon=False,
               handlelength=1.6 if test else 2, columnspacing=0.9 if test else 1.8, handletextpad=0.5)   # six entries on run 12
    save(fig, out or ("docs/fig_test" if test else "docs/fig_key"), png=out is None)

def sim_curves(orders=range(1, 25), s=10, cache="results/ssid_sim_curves.csv"):
    """Canonical correlations and validation R^2 (h = 1) per fitted order, for true orders 4, 8 and 16."""
    if os.path.exists(cache):
        return pd.read_csv(cache)
    from src import ssid
    rng, rows = np.random.default_rng(fc.SEED), []
    for n_true in (4, 8, 16):                       # same generator and draw order as the notebook's simulation cell
        run = ssid.simulate(n_true, m=64, T=19680, rng=rng)
        Y_fit, Y_val = run(), run()
        mu, sd = Y_fit.mean(0), Y_fit.std(0)
        Y_fit, Y_val = (Y_fit - mu) / sd, (Y_val - mu) / sd
        models, cc = ssid.fit_ssid(Y_fit, s, list(orders))
        rows += [dict(n_true=n_true, s=s, r=r, cc=cc[r - 1], val_r2=ssid.score_ssm(Y_val, models[r], horizons=(1,))[1])
                 for r in orders]
    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    return df

def sim_figure():
    df = sim_curves()
    fig, axes = plt.subplots(2, 3, figsize=(4.95, 2.75), sharex=True, sharey="row", constrained_layout=True)
    for j, (n_true, d) in enumerate(df.groupby("n_true")):
        for ax, col in zip(axes[:, j], ("cc", "val_r2")):
            ax.axvline(n_true, color=GRAY, lw=0.9, ls=(0, (4, 2)))
            ax.plot(d.r, d[col], color=GREEN, **{**CURVE, "ms": 2.8, "mew": 0.4})
            ax.grid(True)
        axes[0, j].set_title(f"True order $n = {n_true}$", pad=3)
    axes[0, 0].set_xticks(range(4, 25, 4)); axes[0, 0].set_xlim(0, 25)
    axes[0, 0].set_ylabel("Canonical correlation")
    axes[1, 0].set_ylabel("Validation $R^2$, $h = 1$")
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("Fitted order $r$", fontsize=7.5)
    save(fig, "docs/fig_sim")

def ext_figure():
    """Descriptive run-8 curves past the frozen grid: each r at its best (s, lam) on run 8, iterated and direct,
    with the AR at its selected window (p = 512) and at p = 16 as references. Nothing here was scored on run 12."""
    val = pd.read_csv("results/val_all.csv")
    res = pd.concat([val, pd.read_csv("results/val_ssm_ext.csv")], ignore_index=True)
    subj = sorted(val.subject.unique())
    idx = fc.boot_idx(len(subj))
    band = lambda v: np.percentile(v[idx].mean(1), [2.5, 97.5])
    r_grid = sorted(res[res.method == "SSM"].r.unique().astype(int))
    x = range(len(r_grid))
    per_subject = lambda q: q.set_index("subject").r2.loc[subj].values
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.8), constrained_layout=True)
    handles = {}
    for ax, h in zip(axes, fc.HORIZONS):
        for p, ls, label in [(512, "-", "AR, $p = 512$"), (16, (0, (4, 2)), "AR, $p = 16$")]:
            a = per_subject(val[(val.method == "AR") & (val.h == h) & (val.p == p)])
            ax.axhspan(*band(a), color=ORANGE, alpha=0.12, linewidth=0)
            handles[label] = ax.axhline(a.mean(), color=ORANGE, lw=1.0, ls=ls)
        for m, color, label in [("SSM", GREEN, "State space"), ("SSM direct", PURPLE, "Direct readout")]:
            d = res[(res.method == m) & (res.h == h)]
            best = d.groupby(["r", "s", "lam"]).r2.mean().groupby("r").idxmax()
            curves = np.array([per_subject(d[(d.r == r) & (d.s == s_) & np.isclose(d.lam, l)]) for r, s_, l in best])
            lo, hi = np.array([band(c) for c in curves]).T
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
            handles[label], = ax.plot(x, curves.mean(1), color=color, **{**CURVE, "ms": 2.6})
        ax.axvline(5.5, color=GRAY, lw=0.6, ls=":")              # right of this line: orders beyond the frozen grid
        ax.set_xticks(x, [str(r) for r in r_grid], rotation=90); ax.set_xlim(-0.4, len(r_grid) - 0.6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
        ax.set_title(f"$h = {h}$ ({1000 * h / 160:.0f} ms)", pad=3)
        ax.grid(True)
    axes[0].set_ylabel("Validation $R^2$", labelpad=2)
    fig.supxlabel("Number of states $r$", fontsize=7.5)
    order = ["AR, $p = 512$", "AR, $p = 16$", "State space", "Direct readout"]
    fig.legend([handles[k] for k in order], order, loc="outside upper center", ncol=4, frameon=False,
               handlelength=2, columnspacing=1.8)
    save(fig, "docs/fig_ext")

if MODE == "sim":
    sim_figure()
elif MODE == "ext":
    ext_figure()
elif MODE == "test_no21":
    key_figure(True, drop=(21,), settings="without_S021", out="docs/overleaf_final/fig_test_no21")
else:
    key_figure(MODE == "test")
