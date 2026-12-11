"""The paper's figures. From the project root: python src/make_fig.py test | ext | sim
    test  Figure 1, docs/fig_test.pdf
    ext   Figure 2, docs/fig_ext.pdf
    sim   Figure 3, docs/fig_sim.pdf
Each figure is also saved as a .png next to the .pdf.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.getcwd())
from src import forecast as fc, pipeline as pl, ssid

BLUE, ORANGE, GREEN, GRAY, PURPLE = "#2a78d6", "#eb6834", "#2e9e5b", "#52514e", "#7a5195"
DASHED = (0, (4, 2))
CURVE = dict(lw=1.2, marker="o", ms=3.2, mec="white", mew=0.5, clip_on=False)

# Drawn at print size, in fonts that match the paper
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 2, "ytick.major.pad": 2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                     "grid.color": "#d9d9d9", "grid.linewidth": 0.4, "pdf.fonttype": 42})


def save(fig, name):
    os.makedirs("docs", exist_ok=True)
    fig.savefig(f"docs/{name}.pdf")
    fig.savefig(f"docs/{name}.png", dpi=300, facecolor="white")


def draw_level(ax, v, alpha, **line):
    """Horizontal line at the mean over subjects, with its interval."""
    ax.axhspan(*pl.interval(v), color=ORANGE, alpha=alpha, linewidth=0)
    return ax.axhline(v.mean(), color=ORANGE, **line)


def draw_curve(ax, curve, color, **style):
    """Mean over subjects at each order r, with intervals. Orders are evenly spaced."""
    x = range(len(curve))
    lo, hi = np.array([pl.interval(v) for v in curve.values()]).T
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
    return ax.plot(x, [v.mean() for v in curve.values()], color=color, **{**CURVE, **style})[0]


def finish_panel(ax, h, orders, **ticks):
    ax.set_xticks(range(len(orders)), [str(r) for r in orders], **ticks)
    ax.set_xlim(-0.4, len(orders) - 0.6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], min_n_ticks=4))
    ax.set_title(f"$h = {h}$ ({1000 * h / 160:.0f} ms)", pad=3)
    ax.grid(True)


def test_figure():
    """Test R^2 against the number of components or states."""
    test, ar16, frozen = pd.read_csv("results/test_all.csv"), pd.read_csv("results/test_ar16.csv"), pl.load_frozen()
    tuned, subjects = frozen["main"], sorted(test.subject.unique())
    R2 = pl.tuned_r2(test, tuned, subjects, ar16)

    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.8), constrained_layout=True)
    lines = {}
    for ax, h in zip(axes, fc.HORIZONS):
        lines["AR, $p = 512$"] = draw_level(ax, R2["AR"][h], 0.18, lw=1.2)
        lines["AR, $p = 16$"] = draw_level(ax, R2["AR16"][h], 0.10, lw=1.0, ls=DASHED)
        for method, label, color in [("PCA+VAR", "PCA+VAR", BLUE), ("SSM", "State space", GREEN)]:
            curve = pl.tuned_curve(test, tuned, subjects, method, h)
            lines[label] = draw_curve(ax, curve, color)
        orders = list(curve)

        v = R2["SSM direct"][h]
        lo, hi = pl.interval(v)
        x = orders.index(tuned["settings"]["SSM direct"][f"h={h}"]["r"])
        lines["Direct readout"] = ax.errorbar(x, v.mean(), yerr=[[v.mean() - lo], [hi - v.mean()]], fmt="D", color=PURPLE,
                                              ms=3.2, mec="white", mew=0.5, elinewidth=0.9, capsize=1.5, capthick=0.7,
                                              zorder=3, clip_on=False)
        floor = R2["persist"][h].mean()
        if floor >= ax.get_ylim()[0] - 0.05:       # off the scale at the longer horizons
            lines["Persistence"] = ax.axhline(floor, color=GRAY, lw=0.9, ls=DASHED, zorder=1.5)
        finish_panel(ax, h, orders)

    axes[0].set_ylabel("Test $R^2$", labelpad=2)
    fig.supxlabel("Number of components or states $r$", fontsize=7.5)
    order = ["Persistence", "AR, $p = 512$", "AR, $p = 16$", "PCA+VAR", "State space", "Direct readout"]
    fig.legend([lines[k] for k in order], order, loc="outside upper center", ncol=6, frameon=False,
               handlelength=1.6, columnspacing=0.9, handletextpad=0.5)
    save(fig, "fig_test")


def ext_figure():
    """Validation R^2 with up to 256 states."""
    val = pd.read_csv("results/val_all.csv")
    both = pd.concat([val, pd.read_csv("results/val_ssm_ext.csv")], ignore_index=True)
    subjects = sorted(val.subject.unique())

    fig, axes = plt.subplots(1, 4, figsize=(5.5, 1.8), constrained_layout=True)
    lines = {}
    for ax, h in zip(axes, fc.HORIZONS):
        for p, ls in [(512, "-"), (16, DASHED)]:
            lines[f"AR, $p = {p}$"] = draw_level(ax, pl.subject_r2(val, subjects, "AR", h, p=p), 0.12, lw=1.0, ls=ls)
        for method, label, color in [("SSM", "State space", GREEN), ("SSM direct", "Direct readout", PURPLE)]:
            curve = pl.best_curve(both, subjects, method, h)
            lines[label] = draw_curve(ax, curve, color, ms=2.6)
        ax.axvline(5.5, color=GRAY, lw=0.6, ls=":")      # orders to the right were not scored on run 12
        finish_panel(ax, h, list(curve), rotation=90)

    axes[0].set_ylabel("Validation $R^2$", labelpad=2)
    fig.supxlabel("Number of states $r$", fontsize=7.5)
    fig.legend(lines.values(), lines.keys(), loc="outside upper center", ncol=4, frameon=False, handlelength=2, columnspacing=1.8)
    save(fig, "fig_ext")


def sim_figure(orders=range(1, 25), s=10):
    """Canonical correlations and validation R^2 on simulated systems of known order."""
    rng = np.random.default_rng(fc.SEED)
    fig, axes = plt.subplots(2, 3, figsize=(4.95, 2.75), sharex=True, sharey="row", constrained_layout=True)
    for (top, bottom), n in zip(axes.T, (4, 8, 16)):
        fit, val = ssid.simulated_runs(n, rng)
        models, cc = ssid.fit_ssid(fit, s, list(orders))
        r2 = [ssid.score_ssm(val, models[r], horizons=(1,))[1] for r in orders]
        for ax, y in [(top, cc[:len(orders)]), (bottom, r2)]:
            ax.axvline(n, color=GRAY, lw=0.9, ls=DASHED)
            ax.plot(orders, y, color=GREEN, **{**CURVE, "ms": 2.8, "mew": 0.4})
            ax.grid(True)
        top.set_title(f"True order $n = {n}$", pad=3)
    axes[0, 0].set_xticks(range(4, 25, 4))
    axes[0, 0].set_xlim(0, 25)
    axes[0, 0].set_ylabel("Canonical correlation")
    axes[1, 0].set_ylabel("Validation $R^2$, $h = 1$")
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("Fitted order $r$", fontsize=7.5)
    save(fig, "fig_sim")


if __name__ == "__main__":
    {"test": test_figure, "ext": ext_figure, "sim": sim_figure}[sys.argv[1]]()
