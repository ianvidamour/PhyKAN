"""Draw the analytic single-filter responses in FILTER_PARAMETERISATION.md. No training."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator


def profile(x, q):
    """Magnitude relative to the peak, at x = f / f_c."""
    return 1 / np.sqrt(1 + (q * (x - 1 / x)) ** 2)


def draw():
    ink, muted, teal, purple, rust = "#152E44", "#465E72", "#007979", "#73509A", "#B64B16"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.35), width_ratios=(.85, 1.15))
    fig.subplots_adjust(left=.075, right=.975, bottom=.20, top=.74, wspace=.29)
    for ax, title in [(left, "a   Sharpness from two cutoffs"),
                      (right, "b   Same peak, different widths")]:
        ax.set_title(title, loc="left", weight="bold", color=ink, fontsize=13, pad=43)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE5EC", lw=.8)
        ax.axvline(1, color="#ADBBC6", lw=1, ls=":")
    r = np.exp2(np.linspace(-4, 4, 1201))
    left.plot(r, np.sqrt(r) / (1 + r), color=teal, lw=2.7)
    left.axhline(.5, color=teal, ls=(0, (4, 3)), lw=1)
    left.scatter([1], [.5], s=50, zorder=4, color=teal, edgecolors="white")
    left.text(.5, 1.08, "Maximum Q = 0.5 when L = H", weight="bold",
              transform=left.transAxes, color=teal, ha="center")
    left.set(xlim=(1/16, 16), ylim=(0, .55), xlabel="Cutoff ratio  L / H", ylabel="Quality factor  Q")
    left.set_xticks([1/16, 1/4, 1, 4, 16], ["1/16", "1/4", "1", "4", "16"])
    left.set_yticks([0, .1, .2, .3, .4, .5])
    x = np.exp2(np.linspace(-3, 3, 2401))
    for q, color, style in [(.5, teal, "-"), (1, purple, "--"), (4, rust, "-.")]:
        right.plot(x, profile(x, q), label=f"Q = {q:g}", lw=2.45, color=color, ls=style)
        # Half power means amplitude 1/sqrt(2) of the peak.
        hi = (np.sqrt(1 + 4*q*q) + 1) / (2*q)
        crossings = np.array([1 / hi, hi])
        np.testing.assert_allclose(profile(crossings, q), 1/np.sqrt(2))
        np.testing.assert_allclose(np.diff(crossings), 1/q)
        right.scatter(crossings, profile(crossings, q), s=34, color=color,
                      edgecolors="white", linewidth=.8, zorder=5)
    right.axhline(1/np.sqrt(2), c=muted, lw=1, ls=":")
    right.text(.14, .79, "Half power", color=muted, fontsize=9)
    right.set(xlim=(1/8, 8), ylim=(0, 1.06), xlabel=r"Frequency ratio  $f\,/\,f_c$",
              ylabel="Relative amplitude")
    right.set_xticks([1/8, 1/4, 1/2, 1, 2, 4, 8], ["1/8", "1/4", "1/2", "1", "2", "4", "8"])
    right.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    right.legend(loc="lower center", bbox_to_anchor=(.5, 1.015), frameon=False,
                 labelcolor="linecolor", ncol=3, handlelength=2.7, columnspacing=1.6)
    for ax in (left, right):
        ax.xaxis.labelpad = 9
        ax.yaxis.labelpad = 7
    fig.savefig(Path(__file__).with_suffix(".png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw()
