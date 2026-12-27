"""Recreate the pilot figure from the paired per-function scores, without training."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np

if __package__:
    from . import run
else:
    import run

ROOT = Path(__file__).resolve().parent
INK, GREY = "#152E44", "#425969"
STYLES = {
    "original": ("Original cutoffs", "#34475D", "o", (0, (4, 2))),
    "restricted": (f"Reparameterized, Q ≤ {run.Q_LIMIT:g}", "#B65518", "s", (0, (1.3, 1.6))),
    "full": (f"Reparameterized, Q up to {10**(run.LOG_Q0 + run.LOG_QSPAN):g}", "#007876", "D", "-"),
}
AXES = {
    4: ((0, 4.35), [0, 1, 2, 3, 4]),
    2: ((4, 18), [4, 7, 10, 13, 16]),
    1: ((30, 52), [30, 35, 40, 45, 50]),
}


def summarise():
    """Geometric mean across functions, separately for each model and budget."""
    with (run.RESULTS / "comparison.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["score"] == "validation_pick"]
    values = {(int(r["alpha"]), r["filter"], int(r["iterations"]), int(r["member"])):
              float(r["nrmse_percent"]) for r in rows}
    expected = len(run.FAMILIES) * len(run.FILTERS) * len(run.BUDGETS) * len(run.NUMBERS)
    if len(values) != expected or len(rows) != expected:
        raise ValueError("Incomplete or duplicated comparison records")
    return {a: np.array([[np.exp(np.mean(np.log([values[a, v, b, m] for m in run.NUMBERS])))
                          for b in run.BUDGETS] for v in run.FILTERS]) for a in run.FAMILIES}


def panel(ax, alpha, values):
    name = "Rough" if alpha == 1 else run.FAMILIES[alpha]
    ax.set_title(f"{name}  (α = {alpha})", fontsize=12.4, loc="left", pad=11, color=INK, weight="bold")
    limits, ticks = AXES[alpha]
    ax.set_xscale("log")
    ax.set_xlim(435, 22100)
    ax.set_ylim(*limits)
    ax.set_yticks(ticks)
    ax.set_xticks(run.BUDGETS, [f"{b/1000:g}k" if b >= 1000 else str(b) for b in run.BUDGETS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#D8E2E9", lw=.85)
    ax.set_axisbelow(True)

    # Separate the labels of nearby endpoints while keeping all points at their true values.
    ends = values[:, -1].copy()
    step = (limits[1] - limits[0]) * .092
    order = ends.argsort()
    for lo, hi in zip(order[:-1], order[1:]):
        shift = max(0, step - (ends[hi] - ends[lo])) / 2
        ends[lo] -= shift
        ends[hi] += shift
    for variant, y, end in zip(run.FILTERS, values, ends):
        _, colour, marker, style = STYLES[variant]
        ax.plot(run.BUDGETS, y, marker=marker, color=colour, lw=2.3, ls=style,
                ms=7.4 if variant == "original" else 6.5, mec="white", mew=.8)
        ax.plot([10600, 11800], [y[-1], end], color=colour, lw=.85)
        ax.text(12300, end, f"{y[-1]:.2f}", color=colour, fontsize=10.3, weight="bold", va="center")


def draw():
    curves = summarise()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
                         "pdf.fonttype": 42, "lines.solid_capstyle": "round", "lines.dash_capstyle": "round"})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.10))
    fig.subplots_adjust(top=.675, bottom=.245, left=.066, right=.986, wspace=.22)
    fig.text(.027, .915, "Does the gain come from reparameterization or sharper filters?",
             fontsize=17, weight="bold")
    handles = [Line2D([], [], color=c, marker=m, lw=2.2, ls=ls, label=label, ms=7, mec="white", mew=.8)
               for label, c, m, ls in STYLES.values()]
    fig.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(.5, .835), frameon=False,
               fontsize=11, columnspacing=3, handlelength=3.25)
    for ax, alpha in zip(axes, run.FAMILIES):
        panel(ax, alpha, curves[alpha])
    axes[0].set_ylabel("Test NRMSE (%)", weight="bold", labelpad=8)
    fig.text(.5, .133, "Training iterations", ha="center", weight="bold", size=11)
    fig.text(.027, .049, f"{run.full.parameters} parameters, no hidden layer. Lowest validation error among "
             f"{run.STARTS} starts per function. Geometric mean over {len(run.NUMBERS)} functions per panel. "
             "Vertical scales differ.", color=GREY, fontsize=9.8)
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "reparametrization.png", dpi=175)
    fig.savefig(folder / "reparametrization.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
