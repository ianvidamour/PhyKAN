"""Recreate the figure of the comparison from the paired per-function scores, without training."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent / "figures"), str(ROOT.parents[1] / "common/figkit")]   # the study's design, and figkit

import numpy as np
from figkit import layout, legos, style
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

import phykan_design as design

if __package__:
    from . import run
else:
    import run

CONFIG = design.load_config(ROOT)
# All three are PhyKANs, so all are teal: told apart by shade, marker and line. The full Q filter has the darkest line.
STYLES = {
    "original": dict(label="Original cutoffs", color=design.pale(design.TEAL, 0.5), marker="o", ls=(0, (4, 2))),
    "restricted": dict(label=f"Reparameterized, Q ≤ {run.Q_LIMIT:g}", color=design.pale(design.TEAL, 0.25), marker="s",
                       ls=(0, (1.3, 1.6))),
    "full": dict(label=f"Reparameterized, Q up to {10**(run.LOG_Q0 + run.LOG_QSPAN):g}", color=design.TEAL, marker="D",
                 ls="-"),
}
# alpha: the limits and the ticks of the vertical axis
AXES = {
    4: ((0, 4.35), [0, 1, 2, 3, 4]),
    2: ((4, 18), [4, 7, 10, 13, 16]),
    1: ((30, 52), [30, 35, 40, 45, 50]),
}
LINE = dict(lw=style.PLOT_STYLE["band_lw"], **design.MARKER)


def summarise():
    """{(alpha, filter): one error for each budget}, the geometric mean across the functions."""
    with (run.RESULTS / "comparison.csv").open() as f:
        rows = [row for row in csv.DictReader(f) if row["score"] == "validation_pick"]
    values = {(int(r["alpha"]), r["filter"], int(r["iterations"]), int(r["member"])):
              float(r["nrmse_percent"]) for r in rows}
    expected = len(run.FAMILIES) * len(run.FILTERS) * len(run.BUDGETS) * len(run.NUMBERS)
    if len(values) != expected or len(rows) != expected:
        raise ValueError("Incomplete or duplicated comparison records")
    curves = {}
    for alpha in run.FAMILIES:
        for variant in run.FILTERS:
            curve = []
            for budget in run.BUDGETS:
                errors = [values[alpha, variant, budget, member] for member in run.NUMBERS]
                curve.append(np.exp(np.mean(np.log(errors))))
            curves[alpha, variant] = np.array(curve)
    return curves


def label_heights(ends, step):
    """Where to write the last values, so that nearby ones do not overlap: at least `step` apart."""
    heights = ends.copy()
    order = ends.argsort()
    for low, high in zip(order[:-1], order[1:]):
        shift = max(0, step - (ends[high] - ends[low])) / 2
        heights[low] -= shift
        heights[high] += shift
    return heights


def panel(ax, alpha, curves):
    name = "Rough" if alpha == 1 else run.FAMILIES[alpha]
    limits, ticks = AXES[alpha]
    ax.set_title(f"{name} (α = {alpha})", loc="left", pad=4, weight="semibold")
    ax.set_xscale("log")
    ax.set_xlim(435, 22100)
    ax.set_ylim(*limits)
    ax.set_yticks(ticks)
    ax.set_xticks(run.BUDGETS, [f"{b/1000:g}k" if b >= 1000 else str(b) for b in run.BUDGETS])
    ax.xaxis.set_minor_locator(NullLocator())
    design.tidy(ax)
    ends = np.array([curves[alpha, variant][-1] for variant in run.FILTERS])
    heights = label_heights(ends, step=(limits[1] - limits[0]) * 0.092)
    for variant, end, height in zip(run.FILTERS, ends, heights):
        look = STYLES[variant]
        ax.plot(run.BUDGETS, curves[alpha, variant], color=look["color"], marker=look["marker"], ls=look["ls"], **LINE)
        ax.plot([10900, 12100], [end, height], color=look["color"], lw=style.PLOT_STYLE["grid_lw"])
        ax.text(12500, height, f"{end:.2f}", color=design.TEAL, weight="bold", va="center",
                fontsize=style.DEFAULT_MPL_STYLE["legend.fontsize"])


def draw():
    curves = summarise()
    style.apply_matplotlib_style()
    lay = dict(CONFIG["layout"], row_heights_in=[legos.LANDSCAPE_H_IN],
               row_heights_in_reason="landscape panels of the kit")
    fig = layout.new_figure({**CONFIG, "layout": lay})
    row = layout.free_row_shape(design.GRID["row_span_in"], (1, 1, 1), legos.TWO_FIGURES_GAP_IN, legos.LANDSCAPE_H_IN,
                                letters=3)
    slot = layout.grid(fig, lay)[0, :]
    axes = layout.free_row_axes(fig, slot, row, reason="one panel for each of the three families")
    for ax, alpha in zip(axes, run.FAMILIES):
        panel(ax, alpha, curves)
    axes[0].set_ylabel("Test NRMSE (%)")
    axes[1].set_xlabel("Training iterations")
    design.check(fig, rows=lay)

    # The question and the key above the panels, the note below them; positions in inches.
    width, height = fig.get_size_inches()
    left = lay["margin_left_in"] / width
    fig.text(left, 1 - 0.17 / height, "Does the gain come from reparameterization or sharper filters?", weight="bold",
             fontsize=style.DEFAULT_MPL_STYLE["axes.titlesize"])
    handles = []
    for look in STYLES.values():
        handles.append(Line2D([], [], **look, **LINE))
    fig.legend(handles=handles, ncol=3, loc="center", bbox_to_anchor=(0.5, 1 - 0.36 / height), frameon=False,
               handlelength=3.2, columnspacing=3)
    fig.text(left, 0.07 / height, f"{run.full.parameters} parameters, no hidden layer. Lowest validation error among "
             f"{run.STARTS} starts per function. Geometric mean over {len(run.NUMBERS)} functions per panel. "
             "Vertical scales differ.", color=design.MUTED, fontsize=style.DEFAULT_MPL_STYLE["legend.fontsize"])
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "reparametrization.png", facecolor="white")
    fig.savefig(folder / "reparametrization.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    draw()
