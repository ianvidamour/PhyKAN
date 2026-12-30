"""The sharpness of one filter, for common/FILTER_PARAMETERISATION.md. Drawn from its equations; no training."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "common/figkit")]    # the study's design, and figkit

import numpy as np
from figkit import layout, legos, style
from matplotlib.ticker import NullLocator

import phykan_design as design

CONFIG = design.load_config(HERE)
LINE = style.PLOT_STYLE["continuous_trace_lw"]
HALF_POWER = 1 / np.sqrt(2)
# Q: how its curve is drawn. All three are filters of a PhyKAN, so all are teal; the sharper the filter, the paler.
FILTERS = {0.5: dict(color=design.TEAL, ls="-"),
           1: dict(color=design.pale(design.TEAL, 0.25), ls="--"),
           4: dict(color=design.pale(design.TEAL, 0.45), ls="-.")}


def sharpness(ratio):
    """Equation (4): Q of the original filter. ratio: its low-pass corner divided by its high-pass corner, L / H."""
    return np.sqrt(ratio) / (1 + ratio)


def profile(x, q):
    """Equation (3): the amplitude divided by its peak. x: the frequency divided by the centre frequency."""
    return 1 / np.sqrt(1 + (q * (x - 1 / x))**2)


def half_power_points(q):
    """The two places where the amplitude is 1 / sqrt(2) of the peak. The distance between them is 1 / Q."""
    upper = (np.sqrt(1 + 4 * q**2) + 1) / (2 * q)
    points = np.array([1 / upper, upper])
    np.testing.assert_allclose(profile(points, q), HALF_POWER)
    np.testing.assert_allclose(points[1] - points[0], 1 / q)
    return points


def ratio_axis(ax, ticks, label):
    """A horizontal axis of ratios, each tick a power of two. ticks: {the text: its value}."""
    ax.set_xscale("log", base=2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(list(ticks.values()), list(ticks))
    ax.set_xlim(min(ticks.values()), max(ticks.values()))
    ax.set_xlabel(label)
    ax.axvline(1, **design.REFERENCE)


def two_corners(ax):
    """The original filter: its sharpness for every ratio of its two corners."""
    ratio = np.exp2(np.linspace(-4, 4, 1201))
    ax.axhline(0.5, **design.REFERENCE)
    ax.plot(ratio, sharpness(ratio), color=design.TEAL, lw=LINE)
    ax.plot(1, sharpness(1), ls="", marker="o", color=design.TEAL, **design.MARKER, zorder=4)
    ratio_axis(ax, {"1/16": 1 / 16, "1/4": 1 / 4, "1": 1, "4": 4, "16": 16}, "Cutoff ratio L / H")
    ax.set_ylim(0, 0.55)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("Quality factor Q")
    ax.set_title("Sharpness from two cutoffs", loc="left", pad=15, weight="semibold")
    ax.annotate("Maximum Q = 0.5 when L = H", (0.5, 1), xycoords="axes fraction", xytext=(0, 4),
                textcoords="offset points", ha="center", color=design.TEAL, weight="semibold")
    design.tidy(ax)


def three_widths(ax):
    """The Q filter: the same peak with three values of Q. The dots are the half-power points."""
    x = np.exp2(np.linspace(-3, 3, 2401))
    ax.axhline(HALF_POWER, **design.REFERENCE)
    for q, look in FILTERS.items():
        ax.plot(x, profile(x, q), lw=LINE, label=f"Q = {q:g}", **look)
        points = half_power_points(q)
        ax.plot(points, profile(points, q), ls="", marker="o", color=look["color"], **design.MARKER, zorder=4)
    ax.text(0.14, HALF_POWER - 0.02, "Half power", color=design.MUTED, va="top",
            fontsize=style.SCHEMATIC_STYLE["legend_text_size"])
    ticks = {"1/8": 1 / 8, "1/4": 1 / 4, "1/2": 1 / 2, "1": 1, "2": 2, "4": 4, "8": 8}
    ratio_axis(ax, ticks, "Frequency ratio $f\\,/\\,f_c$")
    ax.set_ylim(0, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_ylabel("Relative amplitude")
    ax.set_title("Same peak, different widths", loc="left", pad=15, weight="semibold")
    ax.legend(**dict(style.LEGEND, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, handlelength=2.8))
    design.tidy(ax)


def draw():
    style.apply_matplotlib_style()
    lay = dict(CONFIG["layout"], row_heights_in=[legos.LANDSCAPE_H_IN],
               row_heights_in_reason="landscape panels of the kit")
    fig = layout.new_figure({**CONFIG, "layout": lay})
    cells = layout.grid(fig, lay)
    left, right = fig.add_subplot(cells[0, 0]), fig.add_subplot(cells[0, 1])
    two_corners(left)
    three_widths(right)
    layout.place_panel_letters(fig, {"a": left, "b": right}, dy_in=0.19)      # at the height of the titles
    design.check(fig, rows=lay)
    for ending in ("png", "pdf"):
        fig.savefig(HERE / "outputs" / f"filter_sharpness.{ending}", facecolor="white")


if __name__ == "__main__":
    draw()
