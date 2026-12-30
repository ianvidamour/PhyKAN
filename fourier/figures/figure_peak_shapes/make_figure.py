"""Draw the two H3 target shapes. No model predictions or training data."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "common/figkit")]    # the study's design, and figkit

import numpy as np
from figkit import layout, legos, style

import phykan_design as design

CONFIG = design.load_config(HERE)
# skew of the peak, title, the unit with the predicted advantage, and its colour
SHAPES = [(0, "H3a   Both sides level off", "PhyKAN", design.TEAL),
          (0.4, "H3b   One side keeps falling", "SiLU", design.TAUPE)]


def peak(x, skew):
    """A quartic hill with maximum 1 at x=0.5 and minimum 0 on [0, 1].

    For t = 2x - 1, the derivative with respect to t is proportional to
    -t (1+t) (1-(1-skew)t). The left end is horizontal. The right end
    is horizontal at skew=0 and has zero curvature at skew=2/5.
    Reflect with peak(1-x, skew) to exchange the two sides.
    """
    t = 2*x - 1
    drop = t**2/2 + skew*t**3/3 - (1-skew)*t**4/4
    return 1 - drop/(1/2 + skew/3 - (1-skew)/4)


def shape_panel(ax, skew, title, unit, color):
    """The function in plum; its two ends, where the shapes differ, in the colour of the unit."""
    x = np.linspace(0, 1, 801)
    y = peak(x, skew)
    assert x[y.argmax()] == 0.5 and y.max() == 1 and abs(y.min()) < 1e-12
    line = style.PLOT_STYLE["continuous_trace_lw"]
    ax.axvline(0.5, **design.REFERENCE)
    ax.plot(x, y, color=design.PLUM, lw=line)
    for end in (x < 0.11, x > 0.89):
        ax.plot(x[end], y[end], color=color, lw=2 * line, solid_capstyle="round")
    ax.plot([0, 1], [y[0], y[-1]], ls="", marker="o", color=color, **design.MARKER, zorder=4)
    ax.set(xlim=(-0.025, 1.025), ylim=(-0.07, 1.06), xlabel="Input")
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_title(title, loc="left", pad=13, weight="semibold")
    ax.annotate(f"Predicted advantage for {unit}", (0, 1), xycoords="axes fraction", xytext=(0, 4),
                textcoords="offset points", color=color, weight="semibold")
    design.tidy(ax)


def draw():
    style.apply_matplotlib_style()
    lay = dict(CONFIG["layout"], row_heights_in=[legos.LANDSCAPE_H_IN],
               row_heights_in_reason="landscape panels of the kit")
    fig = layout.new_figure({**CONFIG, "layout": lay})
    cells = layout.grid(fig, lay)
    axes = [fig.add_subplot(cells[0, column]) for column in (0, 1)]
    for ax, shape in zip(axes, SHAPES):
        shape_panel(ax, *shape)
    axes[0].set_ylabel("Target value")
    design.check(fig, rows=lay)
    for ending in ("png", "pdf"):
        fig.savefig(HERE / "outputs" / f"peak_shapes.{ending}", facecolor="white")


if __name__ == "__main__":
    draw()
