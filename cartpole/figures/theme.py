"""CartPole design layer on top of figkit: the colour of each type of unit, the lines, and the look of a panel.

Teal is PhyKAN in simulation, as in the PhyKAN paper (arXiv:2606.23742). Orange is left out: in the paper it means
PhyKAN on hardware, and nothing here ran on hardware.
"""
from figkit import style
from figkit.palettes import PALETTES

# The kit's palette teal_ochre_plum. Its plum is too close to the blue-black to tell ReLU from SiLU at a glance, so ReLU
# has a clearer plum. The four were tested together for normal vision and the three common kinds of colour blindness.
_KINDS = PALETTES["teal_ochre_plum"]
CLEAR_PLUM = "#673672"
KIND = {"PhyKAN": _KINDS["teal"], "Sigmoid": _KINDS["ochre"], "SiLU": _KINDS["blue_black"], "ReLU": CLEAR_PLUM}

LINE_KW = dict(lw=1.4, ms=4.2, mew=0.9)


def tidy(ax, axis="y"):
    """House look for a quantitative panel: light grid on one axis, no top/right spines."""
    ps = style.PLOT_STYLE
    ax.grid(True, axis=axis, color=ps["grid_color"], lw=ps["grid_lw"], alpha=ps["grid_alpha"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=ps["tick_color"], pad=ps["tick_pad"])
