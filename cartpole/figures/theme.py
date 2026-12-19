"""CartPole design layer on top of figkit: which colour, marker and line each setup gets.

Colour follows the PhyKAN paper (arXiv:2606.23742): teal = PhyKAN in simulation, black =
multilayer perceptron (here SiLU). Orange (and ochre/brown) is left out: in the paper it
means PhyKAN on hardware, and nothing here ran on hardware.
Within a family, the second variant is told apart by marker, open fill and dashed line;
the second SiLU variant is also drawn in grey.
"""
from figkit import style
from figkit.palettes import COLORS

PHYKAN = COLORS["teal"]
SILU = COLORS["blue_black"]
SILU_2 = COLORS["medium_gray"]

LINE_KW = dict(lw=1.4, ms=4.2, mew=0.9)


def tidy(ax, axis="y"):
    """House look for a quantitative panel: light grid on one axis, no top/right spines."""
    ps = style.PLOT_STYLE
    ax.grid(True, axis=axis, color=ps["grid_color"], lw=ps["grid_lw"], alpha=ps["grid_alpha"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=ps["tick_color"], pad=ps["tick_pad"])


# figure_budget: the four setups run to 450 final networks, by label (cartpole/setups.py).
# PhyKAN teal; the three SiLU setups told apart by marker, fill and line (black, grey, black dotted).
BUDGET = {
    "PhyKAN fixed": dict(label="PhyKAN 19, fixed rule (0.197)", color=PHYKAN, marker="o", ls="-", filled=True),
    "SiLU none": dict(label="SiLU 19, none", color=SILU, marker="s", ls="-", filled=True),
    "SiLU fixed 1": dict(label="SiLU 19, fixed scale 1", color=SILU_2, marker="D", ls="--", filled=False),
    "SiLU BN": dict(label="SiLU 23, batch norm. from 1", color=SILU, marker="^", ls=":", filled=False),
}


def budget_kw(name):
    s = BUDGET[name]
    return dict(color=s["color"], marker=s["marker"], ls=s["ls"], mfc=s["color"] if s["filled"] else "white",
                mec=s["color"], **LINE_KW)
