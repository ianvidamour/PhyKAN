#!/usr/bin/env python3
"""The final performance of every network and how it depends on the critic: the percentage of networks that never drop
the pole after the longest training. One line per network, grouped by number of parameters; one symbol per critic."""

from __future__ import annotations

# ---- FigKit no-install import header. Keep before figkit imports. ----
import sys
from pathlib import Path

FIGURE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = FIGURE_DIR.parents[1]            # cartpole/
_FIGKIT = _REPO_ROOT.parent / "common" / "figkit"
if not (_FIGKIT / "figkit").is_dir():
    raise RuntimeError(f"Could not find FigKit in common/figkit from {__file__}")
sys.path.insert(0, str(_FIGKIT))
sys.path.insert(0, str(_REPO_ROOT.parent))    # the project
# ---------------------------------------------------------------------

from figkit import config, layout, modload, style  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from cartpole import setups as su  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
budget_figure = modload.load_module("budget_figure", _REPO_ROOT / "figures" / "budget_figure.py")
networks = modload.load_module("networks", FIGURE_DIR / "networks.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()

# The larger the critic, the larger and darker its symbol. paler: how far its colour is mixed with white.
# shift: the three symbols stand slightly above one another, so that equal results do not hide each other.
SYMBOLS = {64: dict(marker="o", size=6.6, paler=0.0, shift=-0.2),
           16: dict(marker="s", size=5.0, paler=0.35, shift=0.0),
           8: dict(marker="^", size=5.0, paler=0.65, shift=0.2)}
NAME_SIZE = 7.5
GAP = 0.45            # empty space above a heading, in lines


def pale(color, amount):
    """The colour mixed with white: 0 the colour itself, 1 white."""
    return tuple(part + (1 - part) * amount for part in to_rgb(color))


def symbol(critic, color):
    look = SYMBOLS[critic]
    return dict(ls="none", marker=look["marker"], ms=look["size"], mfc=pale(color, look["paler"]), mec=color, mew=0.9)


def main():
    results = {}
    for critic in networks.CRITICS:
        results[critic] = budget_figure.read(FIGURE_DIR / "extracted_data" / f"final_networks_critic{critic}.tsv")
    fig = layout.new_figure(CONFIG)
    ax = fig.add_subplot(layout.grid(fig, CONFIG["layout"])[0, 0])
    beside = ax.get_yaxis_transform()              # x in fractions of the plot's width, y in lines

    y = 0.0
    for parameters, names in networks.GROUPS.items():
        ax.text(-0.325, y, f"{parameters} parameters", transform=beside, ha="left", va="center",
                fontsize=NAME_SIZE + 0.5, fontweight="bold", color=style.PLOT_STYLE["tick_color"])
        ax.plot([-0.325, 1], [y - 0.62, y - 0.62], transform=beside, clip_on=False, lw=0.6,
                color=style.PLOT_STYLE["grid_color"])
        y += 1
        for name, text in names.items():
            count = str(su.build(su.make_setup(name), 0).parameter_count())
            assert count in parameters.split("\u2013"), f"{name} has {count} parameters, not {parameters}"
            percent = {}
            for critic in networks.CRITICS:
                if name in results[critic]:
                    percent[critic] = 100 * results[critic][name][networks.BUDGET // 1000].mean()
            print(f"{parameters:>6s}  {name:28s}", {critic: round(value, 1) for critic, value in percent.items()})
            if not percent:
                continue                           # no critic is finished: the network is not drawn yet
            color = theme.KIND[text.split(",")[0]]
            weight = "bold" if text.startswith("PhyKAN") else "normal"
            ax.text(-0.02, y, text, transform=beside, ha="right", va="center", fontsize=NAME_SIZE, color=color,
                    fontweight=weight)
            ax.plot([min(percent.values()), max(percent.values())], [y, y], color=pale(color, 0.7), lw=3.0,
                    solid_capstyle="round", zorder=2)
            for critic in reversed(networks.CRITICS):          # the largest critic is drawn last, on top
                if critic in percent:
                    ax.plot(percent[critic], y + SYMBOLS[critic]["shift"], zorder=3, **symbol(critic, color))
            y += 1
        y += GAP
    ax.set_ylim(y - GAP - 0.4, -0.62)
    ax.set_yticks([])
    ax.set_xlim(50, 101)
    ax.set_xticks(range(50, 101, 10))
    ax.set_xlabel("Networks with no drop (%)", fontsize=NAME_SIZE)
    ax.tick_params(axis="x", labelsize=NAME_SIZE - 0.5)
    theme.tidy(ax, axis="x")
    ax.spines["left"].set_visible(False)
    for critic in networks.CRITICS:
        ax.plot([], [], label=f"critic with {critic} units", **symbol(critic, style.PLOT_STYLE["tick_color"]))
    ax.legend(**{**style.LEGEND, "loc": "lower center", "bbox_to_anchor": (0.5, 1.0), "ncols": 3,
                 "fontsize": NAME_SIZE, "handlelength": 1.0})

    layout.check_label_gutters(fig)
    layout.check_nature_dimensions(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"{FIGURE_DIR.name}.{ext}", facecolor="white")


if __name__ == "__main__":
    main()
