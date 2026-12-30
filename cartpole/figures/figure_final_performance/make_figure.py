#!/usr/bin/env python3
"""The final performance of every network and how it depends on the critic: the percentage of networks that never drop
the pole after the longest training. One line per network, grouped by number of parameters; one symbol per critic.

The horizontal axis is interrupted: one network lies far below the others.

On the right, one column per critic, for the networks of each group. "best" is the highest percentage: with a star if
it is significantly higher than every other network of the group, with n.s. if it is not. Each other network has a star
if it is significantly lower than the best, n.s. if not (paired t-test over the six repeats, Holm's correction over the
networks of the group with that critic)."""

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
# The interrupted axis: its main part, 49 to 101%, and a small part, 8 to 13%, drawn SHIFT to the right of its true
# place. Both parts have the same scale.
MAIN = (49, 101)
LOW = (8, 13)
SHIFT = 33
COLUMNS_IN = {64: 0.42, 16: 0.94, 8: 1.46}      # the columns of the tests, in inches from the right end of the plot


def pale(color, amount):
    """The colour mixed with white: 0 the colour itself, 1 white."""
    return tuple(part + (1 - part) * amount for part in to_rgb(color))


def symbol(critic, color):
    look = SYMBOLS[critic]
    return dict(ls="none", marker=look["marker"], ms=look["size"], mfc=pale(color, look["paler"]), mec=color, mew=0.9)


def place(percent):
    """Where a percentage is drawn on the interrupted axis."""
    if percent >= MAIN[0]:
        return percent
    assert LOW[0] <= percent <= LOW[1], f"{percent} lies in the part of the axis that is not drawn"
    return percent + SHIFT


def interrupt(ax):
    """The horizontal axis in its two parts, with a slanted stroke at each side of the gap."""
    ends = (LOW[1] + SHIFT, MAIN[0])
    foot = ax.get_xaxis_transform()                # x in percent, y in fractions of the plot's height
    ax.plot(ends, [0, 0], transform=foot, color="white", lw=3, clip_on=False, zorder=5)
    for end in ends:
        ax.plot([end - 0.35, end + 0.35], [-0.011, 0.011], transform=foot, color=style.PLOT_STYLE["tick_color"], lw=0.8,
                clip_on=False, zorder=6)


def against_best(results, names):
    """The networks of one group, trained with one critic: {name: what its column says}."""
    present = [name for name in names if name in results]
    if not present:
        return {}
    best = present[0]
    for name in present:
        if results[name][networks.BUDGET // 1000].mean() > results[best][networks.BUDGET // 1000].mean():
            best = name
    words = {}
    others = [name for name in present if name != best]
    for test in budget_figure.comparisons(results, best, others) if others else []:
        words[test["other"]] = "*" if test["p_holm"] < 0.05 else "n.s."
        print(f"        {best} - {test['other']}: {test['mean_difference']:+.1f} points, Holm p {test['p_holm']:.3f}")
    highest_everywhere = len(words) > 0 and all(word == "*" for word in words.values())
    words[best] = "best *" if highest_everywhere else "best n.s."
    return words


def main():
    results = {}
    for critic in networks.CRITICS:
        results[critic] = budget_figure.read(FIGURE_DIR / "extracted_data" / f"final_networks_critic{critic}.tsv")
    fig = layout.new_figure(CONFIG)
    ax = fig.add_subplot(layout.grid(fig, CONFIG["layout"])[0, 0])
    beside = ax.get_yaxis_transform()              # x in fractions of the plot's width, y in lines
    plot_width = ax.get_position().width * fig.get_figwidth()                  # inches
    left = 0.02 / plot_width - CONFIG["layout"]["margin_left_in"] / plot_width     # the left edge of the figure
    right = 1 + (CONFIG["layout"]["margin_right_in"] - 0.02) / plot_width          # the right edge
    column = {critic: 1 + inches / plot_width for critic, inches in COLUMNS_IN.items()}

    y = 0.0
    for parameters, names in networks.GROUPS.items():
        ax.text(left, y, f"{parameters} parameters", transform=beside, ha="left", va="center",
                fontsize=NAME_SIZE + 0.5, fontweight="bold", color=style.PLOT_STYLE["tick_color"])
        ax.plot([left, right], [y - 0.62, y - 0.62], transform=beside, clip_on=False, lw=0.6,
                color=style.PLOT_STYLE["grid_color"])
        y += 1
        words = {}
        for critic in networks.CRITICS:
            print(f"  {parameters} parameters, critic {critic}")
            words[critic] = against_best(results[critic], names)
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
            for critic in percent:
                word = words[critic][name]
                star = word == "*"             # the character sits high in its line, so it is larger and lower
                ax.text(column[critic], y + (0.17 if star else 0), word, transform=beside, ha="center", va="center",
                        fontsize=NAME_SIZE + (3 if star else 0),
                        color=color if word.startswith("best") else style.PLOT_STYLE["tick_color"],
                        fontweight="bold" if word == "best *" else "normal")
            where = {critic: place(value) for critic, value in percent.items()}
            ax.plot([min(where.values()), max(where.values())], [y, y], color=pale(color, 0.7), lw=3.0,
                    solid_capstyle="round", zorder=2)
            for critic in reversed(networks.CRITICS):          # the largest critic is drawn last, on top
                if critic in where:
                    ax.plot(where[critic], y + SYMBOLS[critic]["shift"], zorder=3, **symbol(critic, color))
            y += 1
        y += GAP
    ax.set_ylim(y - GAP - 0.4, -0.62)
    ax.set_yticks([])
    ax.set_xlim(LOW[0] + SHIFT, MAIN[1])
    ticks = [10, 50, 60, 70, 80, 90, 100]
    ax.set_xticks([place(value) for value in ticks], [str(value) for value in ticks])
    ax.set_xlabel("Networks with no drop (%)", fontsize=NAME_SIZE)
    ax.tick_params(axis="x", labelsize=NAME_SIZE - 0.5)
    theme.tidy(ax, axis="x")
    ax.spines["left"].set_visible(False)
    interrupt(ax)
    for critic in networks.CRITICS:
        ax.plot([], [], label=f"critic with {critic} units", **symbol(critic, style.PLOT_STYLE["tick_color"]))
    ax.legend(**{**style.LEGEND, "loc": "lower center", "bbox_to_anchor": (0.5, 1.0), "ncols": 3,
                 "fontsize": NAME_SIZE, "handlelength": 1.0})

    # The heading of the columns: what they compare, and the symbol of each critic.
    middle = (column[64] + column[8]) / 2
    ax.annotate("Difference from the best", (middle, 1), xycoords="axes fraction", xytext=(0, 19),
                textcoords="offset points", ha="center", va="center", fontsize=NAME_SIZE)
    for critic in networks.CRITICS:
        ax.plot(column[critic], 1 + 7 / 72 / (ax.get_position().height * fig.get_figheight()), clip_on=False,
                transform=ax.transAxes, **symbol(critic, style.PLOT_STYLE["tick_color"]))

    layout.check_label_gutters(fig)
    layout.check_nature_dimensions(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"{FIGURE_DIR.name}.{ext}", facecolor="white")


if __name__ == "__main__":
    main()
