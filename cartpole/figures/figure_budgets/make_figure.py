#!/usr/bin/env python3
"""Learning on CartPole: the percentage of networks that never drop the pole after each training budget. One panel for
each number of parameters, so that every network is compared only with networks of its own size.

The colour gives the unit; the marker and the line give the normalisation, or the filter of the PhyKAN. A star above a
budget, in the colour of the highest network, means that it is significantly higher than every other network of the
panel (paired t-test over the six repeats, Holm's correction over the networks of the panel at that budget)."""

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

import numpy as np  # noqa: E402
from figkit import config, layout, modload, style  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from common.stats import wilson  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
budget_figure = modload.load_module("budget_figure", _REPO_ROOT / "figures" / "budget_figure.py")
networks = modload.load_module("networks", _REPO_ROOT / "figures" / "figure_final_performance" / "networks.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()

PANELS = {"13": "parameters_13.tsv", "15\u201316": "parameters_15-16.tsv", "19": "parameters_19.tsv"}
# What follows the unit in the name of a network (networks.py): marker, line and whether the marker is filled
LOOKS = {"corner filter": dict(marker="o", ls="-", filled=True),
         "Q filter": dict(marker="o", ls="--", filled=False),
         "no normalisation": dict(marker="s", ls="-", filled=True),
         "mean only": dict(marker="v", ls="-.", filled=False),
         "fixed scale": dict(marker="D", ls="--", filled=False),
         "batch norm.": dict(marker="^", ls=":", filled=False)}
STAR_AT = 103            # height of the stars, in percent
STAR_SIZE = 10


def look_of(name):
    """How a network is drawn. name: as written in networks.py, for example "SiLU, fixed scale"."""
    unit, variant = name.split(", ", 1)
    color, look = theme.KIND[unit], LOOKS[variant]
    return dict(color=color, marker=look["marker"], ls=look["ls"], mfc=color if look["filled"] else "white", mec=color,
                **theme.LINE_KW)


def clear_winners(results):
    """{budget: the network that is significantly higher than every other}, for the budgets that have one."""
    found = {}
    for budget in budget_figure.trained(results, next(iter(results))):
        at_budget = {name: {budget: values[budget]} for name, values in results.items()}
        best = max(at_budget, key=lambda name: at_budget[name][budget].mean())
        others = [name for name in results if name != best]
        tests = budget_figure.comparisons(at_budget, best, others)
        largest_p = max(test["p_holm"] for test in tests)
        print(f"  {budget:3d}k  highest: {best:20s} largest corrected p against the others {largest_p:.3f}")
        if largest_p < 0.05:
            found[budget] = best
    return found


def panel(ax, results, names, title):
    """results: {network: {budget: outcome, one row per repeat}}. names: {network: the name written in the figure}."""
    for order, network in enumerate(results):
        budgets = budget_figure.trained(results, network)
        outcomes = [results[network][budget] for budget in budgets]
        percent = np.array([100 * outcome.mean() for outcome in outcomes])
        low, high = wilson(np.array([outcome.sum() for outcome in outcomes]), outcomes[0].size)
        top = 4 if network.startswith("PhyKAN") else 3
        ax.errorbar(budgets, percent, yerr=[percent - 100 * low, 100 * high - percent], capsize=0, elinewidth=0.8,
                    zorder=top, **look_of(names[network]))
    print(title)
    for budget, network in clear_winners(results).items():
        color = look_of(names[network])["color"]
        ax.annotate("*", (budget, STAR_AT), xytext=(0, -0.22 * STAR_SIZE), textcoords="offset points", ha="center",
                    va="center", fontsize=STAR_SIZE, fontweight="bold", color=color)
    ax.set_title(title, pad=4, fontweight="bold")
    ax.set_xticks([50, 150, 250, 350], ["50k", "150k", "250k", "350k"])
    ax.set_xlim(30, 370)
    ax.set_xlabel("Training budget (steps)")
    ax.set_ylim(0, 106)
    ax.set_yticks(range(0, 101, 20))
    theme.tidy(ax)


def key(fig, drawn):
    """The key above the panels, one column for each unit. drawn: the names that are in the figure."""
    units = {}
    for name in drawn:
        units.setdefault(name.split(", ")[0], []).append(name)
    rows = max(len(names) for names in units.values())
    lines, texts = [], []
    for names in units.values():
        for name in names + [""] * (rows - len(names)):          # empty entries keep one unit in one column
            lines.append(Line2D([], [], **look_of(name)) if name else Line2D([], [], ls="none"))
            texts.append(name)
    fig.legend(lines, texts, **dict(style.LEGEND, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncols=len(units),
                                    handlelength=2.6))


def main():
    fig = layout.new_figure(CONFIG)
    grid = layout.grid(fig, CONFIG["layout"])
    drawn, axes = [], []
    for column, (parameters, file) in enumerate(PANELS.items()):
        results = budget_figure.read(FIGURE_DIR / "extracted_data" / file)
        names = networks.GROUPS[parameters]
        ax = fig.add_subplot(grid[0, column])
        panel(ax, results, names, f"{parameters} parameters")
        axes.append(ax)
        drawn += [names[network] for network in results if names[network] not in drawn]
    axes[0].set_ylabel("Networks with no drop (%)")
    order = list(theme.KIND)
    drawn.sort(key=lambda name: (order.index(name.split(", ")[0]), list(LOOKS).index(name.split(", ")[1])))
    key(fig, drawn)
    layout.place_panel_letters(fig, dict(zip("abc", axes)))
    layout.check_label_gutters(fig)
    layout.check_nature_dimensions(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"{FIGURE_DIR.name}.{ext}", facecolor="white")


if __name__ == "__main__":
    main()
