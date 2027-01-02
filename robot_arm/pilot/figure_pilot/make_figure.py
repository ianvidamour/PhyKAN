#!/usr/bin/env python3
"""The robot arm pilot. a, the arm: its six joint angles are the inputs, the position of its hand is the output.
b, the typical distance between the position a network gives and the true one, for seven networks of about 2,000
parameters. One symbol per run, four runs; the vertical line is their mean. On the right, the number of hidden layers
of each network, chosen by validation among the numbers in brackets."""

from __future__ import annotations

# ---- FigKit no-install import header. Keep before figkit imports. ----
import sys
from pathlib import Path

FIGURE_DIR = Path(__file__).resolve().parent
_PROJECT = FIGURE_DIR.parents[2]
_FIGKIT = _PROJECT / "common" / "figkit"
if not (_FIGKIT / "figkit").is_dir():
    raise RuntimeError(f"Could not find FigKit in common/figkit from {__file__}")
sys.path.insert(0, str(_FIGKIT))
# ---------------------------------------------------------------------

import csv  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from figkit import config, layout, modload, style  # noqa: E402

theme = modload.load_module("cartpole_theme", _PROJECT / "cartpole" / "figures" / "theme.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()

GROUPS = {"Standard networks": ("Standard SiLU", "Standard sigmoid", "Standard ReLU"),
          "PhyKAN and additive networks": ("PhyKAN, Q filter", "PhyKAN, corner filter", "Additive SiLU",
                                                  "Additive sigmoid")}
NAME_SIZE = 7.5
GAP = 0.45                  # empty space above a heading, in lines


def read():
    """{network: (distances of its runs in mm, hidden layers, numbers of hidden layers tried)}"""
    found = {}
    with open(FIGURE_DIR / "extracted_data" / "final_runs.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            distances, _, _ = found.setdefault(row["network"], ([], row["hidden_layers"], row["layers_tried"]))
            distances.append(float(row["median_distance_mm"]))
    return found


def color_of(name):
    for unit, color in theme.KIND.items():
        if unit.lower() in name.lower():
            return color
    raise ValueError(name)


def draw_arm(ax):
    ax.imshow(plt.imread(FIGURE_DIR / "arm.png"))
    ax.set_anchor("W")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    ax.text(0.42, 0.13, "in: six joint angles\nout: position of the hand", transform=ax.transAxes, fontsize=NAME_SIZE,
            va="center", linespacing=1.5)


def draw_results(ax, results):
    beside = ax.get_yaxis_transform()               # x in fractions of the plot's width, y in lines
    plot_width = ax.get_position().width * ax.figure.get_figwidth()            # inches
    names_at, column = -1.6 / plot_width, 1 + 0.5 / plot_width
    y = 0.0
    for heading, names in GROUPS.items():
        ax.text(names_at, y, heading, transform=beside, va="center", fontsize=NAME_SIZE, fontweight="bold")
        y += 1
        for name in names:
            distances, layers, tried = results[name]
            assert len(distances) == 4, name
            color = color_of(name)
            ax.text(-0.03, y, name, transform=beside, ha="right", va="center", fontsize=NAME_SIZE, color=color,
                    fontweight="bold" if name.startswith("PhyKAN") else "normal")
            ax.plot(distances, [y] * 4, ls="none", marker="o", ms=4.6, mfc="none", mec=color, mew=1.0, zorder=3)
            ax.plot([np.mean(distances)] * 2, [y - 0.32, y + 0.32], color=color, lw=1.8, zorder=2)
            ax.text(column, y, f"{layers}  (of {tried})".replace("-", "\u2013") if tried != "2" else "2  (only 2)",
                    transform=beside, ha="center", va="center", fontsize=NAME_SIZE)
            print(f"{name:24s} mean {np.mean(distances):5.1f} mm  runs {min(distances):.1f} to {max(distances):.1f}")
            y += 1
        y += GAP
    ax.set_ylim(y - GAP - 0.4, -0.55)
    ax.set_yticks([])
    ax.set_xlim(0, 18)
    ax.set_xticks(range(0, 19, 3))
    ax.set_xlabel("Typical distance from the true position (mm)", fontsize=NAME_SIZE)
    theme.tidy(ax, axis="x")
    ax.spines["left"].set_visible(False)
    ax.annotate("Hidden layers", (column, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
                ha="center", va="center", fontsize=NAME_SIZE)


def main():
    fig = layout.new_figure(CONFIG)
    grid = layout.grid(fig, CONFIG["layout"])
    arm, plot = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    draw_arm(arm)
    draw_results(plot, read())
    layout.place_panel_letters(fig, {"a": arm, "b": plot}, shifts={"b": (-1.45, 0)},
                               reason="the names of the networks belong to panel b and stand on its left")
    layout.check_label_gutters(fig)
    layout.check_nature_dimensions(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"{FIGURE_DIR.name}.{ext}", facecolor="white")


if __name__ == "__main__":
    main()
