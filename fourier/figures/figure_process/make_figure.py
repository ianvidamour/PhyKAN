"""Draws the diagram of the whole process (METHODOLOGY.md, sections 2 to 8).

    python fourier/figures/figure_process/make_figure.py        writes outputs/process.png and .pdf
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "common/figkit")]    # the study's design, and figkit

from figkit import layout, schematic, style
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import phykan_design as design

CONFIG = design.load_config(HERE)
WIDTH = CONFIG["canvas"]["width_in"]
LEFT, RIGHT = 0.3, WIDTH - 0.3                          # the outer boxes, in inches
HEAD, BODY = style.SCHEMATIC_STYLE["title_size"], style.SCHEMATIC_STYLE["sublabel_size"]
LINE = 0.135                                            # the distance between two lines of text
ARROW = 0.22                                            # the space of an arrow between two boxes

# The three kinds of boxes: (fill, edge, text)
STEP = (design.pale(design.GREY, 0.7), design.SLATE, design.SLATE)
DATA = (design.IVORY, design.PLUM, design.PLUM)         # what is used: networks and points of the functions
PHYKAN = (design.pale(design.TEAL, 0.87), design.TEAL, design.TEAL)


class Page:
    """Boxes from the top of the page downwards. `y` is the place of the next one."""

    def __init__(self):
        style.apply_matplotlib_style()
        self.fig = layout.new_figure(CONFIG)
        self.ax = self.fig.add_subplot(layout.grid(self.fig, CONFIG["layout"])[0, 0])
        height = CONFIG["canvas"]["height"]
        self.ax.set(xlim=(0, WIDTH), ylim=(0, height))  # one unit is one inch
        self.ax.axis("off")
        self.y = height - 0.12

    def box(self, left, right, top, height, title, lines=(), look=STEP, size=HEAD):
        fill, edge, ink = look
        self.ax.add_patch(FancyBboxPatch((left, top - height), right - left, height, fc=fill, ec=edge,
                                         boxstyle="round,pad=0,rounding_size=0.07", lw=style.SCHEMATIC_STYLE["box_lw"]))
        middle = top - height / 2 + LINE * len(lines) / 2
        self.words((left + right) / 2, middle, title, lines, ink, size)

    def words(self, x, y, title, lines, ink=design.SLATE, size=HEAD):
        schematic.text(self.ax, x, y, title, size, weight="bold", color=ink)
        for number, line in enumerate(lines, start=1):
            schematic.text(self.ax, x, y - 0.015 - LINE * number, line, BODY, color=ink)

    def arrow(self, words=""):
        x = WIDTH / 2
        self.ax.add_patch(FancyArrowPatch((x, self.y - 0.03), (x, self.y - ARROW + 0.03), arrowstyle="->",
                                          color=design.SLATE,
                                          mutation_scale=7, lw=style.SCHEMATIC_STYLE["arrow_lw"], shrinkA=0, shrinkB=0))
        self.ax.text(x + 0.12, self.y - ARROW / 2, words, va="center", fontsize=BODY, color=design.SLATE,
                     style="italic")
        self.y -= ARROW

    def full(self, title, *lines):
        height = 0.24 + LINE * (len(lines) + 0.4)
        self.box(LEFT, RIGHT, self.y, height, title, lines)
        self.y -= height

    def stage(self, title, subtitle, steps):
        """A dashed frame with one row for each step: (what is done, lines, the data and networks used, lines)."""
        heights = []
        for _, lines, _, more in steps:
            heights.append(0.28 + LINE * (max(len(lines), len(more)) + 0.3))
        total = 0.48 + sum(heights) + ARROW * (len(steps) - 1) + 0.12
        bottom = self.y - total
        self.ax.add_patch(FancyBboxPatch((LEFT, bottom), RIGHT - LEFT, total, fc="none", ec=design.MUTED,
                                         ls=(0, (4, 3)),
                                         boxstyle="round,pad=0,rounding_size=0.1", lw=style.SCHEMATIC_STYLE["dash_lw"]))
        self.words(WIDTH / 2, self.y - 0.15, title, [subtitle])
        self.y -= 0.48
        for number, ((what, lines, used, more), height) in enumerate(zip(steps, heights)):
            if number > 0:
                self.arrow()
            self.box(LEFT + 0.15, 4.45, self.y, height, what, lines)
            self.box(4.57, RIGHT - 0.15, self.y, height, used, more, DATA)
            self.y -= height
        self.y = bottom


def architectures(page):
    """The networks that compete: one column for the PhyKANs and one for each unit of the other networks."""
    gap, height = 0.1, 0.24
    width = (RIGHT - LEFT - 3 * gap) / 4
    units = ["sigmoid", "SiLU", "ReLU"]
    rows = [["PhyKAN"] + [f"Additive {unit}" for unit in units],
            ["PhyKAN, 1 hidden"] + [f"Additive {unit}, 1 hidden" for unit in units],
            ["PhyKAN, 2 hidden"] + [f"Additive {unit}, 2 hidden" for unit in units],
            [None] + [f"Standard {unit}, 1 or 2 hidden" for unit in units]]
    for row in rows:
        for column, name in enumerate(row):
            if name:
                left = LEFT + column * (width + gap)
                page.box(left, left + width, page.y, height, name, look=PHYKAN if column == 0 else STEP, size=BODY)
        page.y -= height + 0.06
    lines = ["Each PhyKAN with the corner filter or the Q filter; additive and standard networks without, with fixed "
             "and with batch normalisation",
             "51 architectures with 61 to 65 parameters: 6 PhyKANs, 27 additive and 18 standard networks"]
    for number, line in enumerate(lines):
        schematic.text(page.ax, WIDTH / 2, page.y - 0.06 - LINE * number, line, BODY, color=design.SLATE)
    page.y -= 0.28


def main():
    page = Page()
    page.full("Task: learn functions of 5 inputs",
              "Three families: smooth (α = 4), less smooth (α = 2) and not smooth (α = 1)",
              "Everything below is done for each family separately")
    page.arrow()
    architectures(page)
    page.arrow()
    page.stage("Stage 1: pick the architectures, at every budget", "60 functions of the family", [
        ("1. Choose the learning rate",
         ["Try 6 rates (0.0003 to 0.1), and more while the best is at the edge",
          "For each candidate, function and budget"],
         "25 networks per rate", ["train on 1,280 points", "compare on 320 validation points"]),
        ("2. Keep the winners and the local winners of each kind",
         ["The best at 10,000, and those not significantly different from it",
          "Also the best, or tied with it, at any shorter budget"],
         "validation points only", ["the test points are not used"])])
    page.arrow("the architectures are now fixed")
    page.stage("Stage 2: measure, at 500, 1,000, 2,000, 5,000 and 10,000 iterations",
               "60 new functions of the same family, never used in stage 1", [
        ("3. Choose the learning rate again",
         ["Only the networks kept in stage 1", "For each network, function and budget"],
         "25 networks per rate", ["train on 1,280 points", "compare on 320 validation points"]),
        ("4. Train new networks", ["At the chosen rate, for exactly the budget"],
         "25 new networks", ["new starting weights"]),
        ("5. Test, once", ["The result for a function is the median of its 25 networks"],
         "test set: 16,384 points", ["not used in any step before"])])
    page.arrow()
    page.full("Figure: test error at each training budget",
              "Every kept PhyKAN against every kept additive and standard network: paired test over the 60 functions,",
              "Holm's correction within each budget",
              "The longer run, to 20,000 iterations, is only shown and not tested")
    assert 0.05 < page.y < 0.2, f"the page should end just below the last box: {page.y:.2f} inches are left"
    layout.check_nature_dimensions(page.fig)
    for ending in ("png", "pdf"):
        page.fig.savefig(HERE / "outputs" / f"process.{ending}", facecolor="white")


if __name__ == "__main__":
    main()
