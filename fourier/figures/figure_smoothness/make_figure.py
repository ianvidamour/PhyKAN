#!/usr/bin/env python3
"""Draws the figure from the tables in extracted_data/. It trains and computes nothing else.

    python fourier/figures/figure_smoothness/make_figure.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
sys.path[:0] = [str(HERE.parent), str(REPOSITORY / "common" / "figkit")]    # the study's design, and figkit

import numpy as np
import matplotlib.pyplot as plt
from figkit import layout, plotting, schematic, style
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch

import phykan_design as design

CONFIG = design.load_config(HERE)

# How each category of the tables is drawn: the colour gives the kind, the line and the marker give the unit, and a
# diamond means two hidden layers.
LOOK_OF_UNIT = {"sigmoid": dict(ls="-", marker="o"), "SiLU": dict(ls=(0, (3, 1.5)), marker="s"),
                "ReLU": dict(ls=(0, (1, 1.3)), marker="^")}


def look_of(category):
    """Colour, line and marker of a category, for example "Additive, sigmoid, 2 hidden layers"."""
    words = category.split(", ")
    if category.startswith("PhyKAN"):
        color, unit = design.TEAL, "sigmoid"
    elif category.startswith("Additive"):
        color, unit = design.TAUPE, words[1]
    else:
        color, unit = design.SLATE, words[1]
    look = dict(LOOK_OF_UNIT[unit], color=color)
    if words[-1] == "2 hidden layers":
        look["marker"] = "D"
    return look


CHOSEN_AT = 10_000              # the budget at which the networks were chosen; the longer run is only shown
FAMILIES = {4: "Smooth", 2: "Less smooth", 1: "Not smooth"}                 # alpha: wave k has strength 1 / k^alpha
PHYKAN = "phykan_q_5d_0_f4_gain30_bias"                                       # the PhyKAN winner in all three families


# ---- Data ----

def read_table(name):
    with open(HERE / "extracted_data" / name) as f:
        lines = [line for line in f if not line.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def read_errors():
    """{(alpha, architecture): {budget: one test error for each member}}"""
    errors = defaultdict(lambda: defaultdict(list))
    for row in read_table("errors.tsv"):
        errors[int(row["alpha"]), row["architecture"]][int(row["budget"])].append(float(row["error"]))
    return errors


# ---- a: the networks that compete ----

def edge_box(ax, x, y, w, h, curve, color):
    """A small box with the curve that one connection has learned, scaled to the box."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.022",
                                facecolor="white", edgecolor=schematic.INK, lw=style.SCHEMATIC_STYLE["box_lw"],
                                zorder=3))
    t = np.linspace(-1, 1, len(curve))
    height = (curve - curve.min()) / np.ptp(curve) - 0.5
    ax.plot(x + t * w * 0.38, y + height * h * 0.62, color=color, lw=style.SCHEMATIC_STYLE["curve_lw"],
            solid_capstyle="round", zorder=4)


def node(ax, x, y, r, color):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=schematic.INK, lw=style.SCHEMATIC_STYLE["node_lw"],
                        zorder=5))


def link(ax, *ends):
    schematic.connect(ax, *ends, alpha=0.8)


def thin_line(ax, x, y):
    """A connection of the standard network, which has too many for link()."""
    ax.plot(x, y, color=schematic.INK, lw=style.SCHEMATIC_STYLE["network_lw"], alpha=0.45, zorder=1)


def output_node(ax, x, y):
    node(ax, x, y, 0.06, "white")
    schematic.text(ax, x, y, "+", style.SCHEMATIC_STYLE["title_size"], weight="semibold")


def describe(ax, x, name, *words):
    """The title on the same line as the titles of the panels beside it, and two lines of text below the drawing."""
    ax.annotate(name, (x, 1), xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points",
                ha="center", va="baseline", fontsize=style.DEFAULT_MPL_STYLE["axes.titlesize"], weight="semibold",
                annotation_clip=False)
    for line, y in zip(words, (0.115, 0.015)):
        schematic.text(ax, x, y, line, style.SCHEMATIC_STYLE["box_text_size"], color=design.MUTED)


def summed_network(ax, rows, x, color, curve, hidden):
    """A PhyKAN or an additive network: every input has its own curve, and the curves are added. x: of the inputs.
    hidden: the sum goes into one sigmoid neuron, and more units follow."""
    middle = rows.mean()
    r, w, h = 0.045, 0.26, 0.125                            # radius of an input; width and height of a box
    for y in rows:
        node(ax, x, y, r, color)
        link(ax, x + r, y, x + 0.12, y)
        edge_box(ax, x + 0.12 + w / 2, y, w, h, curve, color)
        link(ax, x + 0.12 + w, y, x + 0.60 - 0.055, middle)
    if hidden:
        node(ax, x + 0.60, middle, 0.06, color)
        link(ax, x + 0.66, middle, x + 0.72, middle)
        edge_box(ax, x + 0.72 + w / 2, middle, w, h, curve, color)
        link(ax, x + 0.72 + w, middle, x + 1.10 - 0.055, middle)
        output_node(ax, x + 1.10, middle)
    else:
        output_node(ax, x + 0.60, middle)


def standard_network(ax, rows, units, x):
    """Every input goes into every unit. units: the height of each unit."""
    middle = rows.mean()
    for y in rows:
        for unit in units:
            thin_line(ax, [x, x + 0.42], [y, unit])
        node(ax, x, y, 0.045, design.SLATE)
    for unit in units:
        thin_line(ax, [x + 0.42, x + 0.84], [unit, middle])
        node(ax, x + 0.42, unit, 0.034, design.SLATE)
    output_node(ax, x + 0.84, middle)


def structures(ax):
    """One unit is one inch, so circles are round and sizes are those on paper."""
    width, height = design.GRID["row_span_in"], design.SQUARE_IN
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    rows = np.linspace(height - 0.10, 0.34, 5)              # the height of each input
    u = np.linspace(-1, 1, 60)
    filter_curve = 1 / np.sqrt((1 + 10 ** (3.2 * u)) * (1 + 10 ** (-3.2 * u)))
    unit_curve = 1 / (1 + np.exp(-5 * u))

    summed_network(ax, rows, 0.00, design.TEAL, filter_curve, hidden=False)
    describe(ax, 0.31, "PhyKAN", "4 filters per input, corner or Q filter", "61 parameters")
    summed_network(ax, rows, 1.05, design.TEAL, filter_curve, hidden=True)
    describe(ax, 1.62, "PhyKAN, 1 or 2 hidden", "3 per input, then 5; or 2, then 3", "61 parameters")
    summed_network(ax, rows, 2.60, design.TAUPE, unit_curve, hidden=False)
    describe(ax, 2.91, "Additive", "3 or 4 units per input", "61 parameters")
    summed_network(ax, rows, 3.65, design.TAUPE, unit_curve, hidden=True)
    describe(ax, 4.22, "Additive, 1 or 2 hidden", "2 or 3 per input, then 5; or 2, then 3", "61 parameters")
    standard_network(ax, rows, np.linspace(height - 0.08, 0.32, 9), 5.25)
    describe(ax, 5.67, "Standard network", "8 or 9 units; or 6, then 2 or 3", "61 to 65 parameters")
    for part in ax.get_children():
        part.set_clip_on(False)


# ---- e: the gain grows with smoothness ----

def gain_panel(ax):
    """Error of the best additive and of the best standard network divided by that of the PhyKAN, at 10,000
    iterations, for each family. The best network of a kind is its winner on validation (winners.tsv); the ratio is
    the geometric mean over the 60 test functions of the ratio on each function, with its 95% bootstrap interval
    (tests.tsv)."""
    best = {}                                               # (alpha, kind): the winner
    for row in read_table("winners.tsv"):
        if row["role"] == "winner":
            kind = row["category"].split(",")[0]
            best[int(row["alpha"]), kind] = row["architecture"]
    tests = {}                                              # (alpha, architecture): its test against the PhyKAN
    for row in read_table("tests.tsv"):
        if row["phykan"] == PHYKAN and int(row["budget"]) == CHOSEN_AT:
            tests[int(row["alpha"]), row["architecture"]] = row
    alphas = sorted(FAMILIES)
    for kind, label, color, face in (("Additive", "Best additive", design.TAUPE, design.TAUPE),
                                     ("Network", "Best standard", design.SLATE, "white")):
        found = [tests[alpha, best[alpha, kind]] for alpha in alphas]
        ratio = np.array([float(row["error_divided_by_phykan"]) for row in found])
        low = np.array([float(row["low95"]) for row in found])
        high = np.array([float(row["high95"]) for row in found])
        ax.errorbar(alphas, ratio, yerr=[ratio - low, high - ratio], color=color, marker="o", **design.MARKER,
                    mfc=face, lw=style.PLOT_STYLE["band_lw"], capsize=design.CAP_SIZE,
                    elinewidth=style.PLOT_STYLE["reference_lw"], label=label, zorder=4)
    plotting.style_log_axes(ax, xlabel="Smoothness α", ylabel="Error ÷ PhyKAN error",
                            title="Gain of the PhyKAN", log_y=True)
    ax.set_xscale("log", base=2)
    ax.set_xticks(alphas, [str(alpha) for alpha in alphas])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(0.8, 5)
    ax.set_ylim(0.7, 200)
    ax.set_yticks([1, 10, 100], ["1", "10", "100"])
    ax.yaxis.set_minor_formatter("")
    ax.legend(**dict(style.LEGEND, loc="upper left"))
    ax.yaxis.tick_right()                       # its y axis on the outer edge, where the margin holds the label
    ax.yaxis.set_label_position("right")
    ax.spines["right"].set_visible(True)
    ax.spines["left"].set_visible(False)


# ---- b, c, d: what is learned ----

def function_panel(ax, alpha, first):
    """The part of one function that depends on each of its five inputs."""
    table = [row for row in read_table("functions.tsv") if int(row["alpha"]) == alpha]
    shades = [1.0, 0.8, 0.62, 0.46, 0.32]
    for i, shade in enumerate(shades):
        part = [row for row in table if int(row["input"]) == i + 1]
        x = [float(row["x"]) for row in part]
        y = [float(row["y"]) for row in part]
        ax.plot(x, y, color=design.PLUM, alpha=shade, lw=style.PLOT_STYLE["continuous_trace_lw"],
                solid_capstyle="round")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_title(f"{FAMILIES[alpha]} (α = {alpha})", pad=4, weight="semibold")
    ax.set_xlabel("Input")
    if first:
        ax.set_ylabel("Contribution")
    design.tidy(ax)


# ---- f, g, h: how well it is learned ----

def error_line(ax, row, by_budget):
    """The line of one kept network. row: of winners.tsv. by_budget: {budget: the test error of each member}."""
    name, look, winner = row["category"], look_of(row["category"]), row["role"] == "winner"
    color, marker = look["color"], look["marker"]
    open_marker = "hidden" in name or name.startswith("Network")
    face = "white" if open_marker else color
    top = 6 if name.startswith("PhyKAN") else 4
    budgets = sorted(by_budget)
    centre = np.array([np.percentile(by_budget[budget], 50) for budget in budgets])
    low = np.array([np.percentile(by_budget[budget], 25) for budget in budgets])
    high = np.array([np.percentile(by_budget[budget], 75) for budget in budgets])
    tested = sum(budget <= CHOSEN_AT for budget in budgets)         # the last point is the longer run
    if winner:
        size = dict(lw=style.PLOT_STYLE["band_lw"], **design.MARKER)
    else:
        size = design.KEPT
    ax.plot(budgets[tested - 1:], centre[tested - 1:], color=color, marker=marker, mfc=face, alpha=0.45, zorder=3,
            **size)
    if winner:
        plotting.draw_band(ax, budgets[:tested], centre[:tested], low[:tested], high[:tested], color=color, label=name,
                           marker=marker)
        ax.lines[-1].set(markerfacecolor=face, zorder=top)
    else:
        ax.plot(budgets[:tested], centre[:tested], color=color, marker=marker, mfc=face, zorder=top, label="_",
                **size)


def error_panel(ax, errors, alpha, first):
    """One line for each network of winners.tsv that has stage-two runs. Open markers: 1 or 2 hidden layers. Thin lines:
    kept but not the winner (tied with it at 10,000, or the best or tied at a shorter budget). Pale, on the right: the
    longer run."""
    for row in read_table("winners.tsv"):
        if int(row["alpha"]) == alpha and (alpha, row["architecture"]) in errors:
            by_budget = errors[alpha, row["architecture"]]
            error_line(ax, row, by_budget)
    ax.axvline(CHOSEN_AT * 2 ** 0.5, **design.REFERENCE, zorder=1)
    plotting.style_log_axes(ax, xlabel="Training budget (iterations)", ylabel="Test error" if first else "",
                            title=f"{FAMILIES[alpha]} functions", log_y=True)
    ax.set_xticks(sorted(by_budget), ["500", "1k", "2k", "5k", "10k", "20k"])
    ax.xaxis.set_minor_formatter("")


def always_better(rows):
    """Is this PhyKAN significantly better than every kept network that is not a PhyKAN? rows: its tests at one
    budget."""
    for row in rows:
        if float(row["error_divided_by_phykan"]) <= 1 or float(row["p_holm"]) >= 0.05:
            return False
    return True


def better_than_phykan(rows):
    """The networks that are significantly better than this PhyKAN."""
    found = set()
    for row in rows:
        if float(row["error_divided_by_phykan"]) < 1 and float(row["p_holm"]) < 0.05:
            found.add(row["architecture"])
    return found


def mark_significant(ax, errors, alpha):
    """The winner gets the star. A teal star below a kept PhyKAN that is significantly better than every kept network
    that is not a PhyKAN. A brown star below the lowest network that is significantly better than every kept
    PhyKAN."""
    tests = defaultdict(lambda: defaultdict(list))                  # budget: phykan: its tests
    for row in read_table("tests.tsv"):
        if int(row["alpha"]) == alpha:
            tests[int(row["budget"])][row["phykan"]].append(row)
    for budget, by_phykan in tests.items():
        best = [phykan for phykan, rows in by_phykan.items() if always_better(rows)]
        ahead = set.intersection(*[better_than_phykan(rows) for rows in by_phykan.values()])
        assert all(name.startswith("additive") for name in ahead), "the brown star stands for an additive network"
        if best:
            names, color = best, design.TEAL
        elif ahead:
            names, color = ahead, design.TAUPE
        else:
            continue
        y = min(np.median(errors[alpha, name][budget]) for name in names)
        ax.annotate("*", (budget, y), xytext=(0, -0.9 * design.STAR_SIZE), textcoords="offset points", ha="center",
                    va="center", fontsize=design.STAR_SIZE, weight="bold", color=color, zorder=7)


def share_limits(axes):
    """The same y axis, just large enough for the data of all, so that the panels can be compared."""
    low = min(ax.get_ylim()[0] for ax in axes)
    high = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(low, high)


# ---- The figure ----

def key_line(color, **look):
    """A line for the key, as wide as the winners' lines unless `look` says otherwise."""
    usual = dict(color=color, lw=style.PLOT_STYLE["band_lw"], **design.MARKER)
    usual.update(look)
    return Line2D([], [], **usual)


def key(ax):
    """What the lines, markers and stars of f-h mean, in the slot beside them."""
    ax.axis("off")
    entries = {"PhyKAN Q": key_line(design.TEAL, marker="o"),
               "Additive": key_line(design.TAUPE, marker="o"),
               "Standard": key_line(design.SLATE, marker="o", mfc="white"),
               "no hidden layer": key_line(design.MUTED, marker="o", ls=""),
               "1 hidden layer": key_line(design.MUTED, marker="o", mfc="white", ls=""),
               "2 hidden layers": key_line(design.MUTED, marker="D", mfc="white", ls=""),
               "kept, not the winner": Line2D([], [], color=design.MUTED, **design.KEPT),
               "PhyKAN better than all": Line2D([], [], color=design.TEAL, marker="$*$", ls="",
                                                markersize=design.STAR_SIZE * 0.6)}
    look = dict(style.LEGEND, loc="center left", borderaxespad=0)
    ax.legend(entries.values(), entries.keys(), **look)


def main():
    style.apply_matplotlib_style()
    row = design.SHAPES["four_squares"]
    lay = dict(CONFIG["layout"], row_heights_in=[row.height_in] * 3,
               row_heights_in_reason="every row as high as the square cells")
    fig = layout.new_figure(dict(CONFIG, layout=lay))
    gs = layout.grid(fig, lay)
    a = fig.add_subplot(gs[0, :])
    structures(a)
    *examples, gain = layout.free_row_axes(fig, gs[1, :], row, reason="four square cells")
    *results, legend = layout.free_row_axes(fig, gs[2, :], row, reason="four square cells")
    errors = read_errors()
    for i, alpha in enumerate(FAMILIES):
        function_panel(examples[i], alpha, i == 0)
        error_panel(results[i], errors, alpha, i == 0)
        mark_significant(results[i], errors, alpha)
    share_limits(examples)
    for ax in results:
        ax.set_ylim(1e-5, 1)            # 1: the variance of the functions, the error of a network that learned nothing
    gain_panel(gain)
    key(legend)

    layout.place_panel_letters(fig, dict(zip("abcdefgh", [a, *examples, gain, *results])))
    design.check(fig)
    for ending in ("png", "pdf"):
        fig.savefig(HERE / "outputs" / f"figure_smoothness.{ending}", facecolor="white")


if __name__ == "__main__":
    main()
