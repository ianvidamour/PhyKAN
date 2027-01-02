"""The fans pilot. What each network misses of the vibration: before the resonances drift, right after the drift, and
after it has learned again from 50 to 400 new readings. Symbols: median over the 20 test sets, each set the mean of its
three starts. Bands and bars: the middle half of the sets. a, damping 2%. b, damping 1%. Plotter only: the numbers come
from extracted_data/share_missed.tsv.

Press Run, or: python fans/pilot/figure_pilot/make_figure.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]
# the design of the Fourier figures, and figkit
sys.path[:0] = [str(REPOSITORY / "fourier" / "figures"), str(REPOSITORY / "common" / "figkit")]
from figkit import layout, legos, plotting, style  # noqa: E402

import phykan_design as design  # noqa: E402

CONFIG = design.load_config(HERE)
# How each network is drawn, as in the Fourier figures: teal PhyKAN, taupe additive network, slate standard networks
# with open symbols (the SiLU dashed, with squares), and grey for a table, which is no network.
# network, number of parameters: its look
LOOK = {("PhyKAN", "109"): dict(label="PhyKAN", color=design.TEAL, marker="o"),
        ("Additive sigmoid", "109"): dict(label="Additive sigmoid", color=design.TAUPE, marker="o"),
        ("Standard sigmoid", "105"): dict(label="Standard sigmoid", color=design.SLATE, marker="o", mfc="white"),
        ("Standard SiLU", "105"): dict(label="Standard SiLU", color=design.SLATE, marker="s", mfc="white",
                                       ls=(0, (3, 1.5))),
        ("Table", "109"): dict(label="Table of the same size", color=design.MUTED, marker="D")}
FORMULA = ("Known formula", "")
# where each moment of a test stands on the horizontal axis
PLACE = {"before": 0, "0": 1.4, "50": 2.4, "100": 3.4, "200": 4.4, "400": 5.4}
AFTER = ("0", "50", "100", "200", "400")
LOWEST, HIGHEST = 0.01, 100                     # percent


def read():
    """{damping: {(network, parameters): {moment: percent missed on each test set, mean of its starts}}}"""
    starts = {}
    with open(HERE / "extracted_data" / "share_missed.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = (row["damping_percent"], (row["network"], row["parameters"]), row["readings_after_drift"],
                   row["test_set"])
            starts.setdefault(key, []).append(100 * float(row["share_missed"]))
    found = {}
    for (damping, network, moment, _), values in starts.items():
        found.setdefault(damping, {}).setdefault(network, {}).setdefault(moment, []).append(np.mean(values))
    return found


def panel(ax, networks, title, first):
    for network, look in LOOK.items():
        moments = networks[network]
        color, face = look["color"], look.get("mfc", look["color"])
        # after the drift: a line through the numbers of new readings
        present = [moment for moment in AFTER if moment in moments]
        bands = [plotting.median_band(moments[moment]) for moment in present]
        plotting.draw_band(ax, [PLACE[moment] for moment in present], [band[0] for band in bands],
                           [band[1] for band in bands], [band[2] for band in bands], color=color,
                           label=look["label"], marker=look["marker"])
        ax.lines[-1].set(markerfacecolor=face, ls=look.get("ls", "-"))
        # before the drift: one symbol, with the middle half of the sets as a bar
        middle, low, high = plotting.median_band(moments["before"])
        ax.errorbar([PLACE["before"]], [middle], yerr=[[middle - low], [high - middle]], color=color,
                    marker=look["marker"], markerfacecolor=face, capsize=design.CAP_SIZE, ls="none",
                    elinewidth=style.PLOT_STYLE["band_lw"] / 2, **design.MARKER, zorder=3)
    formula = networks[FORMULA]
    present = [moment for moment in AFTER if moment in formula]
    ax.plot([PLACE[moment] for moment in present],
            [max(float(np.median(formula[moment])), LOWEST) for moment in present], **design.REFERENCE, zorder=4)
    ax.axvline((PLACE["before"] + PLACE["0"]) / 2, color=design.GREY, lw=style.PLOT_STYLE["reference_lw"], zorder=0)
    ax.set(yscale="log", ylim=(LOWEST, HIGHEST), xlim=(-0.5, 5.9), xlabel="New readings after the drift",
           ylabel="Vibration missed (%)" if first else "")
    ax.set_xticks(list(PLACE.values()), ["before", "0", "50", "100", "200", "400"])
    ax.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.set_title(title, pad=4, weight="semibold")
    design.tidy(ax)


def key(fig):
    """One key for both panels, in a row above them."""
    entries = {}
    for look in LOOK.values():
        entries[look["label"]] = Line2D([], [], lw=style.PLOT_STYLE["band_lw"], color=look["color"],
                                        marker=look["marker"], markerfacecolor=look.get("mfc", look["color"]),
                                        ls=look.get("ls", "-"), **design.MARKER)
    entries["Known formula"] = Line2D([], [], **design.REFERENCE)
    fig.legend(entries.values(), entries.keys(), **dict(style.LEGEND, loc="upper center", ncol=len(entries),
                                                        columnspacing=1.2, bbox_to_anchor=(0.5, 1.0)))


def main():
    style.apply_matplotlib_style()
    found = read()
    lay = dict(CONFIG["layout"], row_heights_in=[legos.LANDSCAPE_H_IN],
               row_heights_in_reason="one landscape panel of the kit")
    fig = layout.new_figure({**CONFIG, "layout": lay})
    cells = layout.grid(fig, lay)
    left, right = fig.add_subplot(cells[0, 0]), fig.add_subplot(cells[0, 1])
    panel(left, found["2"], "Damping 2%", True)
    panel(right, found["1"], "Damping 1%", False)
    key(fig)
    layout.place_panel_letters(fig, {"a": left, "b": right})
    design.check(fig, rows=lay)
    for ending in ("png", "pdf"):
        fig.savefig(HERE / "outputs" / f"{HERE.name}.{ending}", facecolor="white")


if __name__ == "__main__":
    main()
