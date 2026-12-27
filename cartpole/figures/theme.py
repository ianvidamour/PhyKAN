"""CartPole design layer on top of figkit: which colour, marker and line each setup gets.

Colour follows the PhyKAN paper (arXiv:2606.23742): teal = PhyKAN in simulation, black =
multilayer perceptron (here SiLU). Orange (and ochre/brown) is left out: in the paper it
means PhyKAN on hardware, and nothing here ran on hardware.
Within a family, the second variant is told apart by marker, open fill and dashed line;
the second SiLU variant is also drawn in grey.
"""
from figkit import schematic, style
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


# The setups compared, by label (cartpole/setups.py).
# PhyKAN teal; the three SiLU setups told apart by marker, fill and line (black, grey, black dotted).
BUDGET = {
    "PhyKAN fixed": dict(label="PhyKAN 19, fixed rule (0.197)", color=PHYKAN, marker="o", ls="-", filled=True),
    "SiLU none": dict(label="SiLU 19, none", color=SILU, marker="s", ls="-", filled=True),
    "SiLU fixed 1": dict(label="SiLU 19, fixed scale 1", color=SILU_2, marker="D", ls="--", filled=False),
    "SiLU BN": dict(label="SiLU 23, batch norm. from 1", color=SILU, marker="^", ls=":", filled=False),
    # ReLU is drawn in its own figure (PhyKAN against ReLU), with the same look as the matching SiLU setup:
    # black is the multilayer perceptron, as in the paper.
    "ReLU none": dict(label="ReLU 19, none", color=SILU, marker="s", ls="-", filled=True),
    "ReLU fixed 1": dict(label="ReLU 19, fixed scale 1", color=SILU_2, marker="D", ls="--", filled=False),
    "ReLU BN": dict(label="ReLU 23, batch norm. from 1", color=SILU, marker="^", ls=":", filled=False),
}

SHIFT_K = {"PhyKAN fixed": 0, "SiLU none": -5, "SiLU fixed 1": 5, "SiLU BN": 10,
           "ReLU none": -5, "ReLU fixed 1": 5, "ReLU BN": 10}   # x offsets (k steps): error bars apart


def budget_kw(name):
    s = BUDGET[name]
    return dict(color=s["color"], marker=s["marker"], ls=s["ls"], mfc=s["color"] if s["filled"] else "white",
                mec=s["color"], **LINE_KW)


def better_label(names, worst_p):
    """Text above a budget where PhyKAN is significantly better than the setups in names, all SiLU or all ReLU
    (worst_p: the largest of their corrected p-values). A p just below 0.05 is never shown rounded to 0.05."""
    family = names[0].split()[0]                # "SiLU" or "ReLU"
    if len(names) == 3:
        which = f"all three {family}"
    elif len(names) == 1:
        which = names[0]
    else:
        which = names[0] + " and\n" + names[1].replace(family + " ", "")
    if worst_p < 0.01:
        p = "p < 0.01"
    elif f"{worst_p:.1g}" == "0.05":
        p = f"p = {worst_p:.4g}"
    else:
        p = f"p = {worst_p:.1g}"
    return f"PhyKAN better than\n{which} ({p})"


def better_than(rows, p_key):
    """{budget in k: [(SiLU setup, corrected p), ...]} where PhyKAN has significantly more no-drop networks.
    rows: the comparisons of an analysis (budget, other, nodrop = [PhyKAN, other], and the corrected p under p_key)."""
    found = {}
    for row in rows:
        budget_k = row["budget"] // 1000
        found.setdefault(budget_k, [])
        if row[p_key] < 0.05 and row["nodrop"][0] > row["nodrop"][1]:
            found[budget_k].append((row["other"], row[p_key]))
    return found


def mark_better(ax, rows, p_key, phykan_y, dx=0, ha="center", narrow=False):
    """Above each budget where PhyKAN is significantly better, a label joined to its point (phykan_y: {budget_k: y}).
    Neighbouring budgets with the same setups in the label share it: it is written once, above a line joined to
    their points, with the largest of their p-values. narrow: in a two-line label of one budget the p-value goes on
    its own line, so that labels of neighbouring budgets fit side by side."""
    found = better_than(rows, p_key)
    groups = []                                 # [budgets, setups, their p-values], neighbours with the same setups together
    for b in sorted(found):
        setups = [s for s, _ in found[b]]
        ps = [p for _, p in found[b]]
        if groups and setups and groups[-1][1] == setups:
            groups[-1][0].append(b)
            groups[-1][2].extend(ps)
        else:
            groups.append([[b], setups, ps])
    groups = [g for g in groups if g[1]]
    size = style.SCHEMATIC_STYLE["box_text_size"]
    line = dict(color=schematic.MUTED, lw=0.6)
    if len(groups) == 1 and len(groups[0][0]) == len(found) and len(found) > 1:
        budgets, setups, ps = groups[0]
        same = better_label(setups, max(ps)).split(" (")[0].replace("\n", " ")
        p = "p < 0.01" if max(ps) < 0.01 else f"p = {max(ps):.2g}"
        ax.plot([budgets[0], budgets[-1]], [101.5, 101.5], **line)
        for b in budgets:
            ax.plot([b, b], [phykan_y[b] + 0.9, 101.5], **line)
        ax.text((budgets[0] + budgets[-1]) / 2, 102.3, f"{same} at every budget ({p})", ha="center", va="bottom",
                fontsize=size)
        return
    leftmost = min(found)
    for budgets, setups, ps in groups:
        text = better_label(setups, max(ps))
        if narrow and len(budgets) == 1 and budgets[0] != min(phykan_y) and text.count("\n") == 1:
            text = text.replace(" (p", "\n(p")       # at most three lines, so the label stays below the title
        if len(budgets) > 1:
            ax.plot([budgets[0], budgets[-1]], [101.5, 101.5], **line)
            for b in budgets:
                ax.plot([b, b], [phykan_y[b] + 0.9, 101.5], **line)
            ax.text((budgets[0] + budgets[-1]) / 2, 102.0, text, ha="center", va="bottom", fontsize=size)
        elif budgets[0] == leftmost == min(phykan_y) and ha == "center":
            # a label at the first budget starts at its line, so it does not run over the y-axis; the line stays vertical
            b = budgets[0]
            ax.plot([b, b], [phykan_y[b] + 0.9, 102.3], **line)
            ax.text(b - 1.5, 102.3, text, ha="left", va="bottom", fontsize=size)
        else:
            b = budgets[0]
            ax.annotate(text, xy=(b, phykan_y[b] + 0.9), xytext=(b + dx, 101.5), ha=ha,
                        va="bottom", fontsize=size, arrowprops=dict(arrowstyle="-", **line))
