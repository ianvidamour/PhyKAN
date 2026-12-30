"""CartPole design layer on top of figkit: which colour, marker and line each setup gets.

Colour follows the PhyKAN paper (arXiv:2606.23742): teal = PhyKAN in simulation, black =
multilayer perceptron (here SiLU). Orange (and ochre/brown) is left out: in the paper it
means PhyKAN on hardware, and nothing here ran on hardware.
Within a family, the second variant is told apart by marker, open fill and dashed line;
the second SiLU variant is also drawn in grey.
"""
from figkit import schematic, style
from figkit.palettes import COLORS, PALETTES

PHYKAN = COLORS["teal"]
SILU = COLORS["blue_black"]
SILU_2 = COLORS["medium_gray"]
# One colour per type of unit, where all types are drawn in the same panel (figure_final_performance): the kit's
# palette teal_ochre_plum. Its plum is too close to the blue-black to tell ReLU from SiLU at a glance, so ReLU has a
# clearer plum. The four were tested together for normal vision and the three common kinds of colour blindness.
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


# The setups compared, by label (cartpole/setups.py).
# PhyKAN teal, the corner filter filled and solid, the Q filter open and dashed; the three SiLU setups told apart
# by marker, fill and line (black, grey, black dotted). name: how a label above the plot calls the setup.
BUDGET = {
    "PhyKAN fixed 19": dict(label="PhyKAN 19, corner filter", name="PhyKAN (corner filter)", color=PHYKAN,
                            marker="o", ls="-", filled=True),
    "PhyKAN Q fixed 19": dict(label="PhyKAN 19, Q filter", name="PhyKAN (Q filter)", color=PHYKAN,
                              marker="o", ls="--", filled=False),
    "SiLU none 19": dict(label="SiLU 19, none", name="SiLU none", color=SILU, marker="s", ls="-", filled=True),
    "SiLU fixed 19": dict(label="SiLU 19, fixed scale 1", name="SiLU fixed 1", color=SILU_2, marker="D", ls="--",
                          filled=False),
    "SiLU BN 23": dict(label="SiLU 23, batch norm. from 1", name="SiLU BN", color=SILU, marker="^", ls=":",
                       filled=False),
    # ReLU is drawn in its own figure (PhyKAN against ReLU), with the same look as the matching SiLU setup:
    # black is the multilayer perceptron, as in the paper.
    "ReLU none 19": dict(label="ReLU 19, none", name="ReLU none", color=SILU, marker="s", ls="-", filled=True),
    "ReLU fixed 19": dict(label="ReLU 19, fixed scale 1", name="ReLU fixed 1", color=SILU_2, marker="D", ls="--",
                          filled=False),
    "ReLU BN 23": dict(label="ReLU 23, batch norm. from 1", name="ReLU BN", color=SILU, marker="^", ls=":",
                       filled=False),
}
# The smaller networks of the size study look like their larger counterparts; only the parameter count differs.
SMALLER = {"PhyKAN fixed 16": ("PhyKAN fixed 19", "PhyKAN 16, corner filter"),
           "PhyKAN Q fixed 16": ("PhyKAN Q fixed 19", "PhyKAN 16, Q filter"),
           "SiLU none 13": ("SiLU none 19", "SiLU 13, none"),
           "SiLU fixed 13": ("SiLU fixed 19", "SiLU 13, fixed scale 1"),
           "SiLU BN 15": ("SiLU BN 23", "SiLU 15, batch norm. from 1")}
BUDGET.update({small: {**BUDGET[large], "label": label} for small, (large, label) in SMALLER.items()})

# x offsets (k steps), so that the error bars stand apart; the reference PhyKAN of a figure is drawn at 0 and the
# other PhyKAN at -10 (budget_figure.draw)
SHIFT_K = {"SiLU none 19": -5, "SiLU fixed 19": 5, "SiLU BN 23": 10,
           "ReLU none 19": -5, "ReLU fixed 19": 5, "ReLU BN 23": 10}
SHIFT_K.update({small: SHIFT_K[large] for small, (large, _) in SMALLER.items() if large in SHIFT_K})


def budget_kw(name):
    s = BUDGET[name]
    return dict(color=s["color"], marker=s["marker"], ls=s["ls"], mfc=s["color"] if s["filled"] else "white",
                mec=s["color"], **LINE_KW)


def better_than(rows, p_key):
    """{budget in k: [(setup, corrected p), ...]} where the reference has significantly more no-drop networks.
    rows: the comparisons of an analysis (budget, other, nodrop = [reference, other], and the corrected p under
    p_key)."""
    found = {}
    for row in rows:
        budget_k = row["budget"] // 1000
        found.setdefault(budget_k, [])
        if row[p_key] < 0.05 and row["nodrop"][0] > row["nodrop"][1]:
            found[budget_k].append((row["other"], row[p_key]))
    return found


def setups_text(names):
    """"SiLU none", "SiLU none and fixed 1" or "all three SiLU" (names: all SiLU or all ReLU)."""
    names = [BUDGET[n]["name"] for n in names]
    family = names[0].split()[0]
    if len(names) == 3:
        return f"all three {family}"
    return " and ".join([names[0]] + [n.replace(family + " ", "") for n in names[1:]])


def budgets_text(marked, budgets):
    """The budgets in marked, neighbours on the budget axis joined: "50k–100k and 200k–350k" or "every budget"."""
    if marked == budgets:
        return "every budget"
    runs = []
    for b in budgets:
        if b in marked:
            if runs and budgets.index(b) == budgets.index(runs[-1][-1]) + 1:
                runs[-1].append(b)
            else:
                runs.append([b])
    parts = [f"{r[0]}k" if len(r) == 1 else f"{r[0]}k\u2013{r[-1]}k" for r in runs]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def runs_only(chosen, budgets):
    """The budgets of chosen that have a neighbouring budget in chosen: a single budget on its own is left out."""
    near = lambda b: {budgets[i] for i in (budgets.index(b) - 1, budgets.index(b) + 1) if 0 <= i < len(budgets)}
    return [b for b in chosen if near(b) & set(chosen)]


def label_budgets(ax, marked, budgets, text, reference_y):
    """A label above the plot, joined by lines to the reference's points at the marked budgets."""
    line = dict(color=schematic.MUTED, lw=0.6)
    gap = 0.035 * (ax.get_ylim()[1] - ax.get_ylim()[0])      # the line stops just above the point's marker
    ax.plot([marked[0], marked[-1]], [101.5, 101.5], **line)
    for b in marked:
        ax.plot([b, b], [reference_y[b] + gap, 101.5], **line)
    # centred over its budgets; a label that reaches the last (or first) budget ends at the plot's edge instead
    x, ha = (marked[0] + marked[-1]) / 2, "center"
    if marked[-1] == budgets[-1] and len(marked) < len(budgets):
        x, ha = ax.get_xlim()[1], "right"
    elif marked[0] == budgets[0] and len(marked) < len(budgets):
        x, ha = ax.get_xlim()[0], "left"
    ax.text(x, 102.3, text, ha=ha, va="bottom", fontsize=style.SCHEMATIC_STYLE["box_text_size"])


def mark_better(ax, rows, p_key, reference, reference_y, others):
    """Marks the budgets where the reference is significantly better than every setup in others (reference_y:
    {budget_k: y}), only together with a neighbouring budget: a single budget on its own is not taken as evidence.
    Returns the marked budgets."""
    found = better_than(rows, p_key)
    budgets = sorted(found)
    marked = runs_only([b for b in budgets if sorted(x for x, _ in found[b]) == sorted(others)], budgets)
    if marked:
        worst = max(p for b in marked for _, p in found[b])
        label_budgets(ax, marked, budgets, f"{BUDGET[reference]['name']} better than {setups_text(others)}\n"
                      f"at {budgets_text(marked, budgets)} " + ("(p < 0.01)" if worst < 0.01 else "(p < 0.05)"),
                      reference_y)
    return marked


def mark_match(ax, rows, p_key, reference, reference_y, other):
    """Marks the budgets where the reference and other do not differ significantly, only together with a
    neighbouring budget. Returns the marked budgets."""
    budgets = sorted({r["budget"] // 1000 for r in rows})
    marked = runs_only([r["budget"] // 1000 for r in rows if r["other"] == other and r[p_key] >= 0.05], budgets)
    if marked:
        label_budgets(ax, marked, budgets, f"No significant difference:\n{BUDGET[reference]['name']} and "
                      f"{BUDGET[other]['name']}", reference_y)
    return marked
