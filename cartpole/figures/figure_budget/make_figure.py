#!/usr/bin/env python3
"""The method: (a) the process, (b) no-drop networks per training budget (450 new networks per point)."""

from __future__ import annotations

# ---- FigKit no-install import header. Keep before figkit imports. ----
import sys
from pathlib import Path

FIGURE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = FIGURE_DIR.parents[1]            # cartpole/ (theme.py etc. are in cartpole/figures)
_FIGKIT = _REPO_ROOT.parent / "common" / "figkit"
if not (_FIGKIT / "figkit").is_dir():
    raise RuntimeError(f"Could not find FigKit in common/figkit from {__file__}")
sys.path.insert(0, str(_FIGKIT))
sys.path.insert(0, str(_REPO_ROOT.parent))    # the project, for common.stats
# ---------------------------------------------------------------------

import json  # noqa: E402

import numpy as np  # noqa: E402
from figkit import config, layout, modload, schematic, style, tables  # noqa: E402

from cartpole.analysis import budget450  # noqa: E402
from common.selection import BUDGETS  # noqa: E402
from common.stats import wilson  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()

NETWORKS = 450
REFERENCE, OTHERS = "PhyKAN fixed", ["SiLU none", "SiLU fixed 1", "SiLU BN"]
SHIFT_K = {"PhyKAN fixed": 0, "SiLU none": -5, "SiLU fixed 1": 5, "SiLU BN": 10,
           "ReLU none": -5, "ReLU fixed 1": 5, "ReLU BN": 10}   # x offsets (k steps): bars apart
S = style.SCHEMATIC_STYLE

STEPS = [  # (title, body) of each box of panel a, left to right
    ("Setups, budgets", "PhyKAN 19, fixed rule\nSiLU: none, fixed 1,\nbatch normalisation\n\n"
                        f"{len(BUDGETS)} training budgets,\n{BUDGETS[0] // 1000}k to {BUDGETS[-1] // 1000}k steps"),
    ("1. Pick learning rate", "6 rates, 25 new\nnetworks per rate,\ntrained for the budget\n\ntest: 100 starts × 50 s\nmost networks with\nno drop wins; tie:\nmean $0.9^{\\,d}$, d = drops"),
    ("2. Train new networks", "450 new networks\nat the chosen rate,\nsame budget\n\nnone of them\nused in step 1"),
    ("3. Test them", "the same 100 starts\nfor every network,\n100 s each\n\nno drop = the pole\nnever falls"),
    ("4. Compare", "PhyKAN fixed against\neach SiLU setup,\nat every budget\n\nno-drop counts:\nFisher's exact test,\nHolm over 3\nwithin each budget"),
]


def process(ax, steps=STEPS, family="SiLU"):
    """Panel a: what is compared, then the steps as boxes joined by arrows."""
    ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
    schematic.text(ax, 0, 28.4, f"Comparison of PhyKAN and {family} networks at each training budget,\n"
                   "each trained with the learning rate chosen for it at that budget", S["title_size"], weight="bold",
                   ha="left", va="center")
    schematic.text(ax, 0, 24.6, "Every network is trained from scratch with its own seeds. The steps run separately for "
                   "each setup and each budget.", S["legend_text_size"], ha="left", color=schematic.MUTED)
    n, gap = len(steps), 2.6
    w = (100 - (n - 1) * gap) / n
    for i, (title, body) in enumerate(steps):
        x = i * (w + gap)
        schematic.box(ax, x, 0.6, w, 21.4, fill=theme.COLORS["warm_ivory"] if i in (1, 2) else schematic.WHITE)
        schematic.text(ax, x + w / 2, 19.6, title, S["box_title_size"], weight="bold")
        schematic.text(ax, x + w / 2, 9.6, body, S["box_text_size"])
        if i < n - 1:
            schematic.arrow(ax, x + w + 0.4, x + w + gap - 0.4, 11.3, color=schematic.INK)


def read():
    """{setup: {budget_k: drops per network}} from the extracted table, with the chosen rates."""
    drops, rates = {}, {}
    for r in tables.read_rows(FIGURE_DIR / "extracted_data" / "final_networks.tsv"):
        drops.setdefault(r["setup"], {}).setdefault(int(r["budget_k"]), []).append(int(r["drops"]))
        rates.setdefault(r["setup"], {})[int(r["budget_k"])] = float(r["rate"])
    return drops, rates


def result(ax, drops):
    """Panel b: networks with no drop, % of 450, with 95% Wilson intervals; labels where PhyKAN is significantly ahead."""
    budgets = sorted(drops[REFERENCE])
    nodrop = {s: np.array([sum(d == 0 for d in drops[s][b]) for b in budgets]) for s in [REFERENCE] + OTHERS}
    for s, k in nodrop.items():
        assert all(len(drops[s][b]) == NETWORKS for b in budgets)
        lo, hi = wilson(k, NETWORKS)
        x = np.array(budgets) + SHIFT_K[s]
        ax.errorbar(x, 100 * k / NETWORKS, yerr=[100 * (k / NETWORKS - lo), 100 * (hi - k / NETWORKS)],
                    label=theme.BUDGET[s]["label"], capsize=0, elinewidth=0.8, zorder=3 if s == REFERENCE else 2,
                    **theme.budget_kw(s))
    rows = budget450.fisher_comparisons({s: list(nodrop[s]) for s in nodrop})
    stored = json.loads((_REPO_ROOT / "results" / "budget" / "analysis" / "silu_repeat1.json").read_text())
    assert [r["fisher_holm"] for r in rows] == [c["fisher_holm"] for c in stored["comparisons"]], \
        "figure and analysis disagree"
    phykan_y = {b: 100 * k / NETWORKS for b, k in zip(budgets, nodrop[REFERENCE])}
    theme.mark_better(ax, rows, "fisher_holm", phykan_y, narrow=True)
    ax.set_xticks(budgets); ax.set_xticklabels([f"{b}k" for b in budgets]); ax.set_xlim(35, budgets[-1] + 20)
    ax.set_xlabel("Training budget (steps)")
    ax.set_ylim(78, 104); ax.set_yticks(range(80, 101, 5)); ax.set_ylabel("Networks with no drop (%)")
    ax.set_title("No-drop networks per training budget: 450 new networks per point, each tested from 100 starts "
                 "for 100 s (bars: 95% interval)")
    theme.tidy(ax)
    ax.legend(**{**style.LEGEND, "loc": "lower right"})
    return nodrop


def main():
    drops, _ = read()
    fig = layout.new_figure(CONFIG)
    gs = layout.grid(fig, CONFIG["layout"])
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    process(ax_a)
    result(ax_b, drops)
    layout.place_panel_letters(fig, {"a": ax_a, "b": ax_b})
    layout.check_label_gutters(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"figure_budget.{ext}", facecolor="white")


if __name__ == "__main__":
    main()
