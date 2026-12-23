#!/usr/bin/env python3
"""Repeats pooled, in the style of figure_budget: (a) the process, (b) no-drop networks per training budget
(450 networks per repeat and point), with the budgets where PhyKAN fixed is significantly better marked.

    python cartpole/figures/figure_pooled/make_figure.py                          3 repeats, SiLU: figure_pooled
    python cartpole/figures/figure_pooled/make_figure.py --repeats 6              figure_pooled_6
    python cartpole/figures/figure_pooled/make_figure.py --repeats 6 --group relu figure_pooled_6_relu

Reads the pooled analysis (cartpole/analysis/pooled.py) and recomputes every p-value as a check."""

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
sys.path.insert(0, str(_REPO_ROOT.parent))    # the project, for common.stats
# ---------------------------------------------------------------------

import json  # noqa: E402

import numpy as np  # noqa: E402
from figkit import config, layout, modload, style  # noqa: E402

from cartpole.analysis.pooled import GROUPS, REFERENCE, compare, load_repeats, output_file  # noqa: E402
from common.selection import BUDGETS  # noqa: E402
from common.stats import wilson  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
budget_figure = modload.load_module("figure_budget", _REPO_ROOT / "figures" / "figure_budget" / "make_figure.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()
SHIFT_K = budget_figure.SHIFT_K


NAME = {"silu": "SiLU", "relu": "ReLU"}


def steps(count, group="silu"):
    """The boxes of panel a for count repeats."""
    name = NAME[group]
    return [
        ("Setups, budgets", f"PhyKAN 19, fixed rule\n{name}: none, fixed 1,\nbatch normalisation\n\n"
                            f"{len(BUDGETS)} training budgets,\n{BUDGETS[0] // 1000}k to {BUDGETS[-1] // 1000}k steps"),
        ("1. Pick learning rate", "6 rates, 25 new\nnetworks per rate,\ntrained for the budget\n\ntest: 100 starts × 50 s\n"
                                  "most networks with\nno drop wins; tie:\nmean $0.9^{\\,d}$, d = drops"),
        ("2. Train new networks", "450 new networks\nat the chosen rate,\nsame budget\n\nnone of them\nused in step 1"),
        ("3. Test them", f"100 starts,\n100 s each\n\nno drop = the pole\nnever falls\n\n"
                         f"steps 1-3 run {count} times\n({count} repeats, new seeds)"),
        ("4. Compare", f"PhyKAN fixed against\neach {name} setup,\nat every budget,\n{count} repeats pooled\n\n"
                       "Fisher's exact test\nper repeat, combined\n(exact CMH), Holm\nwithin each budget"),
    ]


def result(ax, d, group="silu"):
    """Panel b: pooled no-drop networks with 95% Wilson bars; labels where PhyKAN is significantly better."""
    budgets = np.array([b // 1000 for b in BUDGETS])
    n, count = d["networks"], len(d["repeats"])
    for s in [REFERENCE] + GROUPS[group]:
        k = np.array(d["nodrop"][s])
        lo, hi = wilson(k, n)
        ax.errorbar(budgets + SHIFT_K[s], 100 * k / n, yerr=[100 * (k / n - lo), 100 * (hi - k / n)],
                    label=theme.BUDGET[s]["label"], capsize=0, elinewidth=0.8, zorder=3 if s == REFERENCE else 2,
                    **theme.budget_kw(s))
    rows = compare(load_repeats(count, group), GROUPS[group])
    assert np.allclose([r["cmh_holm"] for r in rows], [c["cmh_holm"] for c in d["comparisons"]]), \
        "figure and analysis disagree"
    phykan_y = {b: 100 * k / n for b, k in zip(budgets, d["nodrop"][REFERENCE])}
    theme.mark_better(ax, rows, "cmh_holm", phykan_y, narrow=True)
    ax.set_xticks(budgets); ax.set_xticklabels([f"{b}k" for b in budgets]); ax.set_xlim(35, budgets[-1] + 20)
    ax.set_xlabel("Training budget (steps)")
    lowest = min(100 * min(d["nodrop"][s]) / n for s in [REFERENCE] + GROUPS[group])
    if lowest >= 79:                            # the SiLU figures (lowest point 79.9%)
        ax.set_ylim(78, 104); ax.set_yticks(range(80, 101, 5))
    else:                                       # room for every point, ticks every 10
        bottom = 10 * int((lowest - 3) // 10)
        ax.set_ylim(bottom - 2, 112); ax.set_yticks(range(bottom, 101, 10))   # room above for the labels
    ax.set_ylabel("Networks with no drop (%)")
    ax.set_title(f"No-drop networks per training budget: {count} repeats pooled, {n} networks per point "
                 "(bars: 95% interval)")
    theme.tidy(ax)
    ax.legend(**{**style.LEGEND, "loc": "lower right"})


def main(count=3, group="silu"):
    d = json.loads(output_file(count, group).read_text())
    assert d["repeats"] == list(range(1, count + 1))
    fig = layout.new_figure(CONFIG)
    gs = layout.grid(fig, CONFIG["layout"])
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    budget_figure.process(ax_a, steps(count, group), NAME[group])
    result(ax_b, d, group)
    layout.place_panel_letters(fig, {"a": ax_a, "b": ax_b})
    layout.check_label_gutters(fig)
    for ext in ("pdf", "png"):
        name = "figure_pooled" if count == 3 else f"figure_pooled_{count}"
        if group != "silu":
            name += f"_{group}"
        name += f".{ext}"
        fig.savefig(FIGURE_DIR / "outputs" / name, facecolor="white")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--group", choices=sorted(GROUPS), default="silu")
    args = ap.parse_args()
    main(args.repeats, args.group)
