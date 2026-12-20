#!/usr/bin/env python3
"""Three repeats pooled, in the style of figure_budget: (a) the process, (b) no-drop networks per training budget,
1350 networks per point (450 per repeat), with the budgets where PhyKAN fixed is significantly better marked.
Reads results/budget/pooled.json (cartpole/analysis/pooled.py) and recomputes every p-value as a check."""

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
from figkit import config, layout, modload, schematic, style  # noqa: E402

from common.stats import cmh_exact, holm_within, wilson  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
budget_figure = modload.load_module("figure_budget", _REPO_ROOT / "figures" / "figure_budget" / "make_figure.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()
S = style.SCHEMATIC_STYLE

REFERENCE, OTHERS = "PhyKAN fixed", ["SiLU none", "SiLU fixed 1", "SiLU BN"]
SHIFT_K = budget_figure.SHIFT_K

budget_figure.STEPS = [
    ("Setups, budgets", "PhyKAN 19, fixed rule\nSiLU: none, fixed 1,\nbatch normalisation\n\n6 training budgets,\n50k to 300k steps"),
    ("1. Pick learning rate", "6 rates, 25 new\nnetworks per rate,\ntrained for the budget\n\ntest: 100 starts × 50 s\nscore $P^{\\,d}$, d = drops\n(penalty P = 0.9)\nhighest mean wins"),
    ("2. Train new networks", "450 new networks\nat the chosen rate,\nsame budget\n\nnone of them\nused in step 1"),
    ("3. Test them", "100 starts,\n100 s each\n\nno drop = the pole\nnever falls\n\nsteps 1-3 run 3 times\n(3 repeats, new seeds)"),
    ("4. Compare", "PhyKAN fixed against\neach SiLU setup,\nat every budget,\n3 repeats pooled\n\nFisher's exact test\nper repeat, combined\n(exact CMH), Holm\nwithin each budget"),
]


def result(ax, d):
    """Panel b: pooled no-drop networks, % of 1350, 95% Wilson bars; labels where PhyKAN is significantly better."""
    budgets = sorted({c["budget"] // 1000 for c in d["comparisons"]})
    n, each, repeats = d["networks"], d["networks"] // len(d["repeats"]), len(d["repeats"])
    nodrop = {s: np.array(d["nodrop"][s]) for s in [REFERENCE] + OTHERS}
    for s, k in nodrop.items():
        lo, hi = wilson(k, n)
        ax.errorbar(np.array(budgets) + SHIFT_K[s], 100 * k / n, yerr=[100 * (k / n - lo), 100 * (hi - k / n)],
                    label=theme.BUDGET[s]["label"], capsize=0, elinewidth=0.8, zorder=3 if s == REFERENCE else 2,
                    **theme.budget_kw(s))
    tests = [(b, s, cmh_exact(d["per_repeat"][REFERENCE][i], d["per_repeat"][s][i], [each] * repeats))
             for i, b in enumerate(budgets) for s in OTHERS]
    adjusted = holm_within([p for *_, p in tests], [b for b, *_ in tests])
    assert np.allclose([c["cmh_holm"] for c in d["comparisons"]], adjusted), "figure and analysis disagree"
    for i, b in enumerate(budgets):
        better = [(s, p) for (bb, s, _), p in zip(tests, adjusted)
                  if bb == b and p < 0.05 and nodrop[REFERENCE][i] > nodrop[s][i]]
        if better:
            names = [s for s, _ in better]
            which = ("all three SiLU" if len(names) == 3 else names[0] if len(names) == 1
                     else f"{names[0]} and\n{names[1].replace('SiLU ', '')}")
            worst = max(p for _, p in better)
            shown = f"{worst:.1g}" if f"{worst:.1g}" != "0.05" else f"{worst:.4g}"   # never show 0.05 for p < 0.05
            p = "p < 0.01" if worst < 0.01 else f"p = {shown}"
            ax.annotate(f"PhyKAN better than\n{which} ({p})", xy=(b, 100 * nodrop[REFERENCE][i] / n + 0.9),
                        xytext=(b, 101.5), ha="center", va="bottom", fontsize=S["box_text_size"],
                        arrowprops=dict(arrowstyle="-", color=schematic.MUTED, lw=0.6))
    ax.set_xticks(budgets); ax.set_xticklabels([f"{b}k" for b in budgets]); ax.set_xlim(35, 320)
    ax.set_xlabel("Training budget (steps)")
    ax.set_ylim(78, 104); ax.set_yticks(range(80, 101, 5)); ax.set_ylabel("Networks with no drop (%)")
    ax.set_title(f"No-drop networks per training budget: {repeats} repeats pooled, {n} networks per point "
                 "(bars: 95% interval)")
    theme.tidy(ax)
    ax.legend(**{**style.LEGEND, "loc": "lower right"})


def main(count=3):
    name = "pooled.json" if count == 3 else f"pooled_{count}.json"
    d = json.loads((_REPO_ROOT / "results" / "budget" / name).read_text())
    assert d["repeats"] == list(range(1, count + 1))
    budget_figure.STEPS[3] = (budget_figure.STEPS[3][0],
                              budget_figure.STEPS[3][1].replace("3 times\n(3 repeats", f"{count} times\n({count} repeats"))
    budget_figure.STEPS[4] = (budget_figure.STEPS[4][0], budget_figure.STEPS[4][1].replace("3 repeats", f"{count} repeats"))
    fig = layout.new_figure(CONFIG)
    gs = layout.grid(fig, CONFIG["layout"])
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    budget_figure.process(ax_a)
    result(ax_b, d)
    layout.place_panel_letters(fig, {"a": ax_a, "b": ax_b})
    layout.check_label_gutters(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / (f"figure_pooled.{ext}" if count == 3 else f"figure_pooled_{count}.{ext}"),
                    facecolor="white")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    main(ap.parse_args().repeats)
