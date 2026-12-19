#!/usr/bin/env python3
"""All repeats pooled: no-drop networks per budget for the four setups, from results/budget/pooled.json.
Large markers: pooled percentage with 95% Wilson bars; small dots: each repeat on its own. Above each budget, the
number of SiLU setups PhyKAN fixed is significantly ahead of (exact CMH test, Holm over 3 within the budget)."""
import json
import sys
from pathlib import Path

FIGURE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = FIGURE_DIR.parents[1]
sys.path.insert(0, str(_REPO_ROOT.parent / "common" / "figkit"))
sys.path.insert(0, str(_REPO_ROOT.parent))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from figkit import modload, style  # noqa: E402

from common.stats import cmh_exact, holm_within, wilson  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
style.apply_matplotlib_style()
SETUPS = ["PhyKAN fixed", "SiLU none", "SiLU fixed 1", "SiLU BN"]
SHIFT = dict(zip(SETUPS, [-4.5, -1.5, 1.5, 4.5]))


def main():
    d = json.loads((_REPO_ROOT / "results" / "budget" / "pooled.json").read_text())
    budgets = np.array(sorted({c["budget"] // 1000 for c in d["comparisons"]}))
    n, each = d["networks"], d["networks"] // len(d["repeats"])
    p = [cmh_exact(d["per_repeat"][SETUPS[0]][i], d["per_repeat"][s][i], [each] * len(d["repeats"]))
         for i in range(len(budgets)) for s in SETUPS[1:]]
    h = holm_within(p, [i for i in range(len(budgets)) for _ in SETUPS[1:]])
    assert np.allclose(h, [c["cmh_holm"] for c in d["comparisons"]]), "figure and analysis disagree"
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for s in SETUPS:
        k = np.array(d["nodrop"][s])
        lo, hi = wilson(k, n)
        ax.errorbar(budgets + SHIFT[s], 100 * k / n, yerr=[100 * (k / n - lo), 100 * (hi - k / n)],
                    label=theme.BUDGET[s]["label"], capsize=0, elinewidth=0.8, zorder=3 if s == SETUPS[0] else 2,
                    **theme.budget_kw(s))
        for r in range(len(d["repeats"])):
            ax.plot(budgets + SHIFT[s], [100 * x[r] / each for x in d["per_repeat"][s]], ls="none", marker=".",
                    ms=2.5, color=theme.BUDGET[s]["color"], alpha=0.45)
    for i, b in enumerate(budgets):
        ahead = sum(1 for c in d["comparisons"] if c["budget"] // 1000 == b and c["cmh_holm"] < 0.05
                    and c["nodrop"][0] > c["nodrop"][1])
        if ahead:
            ax.text(b, 100.6, f"ahead of {ahead}/3", ha="center", fontsize=7, color=theme.PHYKAN)
    ax.set_xticks(budgets); ax.set_xticklabels([f"{b}k" for b in budgets]); ax.set_xlabel("Training budget (steps)")
    ax.set_ylabel("Networks with no drop (%)"); ax.set_ylim(78, 101.5)
    ax.set_title(f"{len(d['repeats'])} repeats pooled: {n} networks per point", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower right"); theme.tidy(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURE_DIR / "outputs" / f"figure_pooled.{ext}", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
