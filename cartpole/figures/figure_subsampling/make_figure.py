#!/usr/bin/env python3
"""How many repeats are needed: for k = 1..6 repeats, the percentage of all sets of k repeats (out of 6, never the same
twice) whose verdict matches the verdict of all six repeats. One panel per budget, one line per SiLU setup.
Reads results/budget/analysis/subsampling.json and silu_pooled6.json (cartpole/analysis/subsampling.py, pooled.py --repeats 6)."""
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
from figkit import modload, style  # noqa: E402

from common.selection import BUDGETS  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
style.apply_matplotlib_style()
OTHERS = ["SiLU none", "SiLU fixed 1", "SiLU BN"]
SHORT = {"PhyKAN better": "PhyKAN better", "SiLU better": "SiLU better", "not significant": "n.s."}


def main():
    res = _REPO_ROOT / "results" / "budget" / "analysis"
    a = json.loads((res / "subsampling.json").read_text())
    pooled = json.loads((res / "silu_pooled6.json").read_text())
    lead = {}   # PhyKAN's lead in percentage points with all six repeats, per comparison
    for c in pooled["comparisons"]:
        lead[f"{c['budget'] // 1000}k {c['other']}"] = 100 * (c["nodrop"][0] - c["nodrop"][1]) / pooled["networks"]
    budgets = [b // 1000 for b in BUDGETS]
    ks = sorted(int(k) for k in a["agreement"])
    columns = (len(budgets) + 1) // 2
    fig, axes = plt.subplots(2, columns, figsize=(7.2, 4.6), sharex=True, sharey=True)
    for ax in axes.flat[len(budgets):]:
        ax.axis("off")
    for ax, b in zip(axes.flat, budgets):
        lines = []
        for s in OTHERS:
            key = f"{b}k {s}"
            ax.plot(ks, [100 * a["agreement"][str(k)][key] for k in ks], **theme.budget_kw(s))
            lines.append(f"{s.replace('SiLU ', '')}: {SHORT[a['six_repeats'][key]]}, {lead[key]:+.1f}")
        ax.axhline(80, color="0.5", lw=0.7, ls="--")
        ax.set_title(f"{b}k", fontsize=9)
        ax.text(6.1, 4, "\n".join(lines), ha="right", va="bottom", fontsize=6.2 if columns == 3 else 5.2, color="0.25")
        theme.tidy(ax)
        ax.set_ylim(0, 105); ax.set_xticks(ks)
    for ax in axes[1]:
        ax.set_xlabel("Number of repeats")
    for ax in axes[:, 0]:
        ax.set_ylabel("Same verdict as\nall six repeats (%)")
    handles = [plt.Line2D([], [], **theme.budget_kw(s)) for s in OTHERS]
    fig.legend(handles, [f"PhyKAN against {s}" for s in OTHERS], loc="upper center", ncol=3, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(FIGURE_DIR / "outputs" / f"figure_subsampling.{ext}", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
