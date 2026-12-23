#!/usr/bin/env python3
"""The two repeats compared, one panel per setup: no-drop networks of 450, first repeat filled, second open;
above each budget where the repeats chose different rates, the two rates (bold where Holm p < 0.05)."""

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
from figkit import config, layout, modload, style  # noqa: E402

from common.stats import fisher, holm, wilson  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()
S = style.SCHEMATIC_STYLE

NETWORKS = 450
SETUPS = ["PhyKAN fixed", "SiLU none", "SiLU fixed 1", "SiLU BN"]


def main():
    rows = json.loads((_REPO_ROOT / "results" / "budget" / "analysis" / "silu_repeat1_vs_2.json").read_text())
    adjusted = holm([fisher(*r["nodrop"], NETWORKS) for r in rows])
    assert np.allclose([r["fisher_holm"] for r in rows], adjusted), "figure and analysis disagree"
    (FIGURE_DIR / "extracted_data" / "plotted.tsv").write_text(
        "# no-drop networks of 450 per repeat, chosen rates, Fisher p and Holm p over all pairs (from results/budget/analysis/silu_repeat1_vs_2.json)\n"
        "setup\tbudget_k\tnodrop_1\tnodrop_2\trate_1\trate_2\tfisher\tfisher_holm\n"
        + "".join(f"{r['setup']}\t{r['budget'] // 1000}\t{r['nodrop'][0]}\t{r['nodrop'][1]}\t{r['rate'][0]:g}\t"
                  f"{r['rate'][1]:g}\t{r['fisher']:.3g}\t{r['fisher_holm']:.3g}\n" for r in rows))
    fig = layout.new_figure(CONFIG)
    gs = layout.grid(fig, CONFIG["layout"])
    axes = {}
    for j, (s, letter) in enumerate(zip(SETUPS, "abcd")):
        ax = axes[letter] = fig.add_subplot(gs[j // 2, j % 2])
        mine = [r for r in rows if r["setup"] == s]
        kw = theme.budget_kw(s)
        b = np.array([r["budget"] // 1000 for r in mine])
        for rep, dx, filled in ((0, -5, True), (1, 5, False)):
            k = np.array([r["nodrop"][rep] for r in mine])
            lo, hi = wilson(k, NETWORKS)
            ax.errorbar(b + dx, 100 * k / NETWORKS, yerr=[100 * (k / NETWORKS - lo), 100 * (hi - k / NETWORKS)],
                        capsize=0, elinewidth=0.8, ls="none", marker=kw["marker"], ms=4.6, mew=0.9, color=kw["color"],
                        mec=kw["color"], mfc=kw["color"] if filled else "white",
                        label="first repeat" if rep == 0 else "second repeat")
        for r in mine:
            if not r["same_rate"]:
                strong = r["fisher_holm"] < 0.05
                ax.text(r["budget"] // 1000, 101.0, f"{r['rate'][0]:g}\n{r['rate'][1]:g}", ha="center", va="bottom",
                        fontsize=S["box_text_size"], weight="bold" if strong else "normal",
                        color="black" if strong else "0.45")
        same = sum(r["same_rate"] for r in mine)
        ax.set_title(f"{theme.BUDGET[s]['label']}\nsame rate at {same} of {len(b)} budgets", color=kw["color"]
                     if s == "PhyKAN fixed" else "black")
        ax.set_xticks(b); ax.set_xticklabels([f"{x}k" for x in b]); ax.set_xlim(35, max(b) + 20)
        ax.set_xlabel("Training budget (steps)")
        ax.set_ylim(66, 106); ax.set_yticks(range(70, 101, 5)); ax.set_ylabel("Networks with no drop (%)")
        theme.tidy(ax)
        ax.legend(**{**style.LEGEND, "loc": "lower right"})
    layout.place_panel_letters(fig, axes)
    layout.check_label_gutters(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"figure_repeats.{ext}", facecolor="white")


if __name__ == "__main__":
    main()
