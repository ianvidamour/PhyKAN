#!/usr/bin/env python3
"""Is the result stable? (a) first repeat, (b) the same networks from 100 new starts,
(c) second repeat with new runs and the rate picked again, (d) chosen rates of both repeats."""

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

from common.selection import BUDGETS  # noqa: E402
from common.stats import fisher, holm_within, wilson  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()
S = style.SCHEMATIC_STYLE

NETWORKS = 450
REFERENCE, OTHERS = "PhyKAN fixed", ["SiLU none", "SiLU fixed 1", "SiLU BN"]
SETUPS = [REFERENCE] + OTHERS
SHIFT_K = {"PhyKAN fixed": 0, "SiLU none": -6, "SiLU fixed 1": 6, "SiLU BN": 12}
RESULTS = _REPO_ROOT / "results" / "budget"
SOURCES = {  # panel: (json file, title)
    "a": ("results450.json", "First repeat: 450 networks per point,\ntested from the 100 starts"),
    "b": ("new_test_starts.json", "The same networks as in a,\ntested from 100 new starts"),
    "c": ("results450_repeat2.json", "Second repeat: new runs, rate picked again,\n450 new networks per point"),
}
BUDGET_K = [b // 1000 for b in BUDGETS]


def load(name):
    """No-drop counts per setup and budget; checks the stored Fisher-Holm p-values against a recomputation."""
    d = json.loads((RESULTS / name).read_text())
    nodrop = {s: np.array(d["nodrop"][s]) for s in SETUPS}
    tests = [(b, s, fisher(nodrop[REFERENCE][i], nodrop[s][i], NETWORKS)) for i, b in enumerate(BUDGET_K) for s in OTHERS]
    adjusted = holm_within([p for *_, p in tests], [b for b, *_ in tests])
    assert np.allclose([c["fisher_holm"] for c in d["comparisons"]], adjusted), f"{name}: figure and analysis disagree"
    ahead = {b: sum(1 for (bb, s, _), p in zip(tests, adjusted)
                    if bb == b and p < 0.05 and nodrop[REFERENCE][BUDGET_K.index(b)] > nodrop[s][BUDGET_K.index(b)])
             for b in BUDGET_K}
    return nodrop, ahead, d.get("rate")


def nodrop_panel(ax, nodrop, ahead, title):
    """No-drop networks, % of 450, 95% Wilson bars; above PhyKAN the number of SiLU setups it is significantly ahead of."""
    for s in SETUPS:
        k = nodrop[s]
        lo, hi = wilson(k, NETWORKS)
        ax.errorbar(np.array(BUDGET_K) + SHIFT_K[s], 100 * k / NETWORKS,
                    yerr=[100 * (k / NETWORKS - lo), 100 * (hi - k / NETWORKS)], label=theme.BUDGET[s]["label"],
                    capsize=0, elinewidth=0.8, zorder=3 if s == REFERENCE else 2, **theme.budget_kw(s))
    for i, b in enumerate(BUDGET_K):
        if ahead[b]:
            ax.text(b, 101.2, f"{ahead[b]} of 3", ha="center", va="bottom", fontsize=S["box_text_size"],
                    color=theme.PHYKAN, weight="bold")
    ax.set_xticks(BUDGET_K); ax.set_xticklabels([f"{b}k" for b in BUDGET_K]); ax.set_xlim(35, 320)
    ax.set_xlabel("Training budget (steps)")
    ax.set_ylim(66, 104); ax.set_yticks(range(70, 101, 5)); ax.set_ylabel("Networks with no drop (%)")
    ax.set_title(title)
    theme.tidy(ax)


def rate_panel(ax, rate1, rate2):
    """Chosen learning rate per budget: first repeat filled, second repeat open, one row per setup."""
    rates = sorted({r for rr in (rate1, rate2) for s in SETUPS for r in rr[s]})
    levels = {r: i for i, r in enumerate(rates)}
    band = len(rates) + 2.0
    for j, s in enumerate(SETUPS):
        base = (len(SETUPS) - 1 - j) * band
        kw = theme.budget_kw(s)
        for rr, dx, filled in ((rate1, -4, True), (rate2, 4, False)):
            y = [base + levels[r] for r in rr[s]]
            ax.plot(np.array(BUDGET_K) + dx, y, ls="none", marker=kw["marker"], ms=4.6, mew=0.9, mec=kw["color"],
                    mfc=kw["color"] if filled else "white")
        same = sum(a == b for a, b in zip(rate1[s], rate2[s]))
        ax.text(38, base + len(rates) - 0.1, f"{theme.BUDGET[s]['label']}: same rate at {same} of 6 budgets",
                ha="left", va="center", fontsize=S["box_text_size"], color=kw["color"] if s == REFERENCE else "black")
        for r, i in levels.items():
            ax.axhline(base + i, color="0.92", lw=0.5, zorder=0)
    ax.set_yticks([(len(SETUPS) - 1 - j) * band + levels[r] for j in range(len(SETUPS)) for r in (rates[0], rates[-1])])
    ax.set_yticklabels([f"{r:g}" for _ in SETUPS for r in (rates[0], rates[-1])])
    ax.set_xticks(BUDGET_K); ax.set_xticklabels([f"{b}k" for b in BUDGET_K]); ax.set_xlim(35, 320)
    ax.set_ylim(-0.8, len(SETUPS) * band - 1.4)
    ax.set_xlabel("Training budget (steps)"); ax.set_ylabel("Chosen learning rate (log steps)")
    ax.set_title("Chosen learning rate: first repeat (filled)\nand second repeat (open)")
    ax.spines[["top", "right"]].set_visible(False)


def main():
    data = {p: load(f) for p, (f, _) in SOURCES.items()}
    rows = [("panel", "setup", *[f"{b}k" for b in BUDGET_K])]
    rows += [(p, s, *map(str, data[p][0][s])) for p in SOURCES for s in SETUPS]
    rows += [(f"rate repeat {r}", s, *[f"{x:g}" for x in data[p][2][s]]) for r, p in ((1, "a"), (2, "c")) for s in SETUPS]
    (FIGURE_DIR / "extracted_data" / "plotted.tsv").write_text(
        "# no-drop networks of 450 (panels a-c) and chosen learning rates (panel d); sources in CAPTION.md\n"
        + "\n".join("\t".join(r) for r in rows) + "\n")
    fig = layout.new_figure(CONFIG)
    gs = layout.grid(fig, CONFIG["layout"])
    axes = {"a": fig.add_subplot(gs[0, 0]), "b": fig.add_subplot(gs[0, 1]),
            "c": fig.add_subplot(gs[1, 0]), "d": fig.add_subplot(gs[1, 1])}
    for p, (_, title) in SOURCES.items():
        nodrop_panel(axes[p], data[p][0], data[p][1], title)
    axes["a"].legend(**{**style.LEGEND, "loc": "lower right"})
    rate_panel(axes["d"], data["a"][2], data["c"][2])
    layout.place_panel_letters(fig, axes)
    layout.check_label_gutters(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"figure_stability.{ext}", facecolor="white")


if __name__ == "__main__":
    main()
