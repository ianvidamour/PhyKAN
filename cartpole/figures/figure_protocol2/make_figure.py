#!/usr/bin/env python3
"""Protocol 2, six repeats pooled, in the style of figure_pooled panel b: no-drop networks per training budget
(450 networks per repeat and point), with the budgets where PhyKAN fixed is significantly better marked.
Budget 0 (untrained networks) is not drawn; the figure checks that no setup has a no-drop network there."""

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

import numpy as np  # noqa: E402
from figkit import config, layout, modload, style, tables  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from common.stats import wilson  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
budget_figure = modload.load_module("figure_budget", _REPO_ROOT / "figures" / "figure_budget" / "make_figure.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()
SHIFT_K = budget_figure.SHIFT_K
REFERENCE, OTHERS = "PhyKAN fixed", ["SiLU none", "SiLU fixed 1", "SiLU BN"]


def read():
    """{setup: {budget_k: no-drop outcome per network, ordered by (repeat, network)}}: pairs line up across setups."""
    found = {}
    for row in tables.read_rows(FIGURE_DIR / "extracted_data" / "final_networks.tsv"):
        key = (int(row["repeat"]), int(row["network"]))
        found.setdefault(row["setup"], {}).setdefault(int(row["budget_k"]), {})[key] = int(row["drops"]) == 0
    return {s: {b: np.array([v[key] for key in sorted(v)]) for b, v in d.items()} for s, d in found.items()}


def holm(ps):
    order, m, run, adj = np.argsort(ps), len(ps), 0.0, np.empty(len(ps))
    for i, j in enumerate(order):
        run = max(run, (m - i) * ps[j])
        adj[j] = min(1.0, run)
    return adj


def comparisons(ok, budgets):
    """Per budget, PhyKAN fixed against each SiLU setup: exact McNemar test on the paired no-drop outcomes (pairs:
    the same repeat and network number, hence the same seeds), pooled over repeats; Holm over 3 within each budget."""
    rows = []
    for b in budgets:
        a, found = ok[REFERENCE][b], []
        for s in OTHERS:
            o = ok[s][b]
            only_a, only_o = int((a & ~o).sum()), int((o & ~a).sum())
            p = binomtest(only_a, only_a + only_o).pvalue if only_a + only_o else 1.0
            found.append(dict(budget=1000 * b, other=s, nodrop=[int(a.sum()), int(o.sum())],
                              discordant=[only_a, only_o], mcnemar=p))
        for r, q in zip(found, holm(np.array([r["mcnemar"] for r in found]))):
            r["mcnemar_holm"] = q
        rows += found
    return rows


def result(ax, ok):
    budgets = sorted(b for b in ok[REFERENCE] if b > 0)
    n = len(ok[REFERENCE][budgets[0]])
    for s in [REFERENCE] + OTHERS:
        assert ok[s][0].sum() == 0 and len(ok[s][0]) == n, "an untrained network never dropped"
        k = np.array([ok[s][b].sum() for b in budgets])
        lo, hi = wilson(k, n)
        ax.errorbar(np.array(budgets) + SHIFT_K[s], 100 * k / n, yerr=[100 * (k / n - lo), 100 * (hi - k / n)],
                    label=theme.BUDGET[s]["label"], capsize=0, elinewidth=0.8, zorder=3 if s == REFERENCE else 2,
                    **theme.budget_kw(s))
    rows = comparisons(ok, budgets)
    phykan_y = {b: 100 * ok[REFERENCE][b].mean() for b in budgets}
    theme.mark_better(ax, rows, "mcnemar_holm", phykan_y, narrow=True)
    ax.set_xticks(budgets); ax.set_xticklabels([f"{b}k" for b in budgets]); ax.set_xlim(22, budgets[-1] + 20)
    ax.set_xlabel("Training budget (steps)")
    ax.set_ylim(78, 104); ax.set_yticks(range(80, 101, 5)); ax.set_ylabel("Networks with no drop (%)")
    theme.tidy(ax)
    ax.legend(**{**style.LEGEND, "loc": "lower right"})
    return rows


def main():
    ok = read()
    fig = layout.new_figure(CONFIG)
    gs = layout.grid(fig, CONFIG["layout"])
    ax = fig.add_subplot(gs[0, 0])
    rows = result(ax, ok)
    layout.check_label_gutters(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"figure_protocol2.{ext}", facecolor="white")
    for r in rows:
        print(f"{r['budget'] // 1000:4d}k  {r['other']:13s} no drop {r['nodrop']}  discordant {r['discordant']}"
              f"  Holm p {r['mcnemar_holm']:.2g}")


if __name__ == "__main__":
    main()
