#!/usr/bin/env python3
"""The result of the main comparison, six repeats pooled: no-drop networks per training budget (450 networks per
repeat and point). The better of the two PhyKAN filters is the reference; the budgets where it is significantly
better than all three SiLU setups are marked. Budget 0 (untrained networks) is not drawn; the figure checks that no
setup has a no-drop network there."""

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
sys.path.insert(0, str(_REPO_ROOT.parent))    # the project
# ---------------------------------------------------------------------

from figkit import config, layout, modload, style  # noqa: E402

theme = modload.load_module("cartpole_theme", _REPO_ROOT / "figures" / "theme.py")
budget_figure = modload.load_module("budget_figure", _REPO_ROOT / "figures" / "budget_figure.py")
CONFIG = config.load(FIGURE_DIR)
style.apply_matplotlib_style()
PHYKANS = ["PhyKAN fixed 19", "PhyKAN Q fixed 19"]
OTHERS = ["SiLU none 19", "SiLU fixed 19", "SiLU BN 23"]


def main():
    ok = budget_figure.read(FIGURE_DIR / "extracted_data" / "final_networks.tsv")
    reference, filters = budget_figure.reference(ok, PHYKANS)
    print("reference:", reference)
    budget_figure.report(filters)
    fig = layout.new_figure(CONFIG)
    gs = layout.grid(fig, CONFIG["layout"])
    ax = fig.add_subplot(gs[0, 0])
    rows = budget_figure.draw(ax, ok, reference, PHYKANS, OTHERS, theme, ylim=(58, 104), yticks=range(60, 101, 10))
    layout.check_label_gutters(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"{FIGURE_DIR.name}.{ext}", facecolor="white")
    budget_figure.report(rows)


if __name__ == "__main__":
    main()
