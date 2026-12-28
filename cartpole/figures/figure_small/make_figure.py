#!/usr/bin/env python3
"""The size study, six repeats pooled: no-drop networks per training budget (450 networks per repeat and point),
for the smaller networks (PhyKAN 16, SiLU 13 and 15). The better of the two PhyKAN filters is the reference; the
budgets where it is significantly better than all three SiLU setups are marked."""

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
PHYKANS = ["PhyKAN fixed 4-1-1 gain 8", "PhyKAN Q fixed 4-1-1 gain 8"]
OTHERS = ["SiLU none 4-2-1", "SiLU fixed 1 4-2-1", "SiLU BN 4-2-1"]


def main():
    ok = budget_figure.read(FIGURE_DIR / "extracted_data" / "final_networks.tsv")
    reference, filters = budget_figure.reference(ok, PHYKANS)
    print("reference:", reference)
    budget_figure.report(filters)
    fig = layout.new_figure(CONFIG)
    gs = layout.grid(fig, CONFIG["layout"])
    ax = fig.add_subplot(gs[0, 0])
    rows = budget_figure.draw(ax, ok, reference, PHYKANS, OTHERS, theme, ylim=(0, 104),
                              yticks=range(0, 101, 20), match="SiLU none 4-2-1")
    layout.check_label_gutters(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURE_DIR / "outputs" / f"{FIGURE_DIR.name}.{ext}", facecolor="white")
    budget_figure.report(rows)


if __name__ == "__main__":
    main()
