#!/usr/bin/env python3
"""Writes the drops of every protocol-2 final network (one row per network) to extracted_data/: the two PhyKAN
filters and the three SiLU setups of the main comparison, budget 0 (untrained) and the seven training budgets, six repeats."""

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

from figkit import modload  # noqa: E402

budget_figure = modload.load_module("budget_figure", _REPO_ROOT / "figures" / "budget_figure.py")
SETUPS = ["PhyKAN fixed 19", "PhyKAN Q fixed 19", "SiLU none 19", "SiLU fixed 19", "SiLU BN 23"]

if __name__ == "__main__":
    budget_figure.extract(SETUPS, FIGURE_DIR / "extracted_data" / "final_networks.tsv")
