#!/usr/bin/env python3
"""Writes the drops of every final network (one row per network) to extracted_data/, one file for each number of
parameters: every training budget, with the critic of 64 units. A network whose runs are not finished is left out, and
named."""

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

import json  # noqa: E402

from cartpole import setups as su  # noqa: E402
from common.selection import BUDGETS  # noqa: E402
from figkit import modload  # noqa: E402

budget_figure = modload.load_module("budget_figure", _REPO_ROOT / "figures" / "budget_figure.py")
networks = modload.load_module("networks", _REPO_ROOT / "figures" / "figure_final_performance" / "networks.py")
# The numbers of parameters that have a PhyKAN, and the file of each
PANELS = {"13": "parameters_13.tsv", "15\u201316": "parameters_15-16.tsv", "19": "parameters_19.tsv"}
CRITIC = 64              # the only critic with every budget


def finished(name):
    """True when every budget and repeat has its final networks."""
    for budget in BUDGETS:
        for repeat in budget_figure.REPEATS:
            choice = su.folder(name, CRITIC, repeat, budget) / "choice.json"
            if not choice.exists() or "test" not in json.loads(choice.read_text()):
                return False
    return True


def main(panels):
    for parameters in panels:
        ready = []
        for name in networks.GROUPS[parameters]:
            if finished(name):
                ready.append(name)
            else:
                print(f"  {parameters} parameters: not finished, left out: {name}")
        file = FIGURE_DIR / "extracted_data" / PANELS[parameters]
        budget_figure.extract(ready, file, only=BUDGETS, critic_width=CRITIC)


if __name__ == "__main__":
    main(PANELS)
