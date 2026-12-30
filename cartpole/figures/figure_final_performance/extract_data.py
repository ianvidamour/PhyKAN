#!/usr/bin/env python3
"""Writes the drops of every final network after the longest training (one row per network) to extracted_data/, for
the networks listed in networks.py. A network whose six repeats are not finished is left out, and named."""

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
from figkit import modload  # noqa: E402

budget_figure = modload.load_module("budget_figure", _REPO_ROOT / "figures" / "budget_figure.py")
networks = modload.load_module("networks", FIGURE_DIR / "networks.py")


def finished(name, critic):
    """True when all six repeats have their final networks."""
    for repeat in budget_figure.REPEATS:
        choice = su.folder(name, critic, repeat, networks.BUDGET) / "choice.json"
        if not choice.exists() or "test" not in json.loads(choice.read_text()):
            return False
    return True


if __name__ == "__main__":
    for critic in networks.CRITICS:
        ready = []
        for names in networks.GROUPS.values():
            for name in names:
                if finished(name, critic):
                    ready.append(name)
                else:
                    print(f"  critic {critic}: not finished, left out: {name}")
        budget_figure.extract(ready, FIGURE_DIR / "extracted_data" / f"final_networks_critic{critic}.tsv",
                              only=[networks.BUDGET], critic_width=critic)
