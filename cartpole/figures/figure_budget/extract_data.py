#!/usr/bin/env python3
"""Writes the drops of every final network (one row per network) to extracted_data/."""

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
sys.path.insert(0, str(_REPO_ROOT.parent))    # the project, for cartpole.analysis
# ---------------------------------------------------------------------

from cartpole.analysis import budget450        # noqa: E402
from common.selection import BUDGETS           # noqa: E402

OUT = FIGURE_DIR / "extracted_data" / "final_networks.tsv"
COLUMNS = ("setup", "budget_k", "rate", "run", "drops")


def main():
    rows = []
    for name in [budget450.REFERENCE] + budget450.OTHERS:
        for b in BUDGETS:
            rate, runs, lengths, _ = budget450.load(name, b)
            drops = (lengths < budget450.TEST_STEPS).sum(axis=1)
            rows += [(name, b // 1000, repr(float(rate)), run, int(d)) for run, d in zip(runs, drops)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# one row per final network: 4 setups x {len(BUDGETS)} budgets x {budget450.NETWORKS} networks; drops = test starts "
            f"(of 100) where the pole fell before {budget450.TEST_STEPS} steps (100 s); source "
            "cartpole/results/budget/networks/repeat_1/standard_12deg/<setup>/budget_<steps>/test at the chosen rate")
    OUT.write_text("\n".join([head, "\t".join(COLUMNS)] + ["\t".join(map(str, r)) for r in rows]) + "\n")
    print(f"  {OUT.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
