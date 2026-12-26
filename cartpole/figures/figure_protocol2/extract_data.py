#!/usr/bin/env python3
"""Writes the drops of every protocol-2 final network (one row per network) to extracted_data/: the four setups,
budget 0 (untrained) and the seven training budgets, six repeats."""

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

import numpy as np  # noqa: E402

from cartpole import run_budget as rb, setups as su  # noqa: E402
from common.selection import BUDGETS, FINAL_TEST_STEPS, PICK_TEST_STEPS, SET_STARTS, TEST_NETWORKS  # noqa: E402

SETUPS = ["PhyKAN fixed", "SiLU none", "SiLU fixed 1", "SiLU BN"]
REPEATS = range(1, 7)
OUT = FIGURE_DIR / "extracted_data" / "final_networks.tsv"
COLUMNS = ("setup", "budget_k", "repeat", "rate", "network", "drops")


def main():
    rows = []
    for name in SETUPS:
        for b in [0] + BUDGETS:
            for r in REPEATS:
                where = rb.folder(r, su.make_setup(name, pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS), b)
                rate = json.loads((where / "choice.json").read_text())["chosen"]
                for k in range(1, TEST_NETWORKS + 1):
                    with np.load(su.run_file(where, "test", rate, k)) as z:
                        assert tuple(z["address"]) == rb.address(r, b, "test", None, k) and int(z["protocol"]) == 2
                        lengths = z["lengths"][-1]
                        assert len(lengths) == SET_STARTS and int(z["test_steps"]) == FINAL_TEST_STEPS
                    rows.append((name, b // 1000, r, repr(float(rate)), k, int((lengths < FINAL_TEST_STEPS).sum())))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# protocol 2, one row per final network: {len(SETUPS)} setups x {1 + len(BUDGETS)} budgets (0 = untrained) x "
            f"{len(REPEATS)} repeats x {TEST_NETWORKS} networks; drops = test starts (of {SET_STARTS}) where the pole fell "
            f"before {FINAL_TEST_STEPS} steps (100 s); rate 0.0 = untrained; source cartpole/results/budget_protocol2_repeat_sets/networks (each repeat its own validation and test sets; the results with sets shared by every repeat: final_networks_shared_sets.tsv)")
    OUT.write_text("\n".join([head, "\t".join(COLUMNS)] + ["\t".join(map(str, row)) for row in rows]) + "\n")
    print(f"  {OUT.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
