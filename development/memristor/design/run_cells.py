"""Trains every edge of the study, then prints the tables (tables.py). Press Run, or:
python development/memristor/design/run_cells.py

A run can stop at any time; running it again continues (cases already in results/edges.tsv are not trained again).
Several hours on one processor: the cell with the measured memristor is solved again at every training step.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))        # the repository

from development.memristor.design import tables                     # noqa: E402
from development.memristor.design.curves import targets             # noqa: E402
from development.memristor.design.edge import SCATTER, on_chips, read_energy, resistances, train, wires  # noqa: E402
from development.memristor.design.protocol import (BENDS, WRITE_ERRORS, cases, load_edges, store_chips,  # noqa: E402
                                                   store_edge, store_resistances)


def run_case(case):
    """Trains one edge, then stores what was found."""
    kind, alpha, volts, ideality, levels, on_a_wire = case
    y = targets(alpha)
    shares, raw = train(kind, levels, on_a_wire, ideality, volts, y)
    joules, largest = read_energy(kind, raw, levels, on_a_wire, ideality, volts)
    variations = []
    if kind == "diode and memristor":
        for bends, bend_scatter in zip(BENDS, (0.0, SCATTER)):
            for write_error in WRITE_ERRORS:
                chips = on_chips(raw, y, levels, on_a_wire, ideality, volts, write_error, bend_scatter)
                variations.append((bends, write_error, float(chips.median()), float(chips.quantile(0.9))))
    sign, level = wires(levels, on_a_wire)
    store_resistances(case, sign, level, resistances(raw))
    for variation in variations:
        store_chips(case, *variation)
    store_edge(case, joules, largest, shares.tolist())              # last: a case is done when this row exists
    print(f"{case}: median share missed {np.median(shares.numpy()):.4f}, {joules * 1e15:.1f} fJ a read", flush=True)


def main():
    torch.set_num_threads(1)
    done = load_edges()
    for case in cases():
        if case not in done:
            run_case(case)
    tables.main()


if __name__ == "__main__":
    main()
