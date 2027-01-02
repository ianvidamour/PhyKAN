"""Check of the training: curves drawn by an edge of 8 cells are recovered by an edge of 8 cells. It trains, for
about a minute. Press Run, or: python development/memristor/design/checks/recovery.py

Six edges with random resistances draw six curves; a straight line is added to each. A new edge is then trained on
these curves from other random resistances. The shares of the variance missed should be far below those of the study.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))        # the repository

from development.memristor.design.curves import REAL, X             # noqa: E402
from development.memristor.design.edge import currents, resistances, train, wires   # noqa: E402

LEVELS, ON_A_WIRE, IDEALITY, VOLTS = 4, 1, 1.0, 1.0


def main():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    sign, level = wires(LEVELS, ON_A_WIRE)
    hidden = resistances(torch.randn(6, len(sign), dtype=REAL))
    i, _ = currents("diode and resistor", hidden, level, IDEALITY, VOLTS)
    made = (i * sign).sum(dim=-1) * 1e6 + 0.4 * X
    y = made - made.mean(dim=1, keepdim=True)
    y = y / y.std(dim=1, keepdim=True)
    shares, _ = train("diode and resistor", LEVELS, ON_A_WIRE, IDEALITY, VOLTS, y)
    print("own curves recovered with shares missed of", " ".join(f"{value:.1e}" for value in shares.tolist()))


if __name__ == "__main__":
    main()
