"""Checks of the cell's equations. Nothing is trained. Press Run, or:
python development/memristor/design/checks/equations.py   (seconds)

1. The formula for a diode and a plain resistor solves the diode's equation.
2. The solver for a diode and the measured memristor holds the two equations of the circuit. With a reverse voltage
   the current stays between minus the saturation current and 0.
3. With no bend, the cell with the measured memristor is the cell with a plain resistor.
4. The gradient through the solver agrees with differences.
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))        # the repository

from development.memristor.design.cell import (IS, R_HIGH, R_LOW, VT, corner, memristor, memristor_cell,  # noqa: E402
                                               resistor_cell)
from development.memristor.design.curves import REAL                # noqa: E402
from development.memristor.design.edge import currents, resistances, wires   # noqa: E402
from development.memristor.design.protocol import IDEALITIES, KEPT  # noqa: E402


def span(low, high, count):
    """`count` resistances from low to high, evenly in the logarithm."""
    return torch.logspace(math.log10(low), math.log10(high), count, dtype=REAL)


def diode_and_resistor():
    v = torch.linspace(-1.0, 1.0, 801, dtype=REAL)[:, None]
    resistance = span(R_LOW, R_HIGH, 9)
    worst = 0.0
    for ideality in IDEALITIES:
        i = resistor_cell(v, resistance, ideality)
        law = IS * (torch.exp((v - resistance * i) / (ideality * VT)) - 1)
        worst = max(worst, float(((i - law).abs() / (i.abs() + IS)).max()))
        highest = float(corner(torch.tensor(R_HIGH, dtype=REAL), ideality))
        lowest = float(corner(torch.tensor(R_LOW, dtype=REAL), ideality))
        print(f"   ideality {ideality:g}: corners from {highest:.3f} V (highest resistance) to {lowest:.3f} V (lowest)")
    print(f"1  the diode's equation holds to {worst:.0e} of the current")


def diode_and_memristor():
    ideality = 1.0
    v = torch.linspace(-0.5, 1.3, 721, dtype=REAL)[:, None, None]
    resistance = span(R_LOW, R_HIGH, 7)[None, :, None]
    bend = torch.tensor([0.0, 0.7, 2.0, 2.8], dtype=REAL)[None, None, :]
    i = memristor_cell(v, resistance, bend, ideality)
    across = v - ideality * VT * torch.log1p(i / IS)                    # what is left for the memristor
    law = memristor(torch.sqrt(across.clamp(min=0)), resistance, bend)
    forward = (v > 0).expand_as(i)
    worst = float(((i - law).abs() / (i.abs() + IS))[forward].max())
    print(f"2  forward: the two equations hold to {worst:.0e} of the current; reverse: the current stays between "
          f"{float(i[~forward].min()):.1e} A and 0")

    plain = resistor_cell(v[..., 0], resistance[..., 0], ideality)
    no_bend = memristor_cell(v[..., 0], resistance[..., 0], torch.zeros(1, dtype=REAL), ideality)
    apart = (no_bend - plain).abs()
    ahead = forward[..., 0]
    print(f"3  with no bend it is the cell with a plain resistor: forward to "
          f"{float((apart / (plain.abs() + IS))[ahead].max()):.0e} of the current; in reverse within "
          f"{float(apart[~ahead].max()):.0e} A (the memristor's share of a blocked cell's voltage is left out)")


def squared_currents(raw, sign, level):
    i, _ = currents("diode and memristor", resistances(raw), level, 1.0, 1.0)
    return (i * sign).pow(2).sum() * 1e12


def gradient():
    sign, level = wires(*KEPT)
    raw = torch.randn(len(sign), generator=torch.Generator().manual_seed(1), dtype=REAL).requires_grad_()
    slope = torch.autograd.grad(squared_currents(raw, sign, level), raw)[0]
    by_differences = torch.zeros(len(sign), dtype=REAL)
    for cell in range(len(sign)):
        step = torch.zeros(len(sign), dtype=REAL)
        step[cell] = 1e-6
        up = squared_currents(raw.detach() + step, sign, level)
        down = squared_currents(raw.detach() - step, sign, level)
        by_differences[cell] = (up - down) / 2e-6
    worst = float((slope - by_differences).abs().max() / by_differences.abs().max())
    print(f"4  the gradient through the solver agrees with differences to {worst:.0e}")


def main():
    diode_and_resistor()
    diode_and_memristor()
    gradient()


if __name__ == "__main__":
    main()
