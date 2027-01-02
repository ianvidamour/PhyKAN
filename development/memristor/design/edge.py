"""One edge of the network, built from cells: the curve it draws, how it is trained, what a read costs, and how it
fares on chips whose devices differ from the plan.

An edge joins the wire of one input to the wires of one sum. The sum has LEVELS pairs of wires, a plus and a minus
wire, held at stepped voltages, and the edge has cells on every wire. A cell on level l sees the voltage

    V = CORNER + VOLTS (x - l)          x       the input, from 0 to 1
                                        VOLTS   the input range in volts: the input is sent as 0 to VOLTS
                                        CORNER  the corner voltage of a cell of middle resistance

so the wire sets roughly where the corner of a cell falls, and its resistance sets exactly where, and how steeply the
current rises after it. One amplifier reads each sum:

    drawn curve = constant + line x + gain (currents on the plus wires - currents on the minus wires)

    trained for each edge            the resistances of its cells, and the line (one plain resistor)
    shared by the edges of a sum     the gain of its amplifier, and the constant

Three kinds of edge:
    diode and resistor     every cell a diode and a plain resistor
    diode and memristor    every cell a diode and the measured memristor, with its bend
    memristor alone        the measured memristor with no diode. All cells sit on one pair of wires at the voltage
                           VOLTS x, because a bare memristor must not see a reverse voltage.
"""
import math

import torch

from development.memristor.design.cell import R_HIGH, R_LOW, corner, memristor, memristor_cell, resistor_cell
from development.memristor.design.curves import REAL, X, without_line
from development.memristor.design.devices import bend_trend, groups, states

KINDS = ("diode and resistor", "diode and memristor", "memristor alone")
STARTS = 6                                      # random starts of a training; the best one counts
STEPS = 600                                     # training steps
RATE, LAST_RATE = 0.05, 0.002                   # the learning rate falls from the first to the second
READ = 50e-9                                    # seconds: the read pulse of the published energy of a weight
CHIPS = 200                                     # chips drawn for each kind of variation

# The bend of a memristor follows its resistance, b = B0 + B1 ln R, with a scatter from state to state.
B0, B1, SCATTER = bend_trend(groups(states())["high resistance"])


def wires(levels, on_a_wire):
    """The cells of an edge, [cell]: the sign of each cell's wire (+1 or -1) and the level of its wire (0 to 1)."""
    sign, level = [], []
    for step in range(levels):
        for wire in (1.0, -1.0):
            for _ in range(on_a_wire):
                sign.append(wire)
                level.append(step / levels)
    return torch.tensor(sign, dtype=REAL), torch.tensor(level, dtype=REAL)


def resistances(raw):
    """Trained raw numbers to resistances between R_LOW and R_HIGH, evenly in the logarithm."""
    return R_LOW * (R_HIGH / R_LOW) ** torch.sigmoid(raw)


def trend(resistance):
    """The bend of a memristor of this resistance, on the trend of the measured states."""
    return B0 + B1 * torch.log(resistance)


def voltages(level, ideality, volts):
    """Voltage across each cell at every input, [point, cell]: a cell of middle resistance turns at x = its level."""
    middle = corner(torch.tensor(math.sqrt(R_LOW * R_HIGH), dtype=REAL), ideality)
    return middle + volts * (X[:, None] - level)


def currents(kind, resistance, level, ideality, volts, bend=None):
    """Current of every cell at every input, [..., point, cell] in amperes, and the voltage across it, [point, cell].
    resistance: [..., cell]. bend: the same shape, or None for the trend of the measured states."""
    resistance = resistance[..., None, :]
    if bend is None:
        bend = trend(resistance)
    else:
        bend = bend[..., None, :]
    if kind == "memristor alone":
        v = (volts * X)[:, None].expand(len(X), resistance.shape[-1])
        return memristor(torch.sqrt(v), resistance, bend), v
    v = voltages(level, ideality, volts)
    if kind == "diode and resistor":
        return resistor_cell(v, resistance, ideality), v
    return memristor_cell(v, resistance, bend, ideality), v


def missed(kind, raw, y, sign, level, ideality, volts):
    """Share of the variance missed for each start and curve, [start, curve]. All the curves of a start have one
    gain, as the edges of a sum share its amplifier. raw: [start, curve, cell]; y: [curve, point]."""
    i, _ = currents(kind, resistances(raw), level, ideality, volts)
    drawn = without_line((i * sign).sum(dim=-1))
    wanted = without_line(y)
    gain = (drawn * wanted).sum(dim=(1, 2), keepdim=True) / drawn.pow(2).sum(dim=(1, 2), keepdim=True).clamp(min=1e-60)
    return (wanted - gain * drawn).pow(2).mean(dim=-1)


def train(kind, levels, on_a_wire, ideality, volts, y, seed=0, steps=STEPS):
    """Trains the resistances of an edge on the curves y, [curve, point], from STARTS random starts. Returns the
    best start: its share missed for each curve, [curve], and its raw numbers, [curve, cell]."""
    torch.manual_seed(seed)
    sign, level = wires(levels, on_a_wire)
    raw = torch.randn(STARTS, len(y), len(sign), dtype=REAL).requires_grad_()
    optimiser = torch.optim.Adam([raw], lr=RATE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=LAST_RATE)
    best = torch.full((STARTS, len(y)), float("inf"), dtype=REAL)
    kept = raw.detach().clone()
    for _ in range(steps):
        optimiser.zero_grad()
        loss = missed(kind, raw, y, sign, level, ideality, volts)
        better = loss.detach().sum(dim=1) < best.sum(dim=1)             # a start is judged on all its curves
        best[better] = loss.detach()[better]
        kept[better] = raw.detach()[better]
        loss.sum().backward()
        optimiser.step()
        schedule.step()
    winner = best.sum(dim=1).argmin()
    return best[winner], kept[winner]


def read_energy(kind, raw, levels, on_a_wire, ideality, volts):
    """For a trained edge: joules of one read (all its cells, averaged over the inputs and the curves), and the
    largest current of a cell in amperes."""
    _, level = wires(levels, on_a_wire)
    with torch.no_grad():
        i, v = currents(kind, resistances(raw), level, ideality, volts)
    power = (v * i).clamp(min=0).sum(dim=-1)                            # [curve, point]
    return float(power.mean(dim=-1).mean() * READ), float(i.max())


def on_chips(raw, y, levels, on_a_wire, ideality, volts, write_error, bend_scatter, seed=0):
    """Shares missed, [chip, curve], of a trained edge of diodes and memristors on chips whose devices differ from the
    plan. Every resistance is written with an error (a spread of `write_error` in the logarithm), and every bend is
    off its trend by a draw of spread `bend_scatter`. Gain, line and constant stay as trained."""
    random = torch.Generator().manual_seed(seed)
    sign, level = wires(levels, on_a_wire)
    kind = "diode and memristor"
    found = []
    with torch.no_grad():
        planned = resistances(raw)                                                      # [curve, cell]
        drawn = (currents(kind, planned, level, ideality, volts)[0] * sign).sum(dim=-1)            # [curve, point]
        gain = (without_line(drawn) * without_line(y)).sum() / without_line(drawn).pow(2).sum()
        line = (y - gain * drawn) - without_line(y - gain * drawn)                      # constant and line, per curve
        for _ in range(CHIPS):
            written = planned * torch.exp(write_error * torch.randn(planned.shape, generator=random, dtype=REAL))
            bend = trend(written) + bend_scatter * torch.randn(planned.shape, generator=random, dtype=REAL)
            chip = (currents(kind, written, level, ideality, volts, bend)[0] * sign).sum(dim=-1)
            found.append((y - gain * chip - line).pow(2).mean(dim=-1))
    return torch.stack(found)
