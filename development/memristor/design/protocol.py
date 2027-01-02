"""Which edges are trained, and where their results are stored.

A case is one trained edge: (kind, alpha, volts, ideality, levels, cells on a wire).

    kind         one of edge.KINDS
    alpha        the family of the curves (curves.FAMILIES)
    volts        the input is sent as 0 to `volts`
    ideality     of the diode: 1 ideal, 2 poor
    levels       pairs of wires of the sum; each pair has a plus and a minus wire
    on a wire    cells of the edge on each wire; the edge has 2 x levels x this many cells

Two questions, 34 cases:
    1  How many cells does an edge need? Diodes and plain resistors, every family, both diodes, four layouts.
    2  Does the measured memristor change it? The three kinds, two input ranges, 16 cells, the two smoother families.
       The edges of diodes and memristors are then put on chips with variation (results/chips.tsv).

results/edges.tsv         a row for each case: energy of a read, largest current, share missed for each of 6 curves
results/chips.tsv         a row for each variation: median share missed, and the share 9 chips in 10 stay below
results/resistances.tsv   the trained resistance of every cell, in ohm. Written by a run; the stored results were
                          made before it was kept, so the file appears with the next run.
"""
from pathlib import Path

from development.memristor.design.curves import CURVES, FAMILIES
from development.memristor.design.edge import KINDS

RESULTS = Path(__file__).resolve().parent / "results"
LAYOUTS = ((4, 1), (8, 1), (16, 1), (8, 2))     # (levels, cells on a wire): 8, 16, 32 and 32 cells
IDEALITIES = (1.0, 2.0)
VOLTS = (1.0, 0.5)
KEPT = (8, 1)                                   # the layout of question 2: 16 cells
MEASURED_FAMILIES = (4, 2)
WRITE_ERRORS = (0.0, 0.05, 0.10, 0.25)
BENDS = ("on the trend", "as measured")

CASE_COLUMNS = ("kind", "alpha", "volts", "ideality", "levels", "cells_on_a_wire")
EDGE_COLUMNS = CASE_COLUMNS + ("joules_a_read", "largest_current", "missed_1", "missed_2", "missed_3", "missed_4",
                               "missed_5", "missed_6")
CHIP_COLUMNS = CASE_COLUMNS + ("bends", "write_error", "median_missed", "nine_in_ten_below")
RESISTANCE_COLUMNS = CASE_COLUMNS + ("curve", "cell", "wire", "level", "resistance")


def cases():
    """Every case, in the order in which it is run."""
    wanted = []
    for ideality in IDEALITIES:
        for alpha in FAMILIES:
            for levels, on_a_wire in LAYOUTS:
                wanted.append(("diode and resistor", alpha, 1.0, ideality, levels, on_a_wire))
    for volts in VOLTS:
        for alpha in MEASURED_FAMILIES:
            for kind in KINDS:
                case = (kind, alpha, volts, 1.0, *KEPT)
                if case not in wanted:
                    wanted.append(case)
    return wanted


def read_case(fields):
    kind, alpha, volts, ideality, levels, on_a_wire = fields
    return kind, int(alpha), float(volts), float(ideality), int(levels), int(on_a_wire)


def rows(name):
    """The rows of a table of results, without its header; none if the table does not exist yet."""
    path = RESULTS / name
    if not path.exists():
        return []
    return [line.split("\t") for line in path.read_text().splitlines()[1:]]


def load_edges():
    """{case: (joules of a read, largest current, [share missed for each curve])}"""
    found = {}
    for fields in rows("edges.tsv"):
        numbers = [float(value) for value in fields[6:]]
        found[read_case(fields[:6])] = (numbers[0], numbers[1], numbers[2:])
    return found


def load_chips():
    """{(case, bends, write error): (median share missed, share 9 chips in 10 stay below)}"""
    found = {}
    for fields in rows("chips.tsv"):
        found[read_case(fields[:6]), fields[6], float(fields[7])] = (float(fields[8]), float(fields[9]))
    return found


def add_row(name, columns, values):
    """Adds a row to a table of results; the table gets its header when it is new."""
    path = RESULTS / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text("\t".join(columns) + "\n")
    assert len(values) == len(columns)
    with path.open("a") as table:
        table.write("\t".join(value if isinstance(value, str) else repr(value) for value in values) + "\n")


def store_edge(case, joules, largest, shares):
    assert len(shares) == CURVES
    add_row("edges.tsv", EDGE_COLUMNS, (*case, joules, largest, *shares))


def store_chips(case, bends, write_error, median, ninth):
    add_row("chips.tsv", CHIP_COLUMNS, (*case, bends, write_error, median, ninth))


def store_resistances(case, sign, level, resistance):
    """resistance: [curve, cell] in ohm; sign and level: [cell]."""
    for curve in range(len(resistance)):
        for cell in range(len(sign)):
            wire = "plus" if sign[cell] > 0 else "minus"
            add_row("resistances.tsv", RESISTANCE_COLUMNS,
                    (*case, curve + 1, cell + 1, wire, float(level[cell]), float(resistance[curve, cell])))
