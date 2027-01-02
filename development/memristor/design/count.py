"""Memristors, amplifiers and energy of one answer against the number of inputs: the network of cells against a
standard network built from the same memristors. Nothing is trained here: these are counts, multiplied by energies.

The problem has the form that suits the network of cells: every input goes through its own curve, and the curves are
added in SUMS hidden sums, which feed one output.

    cells       an edge for every input and sum, and for every sum and output; CELLS cells an edge; one amplifier
                for each sum and each output
    standard    a crossbar with a pair of memristors for each weight and one amplifier for each unit. It is given as
                many first-layer units as it has inputs and no further layer.

Energies
    a weight      published, from the same measured device: Joksas et al., Advanced Science 2022 (arXiv 2112.06887),
                  equation 11: 2 operations a weight, read pulses of 50 ns, and 381 (high-resistance states, their
                  training with regularisation) or 0.715 (low-resistance states, standard training) million million
                  operations a second for each watt. Crossbar only.
    an edge       computed in this study: one read of a trained edge (results/edges.tsv)
    an amplifier  1.4 pJ. ASSUMED: a design figure (a stage of 1 pF at 1 V), not a measurement. The tables give
                  memristors and amplifiers apart, so that another figure can be put in.
"""
from development.memristor.design.protocol import KEPT, VOLTS, load_edges

SUMS = 2
OUTPUTS = 1
INPUTS = (16, 64, 256, 1024)
CELLS = 2 * KEPT[0] * KEPT[1]                   # cells of an edge
WEIGHT_HIGH = 2 / 381e12                        # joules for one weight, memristors in high-resistance states
WEIGHT_LOW = 2 / 0.715e12                       # the same in low-resistance states
AMPLIFIER = 1.4e-12                             # joules for one amplifier
SMOOTH = 4                                      # the read of an edge is that of the smooth family


def edge_read(kind, volts):
    """Joules of one read of the stored edge of this kind and input range (16 cells, ideal diode)."""
    return load_edges()[kind, SMOOTH, volts, 1.0, *KEPT][0]


def network_of_cells(inputs, read):
    """Memristors, amplifiers and joules of one answer."""
    edges = inputs * SUMS + SUMS * OUTPUTS
    amplifiers = SUMS + OUTPUTS
    return edges * CELLS, amplifiers, edges * read + amplifiers * AMPLIFIER


def standard_network(inputs, weight):
    """Memristors, amplifiers and joules of one answer."""
    units = inputs
    weights = inputs * units + units * OUTPUTS
    amplifiers = units + OUTPUTS
    return 2 * weights, amplifiers, weights * weight + amplifiers * AMPLIFIER


def main():
    read = edge_read("diode and memristor", 0.5)
    print(f"{SUMS} sums, {OUTPUTS} output, {CELLS} cells an edge. One read of an edge {read * 1e15:.1f} fJ (diode and "
          f"measured memristor, input as 0 to 0.5 V);\none weight {WEIGHT_HIGH * 1e15:.2f} fJ (high-resistance "
          f"states) or {WEIGHT_LOW * 1e12:.2f} pJ (low-resistance states); one amplifier {AMPLIFIER * 1e12:.1f} pJ\n")
    print(f"{'inputs':>6}  {'network':<42}{'memristors':>11}{'amplifiers':>12}{'energy, pJ':>14}"
          f"{'times the cells':>17}")
    for inputs in INPUTS:
        networks = {"cells": network_of_cells(inputs, read),
                    "standard, high-resistance states": standard_network(inputs, WEIGHT_HIGH),
                    "standard, low-resistance states": standard_network(inputs, WEIGHT_LOW)}
        cells = networks["cells"][2]
        for name, (memristors, amplifiers, joules) in networks.items():
            print(f"{inputs:>6,}  {name:<42}{memristors:>11,}{amplifiers:>12,}{joules * 1e12:>14,.1f}"
                  f"{joules / cells:>17,.1f}")
    print("\nEnergy of the standard network (high-resistance states) over that of the cells, for each stored edge:")
    print(f"{'edge':<42}{'one read, fJ':>13}" + "".join(f"{inputs:>8,}" for inputs in INPUTS) + "  inputs")
    for volts in VOLTS:
        for kind in ("diode and resistor", "diode and memristor"):
            read = edge_read(kind, volts)
            leads = ""
            for inputs in INPUTS:
                leads += f"{standard_network(inputs, WEIGHT_HIGH)[2] / network_of_cells(inputs, read)[2]:>8.1f}"
            print(f"{kind + f', input as 0 to {volts:g} V':<42}{read * 1e15:>13.1f}{leads}")
