"""Every table of the study, from the stored results. Nothing is trained or fitted. Press Run, or:
python development/memristor/design/tables.py

1  The count: memristors, amplifiers and energy of one answer                                count.py
2  The measured memristor: the fitted law in its two groups of states                        data/devices.tsv
3  How many cells an edge needs: diodes and plain resistors                                  results/edges.tsv
4  The measured memristor in the cell, and alone                                             results/edges.tsv
5  Chips whose devices differ from the plan                                                  results/chips.tsv
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))        # the repository

from development.memristor.design import count                      # noqa: E402
from development.memristor.design.curves import FAMILIES            # noqa: E402
from development.memristor.design.devices import (bend_trend, column, conductance_ratio,   # noqa: E402
                                                  conductance_trend, groups, states)
from development.memristor.design.edge import KINDS                 # noqa: E402
from development.memristor.design.protocol import (BENDS, IDEALITIES, KEPT, LAYOUTS, MEASURED_FAMILIES,  # noqa: E402
                                                   VOLTS, WRITE_ERRORS, load_chips, load_edges)


def title(words):
    print("\n" + "=" * 110 + "\n" + words + "\n" + "=" * 110)


def devices_table():
    found = states()
    print(f"{len(found)} states kept. Law: I = c V exp(b sqrt(V)), fitted up to 0.5 V; resistance R read at 0.1 V.")
    for name, group in groups(found).items():
        resistance, bend = column(group, "resistance_at_0.1V"), column(group, "b")
        b0, b1, scatter = bend_trend(group)
        slope, intercept = conductance_trend(group)
        ratio = conductance_ratio(group)
        print(f"\n{name}: {len(group)} states, {resistance.min():,.0f} to {resistance.max():,.0f} ohm")
        print(f"  bend b: {bend.min():.2f} to {bend.max():.2f}, median {np.median(bend):.2f}; trend b = {b0:.2f} + "
              f"{b1:.2f} ln R, scatter about it {scatter:.2f}")
        print(f"  conductance at 0.5 V over conductance at 0.25 V: {ratio.min():.2f} to {ratio.max():.2f}, median "
              f"{np.median(ratio):.2f}")
        print(f"  ln c = {slope:.2f} ln R + {intercept:.2f}   (a plain conductance would give -1 and 0)")
        print(f"  median misfit of the law: {100 * np.median(column(group, 'misfit')):.1f}% of the mean current")


def cells_table(edges):
    """Share of the variance missed (median of the 6 curves) and energy of a read, for each layout and diode."""
    for ideality in IDEALITIES:
        print(f"\ndiode of ideality {ideality:g}; input as 0 to 1 V")
        print(f"{'levels':>6}{'on a wire':>11}{'cells':>7}" + "".join(f"{name:>14}" for name in FAMILIES.values())
              + f"{'fJ a read':>13}")
        for levels, on_a_wire in LAYOUTS:
            row = f"{levels:>6}{on_a_wire:>11}{2 * levels * on_a_wire:>7}"
            for alpha in FAMILIES:
                row += f"{np.median(edges['diode and resistor', alpha, 1.0, ideality, levels, on_a_wire][2]):>14.4f}"
            joules = edges["diode and resistor", 4, 1.0, ideality, levels, on_a_wire][0]
            print(row + f"{joules * 1e15:>13.1f}")


def measured_table(edges):
    """The three kinds of edge with 16 cells: share missed (median of the 6 curves), energy and current."""
    for volts in VOLTS:
        print(f"\ninput as 0 to {volts:g} V; 16 cells")
        print(f"{'kind':<22}" + "".join(f"{FAMILIES[alpha]:>14}" for alpha in MEASURED_FAMILIES)
              + f"{'fJ a read':>13}{'largest current, uA':>22}")
        for kind in KINDS:
            row = f"{kind:<22}"
            for alpha in MEASURED_FAMILIES:
                row += f"{np.median(edges[kind, alpha, volts, 1.0, *KEPT][2]):>14.4f}"
            joules, largest, _ = edges[kind, 4, volts, 1.0, *KEPT]
            print(row + f"{joules * 1e15:>13.1f}{largest * 1e6:>22.2f}")


def chips_table(chips):
    """Median share missed over 200 chips; in brackets the share that 9 chips in 10 stay below."""
    for volts in VOLTS:
        for alpha in MEASURED_FAMILIES:
            print(f"\n{FAMILIES[alpha]} curves, input as 0 to {volts:g} V")
            print(f"{'resistances written within':<28}" + "".join(f"{100 * error:>21.0f}%" for error in WRITE_ERRORS))
            for bends in BENDS:
                row = f"{'bends ' + bends:<28}"
                for error in WRITE_ERRORS:
                    median, ninth = chips[("diode and memristor", alpha, volts, 1.0, *KEPT), bends, error]
                    row += f"{median:.4f} ({ninth:.4f})".rjust(22)
                print(row)


def main():
    edges, chips = load_edges(), load_chips()
    title("1  The count: memristors, amplifiers and energy of one answer")
    count.main()
    title("2  The measured memristor")
    devices_table()
    title("3  How many cells an edge needs: diodes and plain resistors. Share of the variance missed")
    cells_table(edges)
    title("4  The measured memristor in the cell, and alone. Share of the variance missed")
    measured_table(edges)
    title("5  Chips whose devices differ from the plan: edges of diodes and memristors. Share of the variance missed")
    chips_table(chips)


if __name__ == "__main__":
    main()
