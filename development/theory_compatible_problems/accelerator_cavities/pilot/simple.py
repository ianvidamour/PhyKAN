"""The simple rivals on the simulated cavities: nothing here is a network, and nothing is trained by descent.

Exploratory folder, 31 December 2026. The rule of the search: before any network, the simple methods.

    Straight line       least squares
    Polynomial          every product of the gradients up to a degree; degree and penalty chosen on validation points
    Table per cavity    one stored curve for each cavity, the curves added (least squares). This is the structure
                        with a memory as the element.
    Stored points       the nearest measured setting, or a plane through the nearest ones
    One at a time       the same number of readings spent differently: each cavity stepped through its range while
                        the others stay at their set points, then one stored curve for each cavity, added
    Boosted trees       small decision trees fitted one after another (up to 1,600 readings; slower beyond)

The polynomial, the table, the stored points and the trees are the code of ../inputs_scaling (rivals.py, trees.py),
used unchanged. Score: the share of the true function's variance that is missed, on 8,192 settings without noise.

Run:    python simple.py run        every stretch, version and number of readings; one file each in results/
        python simple.py run 2      the same for one stretch, to run several side by side
        python simple.py report     table: median of the three stretches
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import rivals                   # noqa: E402    the simple rivals of ../inputs_scaling
import trees                    # noqa: E402

import plant                    # noqa: E402

RESULTS = HERE / "results"
TREES_UP_TO = 1600


def straight_line(parts):
    (x, y), _, (x_test, y_test) = parts
    design = np.column_stack((x, np.ones(len(x))))
    numbers = np.linalg.lstsq(design, y, rcond=None)[0]
    return {"test": rivals.missed(np.column_stack((x_test, np.ones(len(x_test)))) @ numbers, y_test), "numbers": len(numbers)}


def one_cell(number, version, readings):
    file = RESULTS / f"simple_{version}_{number}_{readings}.json"
    if file.exists():
        return json.loads(file.read_text())
    parts, scale = plant.problem(number, version, readings)
    began = time.time()
    found = {"stretch": number, "version": version, "readings": readings,
             "noise": float(1 / scale[1] ** 2),                         # variance of the reading noise, same units
             "Straight line": straight_line(parts),
             "Polynomial": rivals.polynomial(parts),
             "Table per cavity": rivals.table_per_input(parts),
             "Stored points": rivals.stored_points(parts)}
    swept = plant.one_at_a_time(number, version, readings, scale)
    found["One at a time"] = rivals.table_per_input((*swept, parts[2]))
    if readings <= TREES_UP_TO:
        found["Boosted trees"] = trees.boosted(parts, seed=1)
    found["seconds"] = time.time() - began
    file.write_text(json.dumps(found))
    return found


def run(numbers=plant.STRETCHES):
    for readings in plant.READINGS:
        for version in plant.VERSIONS:
            for number in numbers:
                found = one_cell(number, version, readings)
                print(f"{version:6} stretch {number} {readings:5} readings   line {100 * found['Straight line']['test']:6.2f}   "
                      f"polynomial {100 * found['Polynomial']['test']:6.2f}   table {100 * found['Table per cavity']['test']:6.3f}   "
                      f"one at a time {100 * found['One at a time']['test']:6.3f}   {found['seconds']:5.0f} s", flush=True)


def report():
    names = ("Straight line", "Polynomial", "Table per cavity", "One at a time", "Stored points", "Boosted trees")
    for version in plant.VERSIONS:
        print(f"\nVersion '{version}': share of the true function's variance missed, in percent (median of {len(plant.STRETCHES)} stretches)")
        print(f"{'readings':>9} " + " ".join(f"{name:>17}" for name in names) + f" {'noise of a reading':>19}")
        for readings in plant.READINGS:
            cells = [json.loads(f.read_text()) for f in sorted(RESULTS.glob(f"simple_{version}_*_{readings}.json"))]
            if not cells:
                continue
            row = []
            for name in names:
                values = []
                for cell in cells:
                    if name not in cell:
                        continue
                    one = cell[name]
                    values.append(min(one[k]["test"] for k in ("mean", "plane")) if name == "Stored points" else one["test"])
                row.append(f"{100 * np.median(values):17.3f}" if values else f"{'-':>17}")
            print(f"{readings:9} " + " ".join(row) + f" {100 * np.median([c['noise'] for c in cells]):19.3f}")
        cells = [json.loads(f.read_text()) for f in sorted(RESULTS.glob(f"simple_{version}_*_5880.json"))]
        for cell in cells:
            print(f"    stretch {cell['stretch']}, 5,880 readings: polynomial of degree {cell['Polynomial']['degree']} "
                  f"({cell['Polynomial']['fit']}); table with {cell['Table per cavity']['entries']} entries for each cavity")


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    if sys.argv[1] == "run":
        run([int(n) for n in sys.argv[2].split(",")] if len(sys.argv) > 2 else plant.STRETCHES)
    else:
        report()
