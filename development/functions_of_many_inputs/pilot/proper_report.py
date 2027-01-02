"""Tables of the finished cells of proper.py. Read-only.    python proper_report.py [versions]

Every number is a share of the function's variance that is missed on the test points (1 = no better than the mean).
For one function, a network's error is the median of its 10 measured starts. A cell of a table is the median of that
over the functions, with the number of functions behind it.

    1. the errors
    2. how reliably each network trains: the share of all starts within a factor 3 of that network's own best start on
       the same function
    3. what one would keep in practice: the start with the lowest validation error, its test error
    4. PhyKAN against each other network on the same functions: the ratio of errors (geometric mean; below 1 the PhyKAN
       is better) and in how many functions it is better
    "versions": which version of each network was chosen, and how often
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from proper import KINDS, RESULTS

ROWS = ("PhyKAN", "PhyKAN, as in the repository", "Additive", "Additive, as in the repository", "Fixed peaks", "Standard")

cells = defaultdict(list)
for file in sorted(RESULTS.glob("*.json")):
    result = json.loads(file.read_text())
    if result["finished"]:
        cells[result["kind"], result["inputs"]].append(result)
sizes = sorted({D for _, D in cells})
head = f"{'inputs':34}" + "".join(f"{D:>14}" for D in sizes)


def table(title, value, form):
    """value(result, row) gives one number for a function; a cell is the median over the functions."""
    print(f"\n{title}\n{head}")
    for row in ROWS:
        line = f"{row:34}"
        for D in sizes:
            found = [value(result, row) for result in cells.get((kind, D), [])]
            line += f"{'':>14}" if not found else f"{form(np.median(found)):>11} {len(found):<2}"
        print(line)


def median_error(result, row):
    return np.median(result["measured"][row]["test"])


def reliable(result, row):
    test = np.array(result["measured"][row]["test"])
    return np.mean(test <= 3 * test.min())


def kept(result, row):
    measured = result["measured"][row]
    return measured["test"][int(np.argmin(measured["validation"]))]


for kind in KINDS:
    if not any(key[0] == kind for key in cells):
        continue
    shares = [result["table_share"] for D in sizes for result in cells.get((kind, D), [])]
    print(f"\n\n======== {kind}        a table per input explains {100 * min(shares):.0f} to {100 * max(shares):.0f}% of the variance")
    table("1. error, median start", median_error, lambda v: f"{v:.4f}")
    table("2. share of starts within a factor 3 of the network's best start", reliable, lambda v: f"{100 * v:.0f}%")
    table("3. error of the start with the lowest validation error", kept, lambda v: f"{v:.4f}")
    print(f"\n4. PhyKAN's error over the other's (geometric mean), and functions where the PhyKAN is better\n{head}")
    for row in ROWS[2:]:
        line = f"{'against ' + row:34}"
        for D in sizes:
            ratios = [median_error(result, "PhyKAN") / median_error(result, row) for result in cells.get((kind, D), [])]
            line += f"{'':>14}" if not ratios else f"{np.exp(np.mean(np.log(ratios))):>8.2f} {sum(r < 1 for r in ratios)}/{len(ratios):<2}"
        print(line)
    if len(sys.argv) > 1:
        print("\nversions chosen")
        for row in ("PhyKAN", "Additive", "Fixed peaks", "Standard"):
            for D in sizes:
                chosen = Counter(result["measured"][row]["version"] for result in cells.get((kind, D), []))
                if chosen:
                    print(f"  {row:12} {D:>3} inputs   " + ";  ".join(f"{version}: {count}" for version, count in chosen.most_common()))
