"""The measured memristor: the states fitted by fit_devices.py (data/devices.tsv), their two groups and the trend of
the bend.

A state is one setting of the device. Its current follows   I = c V exp(b sqrt(V)):
    c   conductance at small voltage, in siemens
    b   the bend, per square root of a volt; b = 0 is a plain resistor
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
COLUMNS = ("resistance_at_0.1V", "c", "b", "misfit", "measured_to", "law_over_measured_at_1V")
RATIO = 5.0                                     # a group spans a factor of 5 in resistance


def states():
    """The fitted states, from the lowest resistance to the highest. Each is a dictionary with the COLUMNS."""
    found = []
    for line in (DATA / "devices.tsv").read_text().splitlines()[1:]:
        state = {}
        for name, value in zip(COLUMNS, line.split("\t")):
            state[name] = float(value) if value else None
        found.append(state)
    return found


def groups(found):
    """The two groups of the paper that used the data: from the lowest resistance up to 5 times it, and from the
    highest resistance down to a fifth of it."""
    lowest = found[0]["resistance_at_0.1V"]
    highest = found[-1]["resistance_at_0.1V"]
    low = [state for state in found if state["resistance_at_0.1V"] <= lowest * RATIO]
    high = [state for state in found if state["resistance_at_0.1V"] >= highest / RATIO]
    return {"low resistance": low, "high resistance": high}


def column(group, name):
    return np.array([state[name] for state in group])


def bend_trend(group):
    """b = b0 + b1 ln R over the states of a group: b0, b1, and the scatter of b about this line."""
    log_r = np.log(column(group, "resistance_at_0.1V"))
    b = column(group, "b")
    b1, b0 = np.polyfit(log_r, b, 1)
    scatter = np.std(b - (b0 + b1 * log_r))
    return float(b0), float(b1), float(scatter)


def conductance_trend(group):
    """ln c = slope ln R + intercept over the states of a group. A plain conductance would give -1 and 0."""
    slope, intercept = np.polyfit(np.log(column(group, "resistance_at_0.1V")), np.log(column(group, "c")), 1)
    return float(slope), float(intercept)


def conductance_ratio(group):
    """Conductance at 0.5 V over conductance at 0.25 V, for each state: 1 for a plain resistor."""
    return np.exp(column(group, "b") * (np.sqrt(0.5) - np.sqrt(0.25)))
