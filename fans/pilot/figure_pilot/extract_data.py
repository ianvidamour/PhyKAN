"""Collects the pilot's stored results into two tables in extracted_data/. Nothing is trained.

    share_missed.tsv    one line for every network trained and every moment it was tested
    chosen.tsv          what was chosen on the tuning sets: squared or plain units, the learning rate, and how each
                        network learned again after the drift

The results were stored by fans_fair.py (results/fans_fair_0.02.pkl and fans_fair_0.01.pkl).
Press Run, or: python fans/pilot/figure_pilot/extract_data.py
"""
import csv
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
DAMPINGS = {"0.02": 2, "0.01": 1}               # the name in the stored file: damping in percent
# the name in the stored file: the name of the network here, and its number of parameters
NETWORKS = {"PhyKAN 55": ("PhyKAN", 55),
            "PhyKAN 109": ("PhyKAN", 109),
            "Additive sigmoid 109": ("Additive sigmoid", 109),
            "Standard sigmoid 105": ("Standard sigmoid", 105),
            "Standard SiLU 105": ("Standard SiLU", 105),
            "Table 109": ("Table", 109),
            "Table 235": ("Table", 235),
            "Formula, old places known": ("Known formula", "")}
# the six moments of a test, in the order of the stored columns: before the drift, and after it with this many new
# readings
MOMENTS = ("before", 0, 50, 100, 200, 400)
NEW_READINGS = (50, 100, 200, 400)
FIRST_TEST_SET = 4                              # the test sets are 4 to 23; sets 1 to 3 chose the settings


def write(name, lines):
    with open(HERE / "extracted_data" / name, "w", newline="") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerows(lines)


def main():
    missed = [("damping_percent", "network", "parameters", "test_set", "start", "readings_after_drift", "share_missed")]
    chosen = [("damping_percent", "network", "parameters", "units", "learning_rate", "readings_after_drift",
               "relearned", "relearning_rate", "relearning_steps")]
    for file_name, damping in DAMPINGS.items():
        with open(RESULTS / f"fans_fair_{file_name}.pkl", "rb") as f:
            values, first_choice, relearning_choice = pickle.load(f)
        for stored_name, (network, parameters) in NETWORKS.items():
            table = values[stored_name]                     # [test set, start, moment]
            assert table.shape[0] == 20 and table.shape[2] == len(MOMENTS), stored_name
            for set_place in range(table.shape[0]):
                for start in range(table.shape[1]):
                    for moment, value in zip(MOMENTS, table[set_place, start]):
                        if not np.isnan(value):             # a table and the formula have no value at some moments
                            missed.append((damping, network, parameters, FIRST_TEST_SET + set_place, start + 1,
                                           moment, f"{value:.6g}"))
            if stored_name in first_choice:
                (_, _, squared), rate = first_choice[stored_name]
                for readings in NEW_READINGS:
                    way, relearning_rate, steps = relearning_choice[stored_name, readings]
                    chosen.append((damping, network, parameters, "squared" if squared else "plain", f"{rate:g}",
                                   readings, "every parameter" if way == "all" else "only the places",
                                   f"{relearning_rate:g}", steps))
    write("share_missed.tsv", missed)
    write("chosen.tsv", chosen)
    print(len(missed) - 1, "values,", len(chosen) - 1, "choices")


if __name__ == "__main__":
    main()
