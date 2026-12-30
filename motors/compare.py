"""The tables of the motors study, from the stored results (no training). Press Run, or: python motors/compare.py

A machine set counts once: the mean, over its three starts, of the logarithm of the vibration left. At each size and
noise, the PhyKAN is compared with each other network on the same sets: paired sign-flip test on these logarithms
(common/stats.py), Holm correction over the 18 comparisons. Each repeat has its own tests. When the three repeats are
finished, they are also tested together, over 60 sets.

It writes to results/: errors.tsv (every set), summary.tsv (medians) and tests.tsv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the repository

import numpy as np                                                  # noqa: E402

from common.stats import holm, paired_comparison                    # noqa: E402
from motors.networks import NAMES                                   # noqa: E402
from motors.protocol import (REPEATS, RESULTS, choose_rate, jobs, load, settings,  # noqa: E402
                             starts, test_sets)

ERROR_COLUMNS = ("repeat", "parameters", "noise", "network", "rate", "machine_set", "vibration_left")
SUMMARY_COLUMNS = ("repeats", "parameters", "noise", "network", "machine_sets", "median_left", "quarter_left",
                   "three_quarters_left")
TEST_COLUMNS = ("repeats", "parameters", "noise", "opponent", "left_divided_by_phykan", "low95", "high95",
                "phykan_better_on", "machine_sets", "p_holm")


def read_repeat(repeat):
    """{(name, size, noise): (chosen rate, logarithm of the vibration left on each test set)}, or None if the repeat
    is not finished."""
    done = load(repeat)
    found = {}
    for name, size, noise in settings():
        rate, untried = choose_rate(done, repeat, name, size, noise)
        if untried:
            return None
        wanted = jobs("measure", repeat, name, size, noise, rate)
        if not all(job in done for job in wanted):
            return None
        logs = np.log([done[job][0] for job in wanted])
        found[name, size, noise] = rate, logs.reshape(-1, len(starts("measure", repeat))).mean(axis=1)
    return found


def summary_rows(label, values):
    """values: {(name, size, noise): logarithm of the vibration left on each set}"""
    rows = []
    for name, size, noise in sorted(settings(), key=lambda cell: (cell[1], cell[2])):
        logs = values[name, size, noise]
        low, middle, high = np.exp(np.percentile(logs, (25, 50, 75)))
        rows.append((label, size, noise, name, len(logs), f"{middle:.4f}", f"{low:.4f}", f"{high:.4f}"))
    return rows


def test_rows(label, values):
    cells = [cell for cell in sorted(settings(), key=lambda cell: (cell[1], cell[2])) if cell[0] != NAMES[0]]
    results = [paired_comparison(values[cell], values[NAMES[0], cell[1], cell[2]]) for cell in cells]
    corrected = holm([result["p"] for result in results])
    rows = []
    for (name, size, noise), result, p in zip(cells, results, corrected):
        ratio, low, high = np.exp([result["mean_difference"], *result["ci95"]])
        rows.append((label, size, noise, name, f"{ratio:.3f}", f"{low:.3f}", f"{high:.3f}", result["runs_better"],
                     len(values[name, size, noise]), f"{p:.5f}"))
    return rows


def write_table(name, columns, rows):
    lines = ["\t".join(str(value) for value in row) for row in (columns, *rows)]
    (RESULTS / name).write_text("\n".join(lines) + "\n")


def main():
    errors, summary, tests, finished = [], [], [], []
    for repeat in REPEATS:
        found = read_repeat(repeat)
        if found is None:
            print(f"repeat {repeat} is not finished: left out")
            continue
        for (name, size, noise), (rate, logs) in found.items():
            for number, value in zip(test_sets(repeat), np.exp(logs)):
                errors.append((repeat, size, noise, name, rate, number, f"{value:.5g}"))
        values = {cell: logs for cell, (_, logs) in found.items()}
        finished.append(values)
        summary += summary_rows(repeat, values)
        tests += test_rows(repeat, values)
    if len(finished) == len(REPEATS):
        together = {cell: np.concatenate([values[cell] for values in finished]) for cell in settings()}
        summary += summary_rows("all", together)
        tests += test_rows("all", together)
    write_table("errors.tsv", ERROR_COLUMNS, errors)
    write_table("summary.tsv", SUMMARY_COLUMNS, summary)
    write_table("tests.tsv", TEST_COLUMNS, tests)
    for row in (SUMMARY_COLUMNS, *summary, TEST_COLUMNS, *tests):
        print("\t".join(str(value) for value in row))


if __name__ == "__main__":
    main()
