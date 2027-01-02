"""Stage two: the error of the kept networks on new data sets, and the significance tests.

The error of a network on a data set is the median, over its 3 new starts, of the mean squared error against the true
positions. At each size the winner of each filter PhyKAN (original, Q) is compared with the winner of every kind without
filters: paired sign-flip test over the data sets on log errors, Holm correction over the comparisons of that size. The
tied architectures are measured and written, not tested: with 10 data sets the smallest possible p is 0.002, and the
correction for all pairs would hide any difference.

    python robot_arm/compare.py

It writes two tables to figures/figure_robot_arm/extracted_data/: errors.tsv and tests.tsv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the repository

import numpy as np                                                  # noqa: E402

from common.stats import holm, paired_comparison                    # noqa: E402
from robot_arm.choose import write_table                            # noqa: E402
from robot_arm.models import SIZES                                  # noqa: E402
from robot_arm.run import DATA_SETS, WINNERS, items_of, path_of     # noqa: E402

FILTERS = ("original", "q")
ERROR_COLUMNS = ["size", "kind", "role", "architecture", "parameters", "data_set", "squared_error", "distance_mm"]
TEST_COLUMNS = ["size", "phykan", "opponent", "error_divided_by_phykan", "low95", "high95", "phykan_better_on",
                "data_sets", "p_holm"]


def roles():
    """{(family, version, hidden layers): winner or tied}."""
    found = {}
    for line in WINNERS.read_text().splitlines()[1:]:
        family, version, layers, *_, role = line.split("\t")
        found[family, version, int(layers)] = role
    return found


def test_rows(size, winners):
    """winners: {model: logarithm of its error on each data set}."""
    pairs = []
    for phykan in winners:
        for other in winners:
            if phykan.version in FILTERS and other.version not in FILTERS:
                pairs.append((phykan, other))
    results = [paired_comparison(winners[other], winners[phykan]) for phykan, other in pairs]
    rows = []
    for (phykan, other), result, p in zip(pairs, results, holm([result["p"] for result in results])):
        ratio, low, high = np.exp([result["mean_difference"], *result["ci95"]])
        rows.append([size, phykan.name, other.name, f"{ratio:.4g}", f"{low:.4g}", f"{high:.4g}", result["runs_better"],
                     len(winners[phykan]), f"{p:.4f}"])
    return rows


def main():
    role_of = roles()
    error_rows, tests = [], []
    for size in SIZES:
        winners = {}
        for item_size, model in items_of("measure"):
            if item_size != size:
                continue
            with np.load(path_of("measure", size, model)) as stored:
                errors = np.median(stored["test"], axis=1)
                distances = np.median(stored["distance"], axis=1)
            role = role_of[model.family, model.version, len(model.hidden)]
            if role == "winner":
                winners[model] = np.log(errors)
            for number, error, distance in zip(DATA_SETS["measure"], errors, distances):
                error_rows.append([size, model.kind, role, model.name, model.parameters, number, f"{error:.5g}",
                                   f"{1000 * distance:.4g}"])
        tests += test_rows(size, winners)
    write_table("errors.tsv", ERROR_COLUMNS, error_rows)
    write_table("tests.tsv", TEST_COLUMNS, tests)
    for row in tests:
        print("\t".join(str(value) for value in row))


if __name__ == "__main__":
    main()
