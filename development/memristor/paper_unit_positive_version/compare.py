"""Stage two: the kept memristor networks against every network kept in the Fourier study, on the same new functions.

The error on a function is the median test error of 25 new networks. At each budget: paired sign-flip test over the 60
functions on log errors, Holm correction over all comparisons of that budget, as in fourier/compare.py. The results of
the Fourier study are only read.

    python development/memristor/paper_unit/compare.py                 with --positive: the version with positive voltages only

That version is also compared with the first one.

It writes two tables to figures/figure_memristor/extracted_data/: errors.tsv and tests.tsv.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[2] / "fourier")]             # the repository, and the Fourier study

import numpy as np                                                          # noqa: E402

from choose import SMALLEST_P                                               # noqa: E402
from common.stats import holm, paired_comparison                            # noqa: E402
from development.memristor.paper_unit.keep import category, write_table                            # noqa: E402
from development.memristor.paper_unit.run import RESULTS, kept, tables_of                                     # noqa: E402
from smoothness import models as fourier_models                             # noqa: E402
from smoothness.protocol import BUDGETS, LONGER                             # noqa: E402
from smoothness.run import FAMILIES, MEMBERS, path_of                       # noqa: E402
from smoothness.run import RESULTS as FOURIER_RESULTS, winners              # noqa: E402

ALL_BUDGETS = (*BUDGETS, LONGER)
ERROR_COLUMNS = ["alpha", "category", "architecture", "budget", "member", "error"]
TEST_COLUMNS = ["alpha", "memristor", "opponent", "architecture", "budget", "error_divided_by_memristor", "low95",
                "high95", "memristor_better_on", "members", "p_holm"]


def test_errors(results, alpha, network):
    """Median of the new networks, [member, budget]."""
    found = []
    for block in MEMBERS["measure"]:
        with np.load(path_of("measure", alpha, block, network, results)) as stored:
            assert tuple(stored["budgets"]) == ALL_BUDGETS
            found.append(np.median(stored["test"], axis=2))
    return np.concatenate(found)


def category_of(network):
    return category(network.name) if network.filter == "memristor" else fourier_models.category(network)


def test_rows(alpha, memristors, others):
    """Every memristor network against every other network, at every budget. Both: {network: errors}."""
    pairs = [(memristor, other) for memristor in memristors for other in others]
    rows = []
    for j, budget in enumerate(BUDGETS):
        results = [paired_comparison(np.log(others[other][:, j]), np.log(memristors[memristor][:, j]))
                   for memristor, other in pairs]
        p_values = holm([max(result["p"], SMALLEST_P) for result in results])
        for (memristor, other), result, p in zip(pairs, results, p_values):
            ratio, low, high = np.exp([result["mean_difference"], *result["ci95"]])
            rows.append([alpha, memristor.name, category_of(other), other.name, budget, f"{ratio:.4g}",
                         f"{low:.4g}", f"{high:.4g}", result["runs_better"], len(memristors[memristor]), f"{p:.5f}"])
    return rows


def main(positive):
    numbers = [number for first, last in MEMBERS["measure"] for number in range(first, last + 1)]
    error_rows, tests = [], []
    for alpha in FAMILIES:
        memristors = {network: test_errors(RESULTS, alpha, network) for network in kept(positive)[alpha]}
        others = {network: test_errors(FOURIER_RESULTS, alpha, network) for network in winners()[alpha]}
        if positive:
            others |= {network: test_errors(RESULTS, alpha, network) for network in kept()[alpha]}
        for network, errors in memristors.items():
            for number, member_errors in zip(numbers, errors):
                for budget, error in zip(ALL_BUDGETS, member_errors):
                    error_rows.append([alpha, category(network.name), network.name, budget, number, float(error)])
        tests += test_rows(alpha, memristors, others)
    write_table(tables_of(positive), "errors.tsv", ERROR_COLUMNS, error_rows)
    write_table(tables_of(positive), "tests.tsv", TEST_COLUMNS, tests)
    for row in tests:
        if row[4] == BUDGETS[-1]:
            print("\t".join(str(value) for value in row))


if __name__ == "__main__":
    main("--positive" in sys.argv)
