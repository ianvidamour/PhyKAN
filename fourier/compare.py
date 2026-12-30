"""Stage two: the performance of the kept networks on new members, and the significance tests.

The error of a member is the median test error of 25 new networks. The networks are those of winners.tsv: the winners,
the tied and the local winners of stage one. At each budget every kept PhyKAN is compared with every kept network that
is not a PhyKAN: paired sign-flip test over the members on log errors, Holm correction over all comparisons of that
budget. The Wilcoxon test is written as a check. A kept network without stage-two runs is named on screen; run
`smoothness/run.py measure`. The longer run of 20,000 iterations is not tested: the architectures were not chosen for
it.

    python compare.py [results]

It writes two tables to figures/figure_smoothness/extracted_data/: errors.tsv and tests.tsv.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))         # the repository, for common/

import numpy as np                                                          # noqa: E402
from scipy.stats import wilcoxon                                            # noqa: E402

from choose import SMALLEST_P, write_table                                  # noqa: E402
from common.stats import holm, paired_comparison                            # noqa: E402
from smoothness.models import category                                      # noqa: E402
from smoothness.protocol import BUDGETS, LONGER                             # noqa: E402
from smoothness.run import MEMBERS, RESULTS, path_of, winners               # noqa: E402

ALL_BUDGETS = (*BUDGETS, LONGER)

ERROR_COLUMNS = ["alpha", "category", "architecture", "budget", "member", "error"]
TEST_COLUMNS = ["alpha", "phykan", "opponent", "architecture", "budget", "error_divided_by_phykan", "low95", "high95",
                "phykan_better_on", "members", "p_holm", "p_holm_wilcoxon"]


def is_measured(results, alpha, network):
    """Does the network have all its stage-two runs in this family?"""
    return all(path_of("measure", alpha, block, network, results).exists() for block in MEMBERS["measure"])


def test_errors(results, alpha, network):
    """Median of the new networks, [member, budget]."""
    found = []
    for block in MEMBERS["measure"]:
        with np.load(path_of("measure", alpha, block, network, results)) as stored:
            assert tuple(stored["budgets"]) == ALL_BUDGETS
            found.append(np.median(stored["test"], axis=2))
    return np.concatenate(found)


def error_rows(alpha, errors, numbers):
    """The rows of errors.tsv for one family. numbers: the number of each member."""
    rows = []
    for network, found in errors.items():
        for number, member_errors in zip(numbers, found):
            for budget, error in zip(ALL_BUDGETS, member_errors):
                rows.append([alpha, category(network), network.name, budget, number, float(error)])
    return rows


def test_rows(alpha, errors):
    """The rows of tests.tsv for one family: every PhyKAN against every other network, at every budget."""
    couples = []
    for phykan in errors:
        for other in errors:
            if phykan.family == "phykan" and other.family != "phykan":
                couples.append((phykan, other))
    rows = []
    for j, budget in enumerate(BUDGETS):
        comparisons, p_values, p_wilcoxon = [], [], []
        for phykan, other in couples:
            other_log, phykan_log = np.log(errors[other][:, j]), np.log(errors[phykan][:, j])
            comparison = paired_comparison(other_log, phykan_log)
            comparisons.append(comparison)
            p_values.append(max(comparison["p"], SMALLEST_P))
            p_wilcoxon.append(wilcoxon(other_log, phykan_log).pvalue)
        corrected, corrected_wilcoxon = holm(p_values), holm(p_wilcoxon)
        for i, (phykan, other) in enumerate(couples):
            comparison = comparisons[i]
            ratio, low, high = np.exp([comparison["mean_difference"], *comparison["ci95"]])
            rows.append([alpha, phykan.name, category(other), other.name, budget, f"{ratio:.4g}", f"{low:.4g}",
                         f"{high:.4g}", comparison["runs_better"], len(errors[phykan]), f"{corrected[i]:.5f}",
                         f"{corrected_wilcoxon[i]:.2g}"])
    return rows


def main(results=RESULTS):
    numbers = []                                                 # the number of each member
    for first, last in MEMBERS["measure"]:
        numbers += range(first, last + 1)
    errors_table, tests_table, missing = [], [], []
    for alpha, networks in winners().items():
        errors = {}
        for network in networks:
            if is_measured(results, alpha, network):
                errors[network] = test_errors(results, alpha, network)
            else:
                missing.append(f"alpha {alpha}: {network.name}")
        errors_table += error_rows(alpha, errors, numbers)
        tests_table += test_rows(alpha, errors)
    write_table("errors.tsv", ERROR_COLUMNS, errors_table)
    write_table("tests.tsv", TEST_COLUMNS, tests_table)
    if missing:
        print("NOT TESTED, no stage-two runs yet (python smoothness/run.py measure):")
        print("\n".join(missing))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
    else:
        main()
