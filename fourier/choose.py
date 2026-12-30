"""Stage one: choose the architectures of each kind of network (PhyKAN, additive, standard) that go to stage two, in
each family of functions, from validation errors only.

At every budget, for every candidate and every member of the family, the learning rate with the lowest median validation
error by that budget is used. (One run of 10,000 iterations gives the validation error at every shorter budget.) The
candidate with the lowest geometric mean over the members is the best of its kind at that budget. Every other candidate
of the same kind that is not significantly different from it is kept too (paired sign-flip test, Holm correction over
the candidates of that kind, p >= 0.05).

    winner   the best at 10,000
    tied     not significantly different from the winner at 10,000
    local    not kept at 10,000, but the best or tied at a shorter budget

All three go to stage two. The list is fixed here, before any test data is used.

    python choose.py [results]

It writes two tables to figures/figure_smoothness/extracted_data/: candidates.tsv (all of them, at every budget) and
winners.tsv (the ones kept).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))         # the repository, for common/

import numpy as np                                                          # noqa: E402

from common.stats import holm, paired_comparison                            # noqa: E402
from smoothness.models import KINDS, category, kind, models                 # noqa: E402
from smoothness.protocol import BUDGETS, LADDER, RATES                      # noqa: E402
from smoothness.run import FAMILIES, MEMBERS, RESULTS, path_of              # noqa: E402
from smoothness.training import CHECK_EVERY                                 # noqa: E402

DATA = HERE / "figures" / "figure_smoothness" / "extracted_data"
SIGNIFICANT = 0.05
SMALLEST_P = 1e-5                            # the sign-flip test draws 100,000 random flips: p cannot be smaller

CANDIDATE_COLUMNS = ["alpha", "category", "architecture", "parameters", "budget", "members", "validation_error",
                     "p_holm_against_best", "kept", "members_best_rate_at_edge"]
WINNER_COLUMNS = ["alpha", "category", "architecture", "validation_error", "role", "kept_at"]


def write_table(name, columns, rows):
    """One line per row, the values separated by tabs."""
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join(str(value) for value in row))
    (DATA / name).write_text("\n".join(lines) + "\n")


def median_errors(curves, budget):
    """Median over the networks of one rate of the lowest validation error by this budget. Array [rate]."""
    curves = curves[..., :budget // CHECK_EVERY]
    # A network that diverged counts as infinite.
    lowest = np.where(np.isfinite(curves), curves, np.inf).min(axis=-1)
    medians = np.median(lowest, axis=-1)
    return np.where(np.isnan(medians), np.inf, medians)


def error_at_best_rate(curves, rates, budget):
    """Median validation error of the 25 networks at the best rate by this budget, and whether that rate is at the edge
    of the rates that were run.

    The search starts with the six usual rates and takes the next one only while the best is at the edge, so that every
    candidate gets the same search."""
    places = [LADDER.index(float(rate)) for rate in rates]       # in LADDER neighbouring rates are next to each other
    medians = np.full(len(LADDER), np.inf)
    medians[places] = median_errors(curves, budget)
    was_run = np.isfinite(medians)
    low, high = LADDER.index(RATES[0]), LADDER.index(RATES[-1])
    while True:
        best = low + int(medians[low:high + 1].argmin())
        if best == low:
            beyond = low - 1
        elif best == high:
            beyond = high + 1
        else:
            return medians[best], False
        if not (0 <= beyond < len(LADDER) and was_run[beyond]):
            return medians[best], True                           # the next rate was not run: this budget needs it
        low, high = min(low, beyond), max(high, beyond)


def validation(results, alpha, network, blocks):
    """Logarithm of the error of each member [member, budget], and the number of members whose best rate is at the edge,
    at each budget."""
    errors, at_edge = [], []
    for block in blocks:
        with np.load(path_of("choose", alpha, block, network, results)) as stored:
            all_curves, rates = stored["curves"], stored["rates"]
        for curves in all_curves:                                # one member of the family
            found = [error_at_best_rate(curves, rates, budget) for budget in BUDGETS]
            errors.append([error for error, _ in found])
            at_edge.append([edge for _, edge in found])
    return np.log(np.array(errors, dtype=float)), np.array(at_edge, dtype=int).sum(axis=0)


def compare_with_best(errors):
    """The candidates of one kind at one budget, from the best to the worst, and the corrected p of each against the
    best (1 for the best itself). errors: {candidate: logarithm of the error of each member}."""
    order = sorted(errors, key=lambda network: errors[network].mean())
    best = order[0]
    p_values = []
    for network in order[1:]:
        p_values.append(max(paired_comparison(errors[network], errors[best])["p"], SMALLEST_P))
    corrected = holm(p_values) if p_values else []
    return order, [1.0, *corrected]


def choose_kind(alpha, found):
    """The candidates of one kind in one family. found: {candidate: what validation() returned}.

    Returns the rows of candidates.tsv, the rows of winners.tsv, and a warning for every kept network whose best rate
    was at the edge."""
    candidates, warnings = [], []
    kept = {}                                                    # network: budgets at which it is the best or tied
    for j, budget in enumerate(BUDGETS):
        errors = {network: member_errors[:, j] for network, (member_errors, _) in found.items()}
        order, p_values = compare_with_best(errors)
        for network, p in zip(order, p_values):
            keep = p >= SIGNIFICANT
            edge = found[network][1][j]
            candidates.append([alpha, category(network), network.name, network.parameters, budget, len(errors[network]),
                               f"{np.exp(errors[network].mean()):.4g}", f"{p:.5f}", "yes" if keep else "", edge])
            if keep:
                kept.setdefault(network, []).append(budget)
            if keep and edge:
                warnings.append(f"alpha {alpha}, {network.name}, {budget}: best rate at the edge for {edge} members")

    longest = BUDGETS[-1]
    final_error = {network: member_errors[:, -1].mean() for network, (member_errors, _) in found.items()}
    winner = min(final_error, key=final_error.get)
    chosen = []
    for network, budgets in kept.items():
        if network == winner:
            role = "winner"
        elif longest in budgets:
            role = "tied"
        else:
            role = "local"
        chosen.append((network, role, budgets))
    place = {"winner": 0, "tied": 1, "local": 2}                 # the order in the table; within a role, the best first
    chosen.sort(key=lambda item: (place[item[1]], final_error[item[0]]))

    winners = []
    for network, role, budgets in chosen:
        winners.append([alpha, category(network), network.name, f"{np.exp(final_error[network]):.4g}", role,
                        ",".join(str(budget) for budget in budgets)])
    return candidates, winners, warnings


def main(results=RESULTS):
    candidates, winners, warnings = [], [], []
    for alpha in FAMILIES:
        for name in KINDS:
            found = {}
            for network in models():
                if kind(network) == name:
                    found[network] = validation(results, alpha, network, MEMBERS["choose"])
            more_candidates, more_winners, more_warnings = choose_kind(alpha, found)
            candidates += more_candidates
            winners += more_winners
            warnings += more_warnings
    write_table("candidates.tsv", CANDIDATE_COLUMNS, candidates)
    write_table("winners.tsv", WINNER_COLUMNS, winners)
    for row in winners:
        print("\t".join(str(value) for value in row))
    if warnings:
        print("\nKept with the best rate at the edge of the rates run (stage one needs the next rate there):")
        print("\n".join(warnings))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(Path(sys.argv[1]))
    else:
        main()
