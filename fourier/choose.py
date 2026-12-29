"""Stage one: the architectures of each kind of network (PhyKAN, additive, standard) that go to stage two, in each family, from validation errors only.

At every budget, for every candidate and member, the learning rate with the lowest median validation error by that budget is used (one run of
10,000 iterations gives the validation error at every shorter budget). The candidate with the lowest geometric mean over the members is the best of
its kind at that budget, and every other candidate of the same kind that is not significantly different from it is kept too (paired sign-flip
test, Holm correction over the candidates of that kind, p >= 0.05).

    winner   the best at 10,000
    tied     not significantly different from the winner at 10,000
    local    not kept at 10,000, but the best or tied at a shorter budget

All three go to stage two. The list is fixed here, before any test data is used.

    python choose.py [results]          writes figures/figure_smoothness/extracted_data/candidates.tsv (all of them, at every budget) and winners.tsv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # the repository, for common/

import numpy as np

from common.stats import holm, paired_comparison
from smoothness.models import KINDS, category, kind, models
from smoothness.protocol import BUDGETS, LADDER, RATES
from smoothness.run import FAMILIES, MEMBERS, RESULTS, path_of
from smoothness.training import CHECK_EVERY

DATA = Path(__file__).resolve().parent / 'figures/figure_smoothness/extracted_data'


def error_at_best_rate(curves, rates, budget):
    """Median validation error of the 25 networks at the best rate by this budget, and whether that rate is at the edge of the rates that were
    run. Starts with the six usual rates and takes the next one only while the best is at the edge, so that every candidate gets the same search."""
    curves = curves[..., :budget // CHECK_EVERY]
    found = np.median(np.where(np.isfinite(curves), curves, np.inf).min(-1), -1)
    found = np.where(np.isnan(found), np.inf, found)
    rates = np.array([LADDER.index(float(rate)) for rate in rates])          # places in LADDER: neighbours are next to each other
    medians = np.full(len(LADDER), np.inf)
    medians[rates] = found
    ran = np.isfinite(medians)
    low, high = (LADDER.index(rate) for rate in (RATES[0], RATES[-1]))
    while True:
        best = low + int(medians[low:high + 1].argmin())
        if best not in (low, high):
            return medians[best], False
        beyond = best - 1 if best == low else best + 1
        if not (0 <= beyond < len(LADDER) and ran[beyond]):
            return medians[best], True                       # the next rate was not run: this budget needs it
        low, high = low - (best == low), high + (best == high)


def validation(results, alpha, network, blocks):
    """Logarithm of the error of each member [member, budget], and the number of members whose best rate is at the edge, at each budget."""
    found = []
    for block in blocks:
        with np.load(path_of('choose', alpha, block, network, results)) as r:
            found += [[error_at_best_rate(curves, r['rates'], b) for b in BUDGETS] for curves in r['curves']]
    found = np.array(found, dtype=float)
    return np.log(found[..., 0]), found[..., 1].sum(0).astype(int)


def main(results=RESULTS, members=lambda alpha: MEMBERS['choose']):
    candidates, chosen, edges = [], [], []
    for alpha in FAMILIES:
        for name in KINDS:
            found = {n: validation(results, alpha, n, members(alpha)) for n in models() if kind(n) == name}
            kept = {}                                                            # network: budgets at which it is the best or tied
            for j, b in enumerate(BUDGETS):
                errors = {n: e[:, j] for n, (e, _) in found.items()}
                order = sorted(errors, key=lambda n: errors[n].mean())
                others = [max(paired_comparison(errors[n], errors[order[0]])['p'], 1e-5) for n in order[1:]]          # 100,000 random flips
                for n, p in zip(order, [1.0, *(holm(others) if others else [])]):
                    keep, edge = p >= 0.05, found[n][1][j]
                    candidates.append(f'{alpha}\t{category(n)}\t{n.name}\t{n.parameters}\t{b}\t{len(errors[n])}\t{np.exp(errors[n].mean()):.4g}'
                                      f'\t{p:.5f}\t{"yes" if keep else ""}\t{edge}')
                    if keep:
                        kept.setdefault(n, []).append(b)
                        if edge:
                            edges.append(f'alpha {alpha}, {n.name}, {b}: best rate at the edge for {edge} members')
            last = BUDGETS[-1]
            winner = min(found, key=lambda n: found[n][0][:, -1].mean())
            for n, budgets in sorted(kept.items(), key=lambda item: (item[0] != winner, last not in item[1], found[item[0]][0][:, -1].mean())):
                role = 'winner' if n == winner else 'tied' if last in budgets else 'local'
                chosen.append(f'{alpha}\t{category(n)}\t{n.name}\t{np.exp(found[n][0][:, -1].mean()):.4g}\t{role}\t{",".join(map(str, budgets))}')
    write = lambda name, head, rows: (DATA / name).write_text('\n'.join([head, *rows]) + '\n')
    write('candidates.tsv', 'alpha\tcategory\tarchitecture\tparameters\tbudget\tmembers\tvalidation_error\tp_holm_against_best\tkept'
                            '\tmembers_best_rate_at_edge', candidates)
    write('winners.tsv', 'alpha\tcategory\tarchitecture\tvalidation_error\trole\tkept_at', chosen)
    print('\n'.join(chosen))
    if edges:
        print('\nKept with the best rate at the edge of the rates run (stage one needs the next rate there):\n' + '\n'.join(edges))


if __name__ == '__main__':
    main(*(Path(folder) for folder in sys.argv[1:2]))
