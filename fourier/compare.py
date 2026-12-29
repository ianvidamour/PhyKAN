"""Stage two: the performance of the winners on new members, and the significance tests.

The error of a member is the median test error of 25 new networks. The networks are those of winners.tsv: the winners, the tied and the local
winners of stage one. At each budget every kept PhyKAN is compared with every kept network that is not a PhyKAN: paired sign-flip test over the
members on log errors, Holm correction over all comparisons of that budget. The Wilcoxon test is written as a check. A kept network without stage-two runs is named on screen; run `smoothness/run.py measure`.
The longer run of 20,000 iterations is not tested: the architectures were not chosen for it.

    python compare.py [results]         writes figures/figure_smoothness/extracted_data/errors.tsv and tests.tsv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # the repository, for common/

import numpy as np
from scipy.stats import wilcoxon

from choose import DATA
from common.stats import holm, paired_comparison
from smoothness.models import category
from smoothness.protocol import BUDGETS, LONGER
from smoothness.run import MEMBERS, RESULTS, WINNERS, path_of, winners


def test_errors(results, alpha, network, blocks):
    """Median of the new networks, [member, budget]."""
    found = []
    for block in blocks:
        with np.load(path_of('measure', alpha, block, network, results)) as r:
            assert tuple(r['budgets']) == (*BUDGETS, LONGER)
            found.append(np.median(r['test'], axis=2))
    return np.concatenate(found)


def main(results=RESULTS, members=lambda alpha: MEMBERS['measure']):
    lines, tests = [], []
    missing = []
    for alpha, networks in winners().items():
        missing += [f'alpha {alpha}: {n.name}' for n in networks if not all(path_of('measure', alpha, b, n, results).exists() for b in members(alpha))]
        networks = [n for n in networks if f'alpha {alpha}: {n.name}' not in missing]
        errors = {n: test_errors(results, alpha, n, members(alpha)) for n in networks}
        numbers = [number for first, last in members(alpha) for number in range(first, last + 1)]
        for n, found in errors.items():
            lines += [f'{alpha}\t{category(n)}\t{n.name}\t{b}\t{number}\t{float(e)!r}' for number, row in zip(numbers, found) for b, e in zip((*BUDGETS, LONGER), row)]
        phykans = [n for n in networks if n.family == 'phykan']
        others = [n for n in networks if n.family != 'phykan']
        couples = [(phykan, n) for phykan in phykans for n in others]
        for j, b in enumerate(BUDGETS):
            pairs = [(np.log(errors[n][:, j]), np.log(errors[phykan][:, j])) for phykan, n in couples]
            rows = [paired_comparison(*pair) for pair in pairs]
            corrected = holm([max(r['p'], 1e-5) for r in rows])                     # 100,000 random flips: p is at least 1e-5
            check = holm([wilcoxon(x, y).pvalue for x, y in pairs])
            for (phykan, n), r, p, w in zip(couples, rows, corrected, check):
                ratio, low, high = np.exp([r['mean_difference'], *r['ci95']])
                tests.append(f"{alpha}\t{phykan.name}\t{category(n)}\t{n.name}\t{b}\t{ratio:.4g}\t{low:.4g}\t{high:.4g}\t{r['runs_better']}\t{len(numbers)}\t{p:.5f}\t{w:.2g}")
    write = lambda name, head, rows: (DATA / name).write_text('\n'.join([head, *rows]) + '\n')
    write('errors.tsv', 'alpha\tcategory\tarchitecture\tbudget\tmember\terror', lines)
    write('tests.tsv', 'alpha\tphykan\topponent\tarchitecture\tbudget\terror_divided_by_phykan\tlow95\thigh95\tphykan_better_on\tmembers\tp_holm\tp_holm_wilcoxon', tests)
    if missing:
        print('NOT TESTED, no stage-two runs yet (python smoothness/run.py measure):\n' + '\n'.join(missing))


if __name__ == '__main__':
    main(*(Path(folder) for folder in sys.argv[1:2]))
