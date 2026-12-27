"""Do the laptop engine and the generic engine train the same networks?

    python smoothness/checks/engines.py                         all models, check 1
    python smoothness/checks/engines.py --only phykan           only models whose name starts with this
    python smoothness/checks/engines.py --protocol <name>       check 2 for one model

1  short runs   the first gradient, and the weights and the validation error after 100 steps, against the generic engine in double precision.
                Rounding differences grow during training, so the yardstick is the generic engine in single precision: the laptop engine
                passes if it is about as close to the double-precision result as that. ReLU has a corner at zero: when rounding puts one
                point on the other side of it, a run takes a slightly different path. For ReLU the least affected quarter of the starts is
                compared; a wrong formula would affect all of them.
2  protocol     the whole protocol at a budget of 500 on one function, with both engines: the same learning rate must be chosen, and the 25
                new networks must reach the same errors, up to rounding (Mann-Whitney test).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[3])]     # the study, and the repository

import numpy as np                                                          # noqa: E402
import torch                                                                # noqa: E402
from scipy.stats import mannwhitneyu                                        # noqa: E402

from smoothness.functions import Function, training_data                    # noqa: E402
from smoothness.models import model, models                         # noqa: E402
from smoothness.protocol import run_model                                   # noqa: E402
from smoothness.training import generic, laptop                             # noqa: E402

STARTS, RATE, STEPS = 5, 0.003, 100             # at most generic.BATCH starts: then it needs no other processes
ALLOWED, ROUNDING = 10, 1e-6                    # times the yardstick, or this relative difference


def distance(a, b, share):
    """Relative difference from b, median over the starts (or another quantile). Two zero gradients agree."""
    a, b = a.reshape(len(a), -1), b.reshape(len(b), -1)
    difference, size = np.linalg.norm(a - b, axis=1), np.linalg.norm(b, axis=1)
    return float(np.quantile(np.divide(difference, size, out=np.where(difference > 0, np.inf, 0.0), where=size > 0), share))


def check_short(network):
    data, which = [training_data(Function(5, 4, 900))], [0] * STARTS        # a function that the study does not use
    starts, share = np.array([network.start(s).numpy() for s in range(STARTS)]), 0.25 if network.unit == 'relu' else 0.5

    def measure(engine, **options):
        run = engine.train(network, data, which, starts, [RATE] * STARTS, STEPS, **options)
        return engine.gradient(network, data, which, starts, **options), run.last, run.curve

    exact = measure(generic, dtype=torch.float64)
    yardstick, found = ([distance(a, b, share) for a, b in zip(measure(engine), exact)] for engine in (generic, laptop))
    ok = all(f <= max(ALLOWED * y, ROUNDING) for f, y in zip(found, yardstick))
    show = lambda values: ' '.join(f'{v:.0e}' for v in values)
    print(f'{network.name:45} generic {show(yardstick)}   laptop {show(found)}   {"ok" if ok else "FAIL"}', flush=True)
    return ok


def check_protocol(network):
    found = {}
    for engine in ('laptop', 'generic'):
        begin = time.time()
        found[engine] = run_model(network, 4, [1], engine, budgets=(500,))
        trained = found[engine]['curves'][..., 0].size + found[engine]['test'].size
        print(f'{network.name} {engine}: rate {found[engine]["rates"][found[engine]["chosen"][0, 0]]:g}, median test error '
              f'{np.median(found[engine]["test"][0, 0]):.4g}, {trained} networks in {time.time() - begin:.0f} s', flush=True)
    a, b = found['laptop'], found['generic']
    p = mannwhitneyu(a['test'][0, 0], b['test'][0, 0]).pvalue
    print(f'  p {p:.2f}')
    return a['rates'][a['chosen'][0, 0]] == b['rates'][b['chosen'][0, 0]] and p > 0.05


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--only', default='')
    parser.add_argument('--protocol', nargs='+', metavar='MODEL')
    args = parser.parse_args()
    if args.protocol:
        passed = [check_protocol(model(name)) for name in args.protocol]
    else:
        torch.set_num_threads(1)
        print('relative difference from double precision: first gradient, weights and validation error after 100 steps')
        passed = [check_short(network) for network in models() if network.name.startswith(args.only)]
    print('ALL CHECKS PASSED' if all(passed) else 'SOME CHECKS FAILED')
    sys.exit(not all(passed))
