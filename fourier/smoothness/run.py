"""Trains the networks. Finished files are skipped, so a run can stop at any time and continue.

    python smoothness/run.py choose                     stage one: all 29 architectures, on the members for choosing. A file tuned for
                                                        fewer budgets is continued: only the rates that are missing are trained
    python choose.py                                    keeps the winners, the tied and the local winners of each kind in each family
    python smoothness/run.py measure                    stage two: the kept networks, on new members
    python compare.py                                   the values and the tests of the figure

    ... --list                                          what is left
    ... --until 21.5                                    starts nothing that would end after 21:30
    ... --engine generic                                any computer; without it, the graphics card of an Apple computer
    ... --engine generic --part 2/8                     the second of 8 equal parts, for 8 computers

One file for each network and 20 members: results/<stage>/alpha_<alpha>/members_<first>-<last>/<network>.npz
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]                 # the study, and the repository for common/

from smoothness.models import model, models                             # noqa: E402
import numpy as np                                                      # noqa: E402

from smoothness.protocol import BUDGETS, run_model, save, tune_model    # noqa: E402

RESULTS, WINNERS = HERE.parent / 'results', HERE.parent / 'figures/figure_smoothness/extracted_data/winners.tsv'
FAMILIES = {4: 'Smooth', 2: 'Less smooth', 1: 'Not smooth'}             # alpha: wave k has strength 1 / k^alpha
MEMBERS = {'choose': ((1, 20), (21, 40), (41, 60)),                     # the same numbers in every family; the two stages share none
           'measure': ((201, 220), (221, 240), (241, 260))}


def path_of(stage, alpha, block, network, results=RESULTS):
    return results / stage / f'alpha_{alpha}' / f'members_{block[0]}-{block[1]}' / f'{network.name}.npz'


def unfinished(stage, item, results):
    """No file yet, or (stage one) a file whose edge rule was checked at fewer budgets than now."""
    path = path_of(stage, *item, results)
    if not path.exists():
        return True
    if stage != 'choose':
        return False
    with np.load(path) as r:
        return tuple(r['budgets']) != BUDGETS


def previous(stage, item, results):
    path = path_of(stage, *item, results)
    if stage != 'choose' or not path.exists():
        return {}
    with np.load(path) as r:
        return dict(previous=(r['curves'], r['rates']))


def winners():
    """{alpha: networks chosen in stage one}, from the table that choose.py writes."""
    rows = [line.split('\t') for line in WINNERS.read_text().splitlines()[1:]]
    return {alpha: [model(row[2]) for row in rows if int(row[0]) == alpha] for alpha in FAMILIES}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=tuple(MEMBERS))
    parser.add_argument('--engine', choices=('laptop', 'generic'), default='laptop')
    parser.add_argument('--until', type=float, default=24, help='hour of the day, for example 21.5')
    parser.add_argument('--results', type=Path, default=RESULTS, help='where the files are written')
    parser.add_argument('--part', default='1/1', help='for example 2/8')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    if args.stage == 'measure':
        assert WINNERS.exists(), 'run stage one and choose.py first'
    networks = {alpha: models() for alpha in FAMILIES} if args.stage == 'choose' else winners()
    train = tune_model if args.stage == 'choose' else run_model
    part, parts = (int(v) for v in args.part.split('/'))
    everything = [(alpha, block, network) for alpha in FAMILIES for block in MEMBERS[args.stage] for network in networks[alpha]]
    waiting = [item for item in everything[part - 1::parts] if unfinished(args.stage, item, args.results)]
    print(f'{len(waiting)} of {len(everything[part - 1::parts])} files are left')
    longest = 0
    for i, (alpha, block, network) in enumerate([] if args.list else waiting):
        now, begin = datetime.now(), time.time()
        if now.hour + now.minute / 60 + longest / 3600 > args.until:
            print(f'Stopped, {len(waiting) - i} are left: give the same command again.')
            break
        save(path_of(args.stage, alpha, block, network, args.results),
             train(network, alpha, range(block[0], block[1] + 1), args.engine, **previous(args.stage, (alpha, block, network), args.results)))
        longest = max(longest, time.time() - begin)
        print(f'{now:%H:%M} {i + 1}/{len(waiting)}  alpha {alpha} members {block[0]}-{block[1]} {network.name}: {time.time() - begin:.0f} s', flush=True)
