"""Trains the memristor networks with the protocol of the Fourier smoothness study (fourier/METHODOLOGY.md): the same
functions, points, learning rates, budgets, numbers of starts and rules. The files to press Run on are
run_stage1_choose.py and run_stage2_measure.py.

    python development/memristor/paper_unit/run.py choose              stage one: the 3 architectures, on the functions for choosing
    python development/memristor/paper_unit/run.py measure             stage two: the kept ones, on the functions for measuring

    ... --positive                              the version with positive voltages only (networks.py)
    ... --list                                  what is left
    ... --engine generic                        any computer, slow; without it, the graphics chip of an Apple computer

Finished files are skipped, so a run can stop at any time and continue. One file for each network and 20 functions:
results/<stage>/alpha_<alpha>/members_<first>-<last>/<network>.npz
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOURIER = HERE.parents[2] / "fourier"
sys.path[:0] = [str(HERE.parents[2]), str(FOURIER)]                             # the repository, and the Fourier study

import numpy as np                                                          # noqa: E402

from development.memristor.paper_unit import training                                              # noqa: E402
from development.memristor.paper_unit.networks import model, models                                # noqa: E402
from smoothness.functions import Function                                   # noqa: E402
from smoothness.protocol import (BUDGETS, LADDER, LONGER, STARTS, Trainer, save, train_and_test,        # noqa: E402
                                 tune)
from smoothness.run import FAMILIES, MEMBERS, path_of                       # noqa: E402

RESULTS = HERE / "results"
TABLES = HERE / "figures" / "figure_memristor" / "extracted_data"


def tables_of(positive):
    """The folder with the tables of a version."""
    return TABLES / "positive" if positive else TABLES


def trainer_of(network, alpha, numbers, engine):
    trainer = Trainer(network, [Function(network.inputs, alpha, number) for number in numbers], "generic")
    if engine == "laptop":
        trainer.train = training.train
    return trainer


def tune_model(network, alpha, numbers, engine, budgets=BUDGETS):
    """Stage one. The same content as smoothness.protocol.tune_model."""
    curves, used, chosen = tune(trainer_of(network, alpha, numbers, engine), budgets, STARTS)
    return dict(members=np.array(numbers), rates=np.array(LADDER)[used], budgets=np.array(budgets),
                curves=curves[:, used], chosen=np.searchsorted(used, chosen))


def run_model(network, alpha, numbers, engine, budgets=(*BUDGETS, LONGER)):
    """Stage two. The same content as smoothness.protocol.run_model."""
    trainer = trainer_of(network, alpha, numbers, engine)
    curves, used, chosen = tune(trainer, budgets, STARTS)
    found = [train_and_test(trainer, b, budget, chosen[:, b], STARTS) for b, budget in enumerate(budgets)]
    test, validation, gain = [np.stack(part, axis=1) for part in zip(*found)]
    return dict(members=np.array(numbers), rates=np.array(LADDER)[used], budgets=np.array(budgets),
                curves=curves[:, used], chosen=np.searchsorted(used, chosen), test=test, validation=validation,
                largest_gain=gain)


def kept(positive=False):
    """{alpha: networks kept in stage one}, from the table that keep.py writes."""
    winners = tables_of(positive) / "winners.tsv"
    assert winners.exists(), "run stage one first"
    found = {alpha: [] for alpha in FAMILIES}
    for line in winners.read_text().splitlines()[1:]:
        alpha, _, name = line.split("\t")[:3]
        found[int(alpha)].append(model(name))
    return found


def items_of(stage, positive):
    """Every file of a stage: (alpha, block of members, network)."""
    networks = {alpha: models(positive) for alpha in FAMILIES} if stage == "choose" else kept(positive)
    return [(alpha, block, network) for alpha in FAMILIES for block in MEMBERS[stage] for network in networks[alpha]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=tuple(MEMBERS))
    parser.add_argument("--engine", choices=("laptop", "generic"), default="laptop")
    parser.add_argument("--positive", action="store_true")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    items = items_of(args.stage, args.positive)
    waiting = [item for item in items if not path_of(args.stage, *item, RESULTS).exists()]
    print(f"{len(waiting)} of {len(items)} files are left", flush=True)
    if args.list:
        return
    compute = tune_model if args.stage == "choose" else run_model
    for i, (alpha, block, network) in enumerate(waiting):
        begin = time.time()
        found = compute(network, alpha, range(block[0], block[1] + 1), args.engine)
        save(path_of(args.stage, alpha, block, network, RESULTS), found)
        print(f"{datetime.now():%H:%M} {i + 1}/{len(waiting)}  alpha {alpha} members {block[0]}-{block[1]} "
              f"{network.name}: {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
