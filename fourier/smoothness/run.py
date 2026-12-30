"""Trains the networks. Finished files are skipped, so a run can stop at any time and continue.

    python smoothness/run.py choose                     stage one: all 51 architectures, on the members for choosing. A
                                                        file tuned for fewer budgets is continued: only the rates that
                                                        are missing are trained
    python choose.py                                    keeps the winners, the tied and the local winners of each kind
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
STUDY = HERE.parent
sys.path[:0] = [str(STUDY), str(STUDY.parent)]                          # the study, and the repository for common/

import numpy as np                                                      # noqa: E402

from smoothness.models import model, models                             # noqa: E402
from smoothness.protocol import BUDGETS, run_model, save, tune_model    # noqa: E402

RESULTS = STUDY / "results"
WINNERS = STUDY / "figures" / "figure_smoothness" / "extracted_data" / "winners.tsv"
FAMILIES = {4: "Smooth", 2: "Less smooth", 1: "Not smooth"}             # alpha: wave k has strength 1 / k^alpha
MEMBERS = {"choose": ((1, 20), (21, 40), (41, 60)),                     # the same numbers in every family; the two
           "measure": ((201, 220), (221, 240), (241, 260))}             # stages share none


def path_of(stage, alpha, block, network, results=RESULTS):
    first, last = block
    return results / stage / f"alpha_{alpha}" / f"members_{first}-{last}" / f"{network.name}.npz"


def unfinished(stage, item, results):
    """No file yet, or (stage one) a file whose edge rule was checked at fewer budgets than now.
    item: (alpha, block, network)."""
    path = path_of(stage, *item, results)
    if not path.exists():
        return True
    if stage != "choose":
        return False
    with np.load(path) as stored:
        return tuple(stored["budgets"]) != BUDGETS


def previous(stage, item, results):
    """What a stage-one file already holds, for tune_model to continue from. Empty if there is nothing."""
    path = path_of(stage, *item, results)
    if stage != "choose" or not path.exists():
        return {}
    with np.load(path) as stored:
        return dict(previous=(stored["curves"], stored["rates"]))


def winners():
    """{alpha: networks kept in stage one}, from the table that choose.py writes."""
    found = {alpha: [] for alpha in FAMILIES}
    for line in WINNERS.read_text().splitlines()[1:]:
        alpha, _, name = line.split("\t")[:3]
        found[int(alpha)].append(model(name))
    return found


def read_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=tuple(MEMBERS))
    parser.add_argument("--engine", choices=("laptop", "generic"), default="laptop")
    parser.add_argument("--until", type=float, default=24, help="hour of the day, for example 21.5")
    parser.add_argument("--results", type=Path, default=RESULTS, help="where the files are written")
    parser.add_argument("--part", default="1/1", help="for example 2/8")
    parser.add_argument("--list", action="store_true")
    return parser.parse_args()


def items_of(stage):
    """Every file of a stage: (alpha, block, network)."""
    if stage == "choose":
        networks = {alpha: models() for alpha in FAMILIES}
    else:
        assert WINNERS.exists(), "run stage one and choose.py first"
        networks = winners()
    found = []
    for alpha in FAMILIES:
        for block in MEMBERS[stage]:
            for network in networks[alpha]:
                found.append((alpha, block, network))
    return found


def main():
    args = read_arguments()
    part, parts = args.part.split("/")
    mine = items_of(args.stage)[int(part) - 1::int(parts)]
    waiting = [item for item in mine if unfinished(args.stage, item, args.results)]
    print(f"{len(waiting)} of {len(mine)} files are left")
    if args.list:
        return
    train = tune_model if args.stage == "choose" else run_model
    longest = 0                                                         # seconds of the slowest file so far
    for i, item in enumerate(waiting):
        alpha, block, network = item
        first, last = block
        now, begin = datetime.now(), time.time()
        if now.hour + now.minute / 60 + longest / 3600 > args.until:
            print(f"Stopped, {len(waiting) - i} are left: give the same command again.")
            break
        found = train(network, alpha, range(first, last + 1), args.engine, **previous(args.stage, item, args.results))
        save(path_of(args.stage, alpha, block, network, args.results), found)
        seconds = time.time() - begin
        longest = max(longest, seconds)
        print(f"{now:%H:%M} {i + 1}/{len(waiting)}  alpha {alpha} members {first}-{last} {network.name}: "
              f"{seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
