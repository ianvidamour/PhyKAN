"""Trains the networks. Finished files are skipped, so a run can stop at any time and continue. The files that are
pressed to run are run_stage1_choose.py and run_stage2_measure.py; on rented graphics cards, cloud.py.

    python robot_arm/run.py choose          stage one: all 18 architectures, on the data sets for choosing
    python robot_arm/run.py measure         stage two: the kept ones at every size, on new data sets

    ... --list                              what is left
    ... --part 2/8                          the second of 8 parts, for 8 computers

One file for each architecture and size: results/<stage>/parameters_<size>/<network>.npz
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.parent))                               # the repository

from robot_arm.models import CHOOSING_SIZE, SIZES, models           # noqa: E402
from robot_arm.protocol import measure, save, tune                  # noqa: E402

RESULTS = STUDY / "results"
TABLES = STUDY / "figures" / "figure_robot_arm" / "extracted_data"
WINNERS = TABLES / "winners.tsv"
DATA_SETS = {"choose": tuple(range(1, 11)),                         # the two stages share none
             "measure": tuple(range(101, 111))}


def path_of(stage, size, model, results=RESULTS):
    return results / stage / f"parameters_{size}" / f"{model.name}.npz"


def kept():
    """The architectures kept in stage one, (family, version, number of hidden layers), from the table of choose.py."""
    assert WINNERS.exists(), "run stage one and choose.py first"
    found = []
    for line in WINNERS.read_text().splitlines()[1:]:
        family, version, layers = line.split("\t")[:3]
        found.append((family, version, int(layers)))
    return found


def items_of(stage):
    """Every file of a stage: (size, model)."""
    if stage == "choose":
        return [(CHOOSING_SIZE, model) for model in models(CHOOSING_SIZE)]
    chosen = kept()
    found = []
    for size in SIZES:
        for model in models(size):
            if (model.family, model.version, len(model.hidden)) in chosen:
                found.append((size, model))
    return found


def compute(stage, model):
    """The content of one file."""
    if stage == "choose":
        return tune(model, DATA_SETS[stage])
    return measure(model, DATA_SETS[stage])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=tuple(DATA_SETS))
    parser.add_argument("--part", default="1/1", help="for example 2/8")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    part, parts = args.part.split("/")
    mine = items_of(args.stage)[int(part) - 1::int(parts)]
    waiting = [(size, model) for size, model in mine if not path_of(args.stage, size, model).exists()]
    print(f"{len(waiting)} of {len(mine)} files are left", flush=True)
    for i, (size, model) in enumerate(waiting):
        if args.list:
            print(size, model.name)
            continue
        begin = time.time()
        print(f"{datetime.now():%H:%M} {i + 1}/{len(waiting)}  {size} parameters, {model.name}", end="", flush=True)
        save(path_of(args.stage, size, model), compute(args.stage, model))
        print(f": {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
