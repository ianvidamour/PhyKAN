"""Does the code of the study give the stored results of the pilot again?

The pilot (fans/pilot) stored what every network missed on its 20 test sets. This check takes the pilot's first test
set and its three starts, and trains the five networks of the pilot again with the code of the study and the settings
that the pilot chose: before the drift, right after it, and after learning again from 50, 100, 200 and 400 new
readings. It does the same for the two tables and for the known formula. Both dampings.

Press Run, or: python fans/checks/reproduce_pilot.py   (30 networks; about 15 seconds with 10 workers)

The last digits of a result can differ with the computer and with how many programs run at the same time. Learning
again for 600 steps can enlarge such a difference. Of the 44 comparisons, 43 agree to five digits or more, most of
them to 14. One differs by 0.17%: a PhyKAN of 55 parameters after 600 steps of learning again. The pilot's own code,
run again, gives exactly the number of this check there, and not its stored one. A difference of one part in a hundred
is therefore allowed.
"""
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))        # the repository

import numpy as np                                                  # noqa: E402

from fans.rivals import known_formula, table_job                    # noqa: E402
from fans.run_fans import train_to_measure                          # noqa: E402
from fans.structure import NEW_READINGS, curves_after, readings     # noqa: E402

WORKERS = 10
PILOT = Path(__file__).resolve().parents[1] / "pilot" / "results"
DAMPINGS = {0.02: "0.02", 0.01: "0.01"}         # damping: its name in the pilot's file
FIRST_TEST_SET = 4                              # the pilot tuned on the sets 1 to 3 and tested on 4 to 23
TUNING_SETS = (1, 2, 3)
STARTS = (1, 2, 3)
# the pilot's name of a network: its name and its number of parameters in the study
NETWORKS = {"PhyKAN 55": ("PhyKAN Q", 55),
            "PhyKAN 109": ("PhyKAN Q", 109),
            "Additive sigmoid 109": ("Additive sigmoid", 109),
            "Standard sigmoid 105": ("Standard sigmoid", 109),
            "Standard SiLU 105": ("Standard SiLU", 109)}
TABLES = {"Table 109": 109, "Table 235": 235}
FORMULA = "Formula, old places known"
FORMULA_STREAM = 66                             # the pilot drew the formula's new readings from a stream of their own
ALLOWED = 1e-2                                  # relative difference


def compare(what, stored, again):
    """Prints one line and says whether the numbers agree. A moment without a stored value is passed over."""
    stored, again = np.asarray(stored, dtype=float), np.asarray(again, dtype=float)
    kept = ~np.isnan(stored)
    worst = np.abs(again[kept] / stored[kept] - 1).max()
    identical = "identical" if np.array_equal(stored[kept], again[kept]) else f"largest difference {worst:.1e}"
    print(f"{what}: stored " + " ".join(f"{share:.4%}" for share in stored[kept]) + f"; {identical}", flush=True)
    return worst < ALLOWED


def networks_again(pool, damping, values, chosen, how):
    tasks = []
    for pilot_name, (name, size) in NETWORKS.items():
        (_, _, squared), rate = chosen[pilot_name]
        learn_again = {count: how[pilot_name, count] for count in NEW_READINGS}
        for start in STARTS:
            job = ("measure", "start on the peaks", damping, name, size, "squared" if squared else "plain", rate,
                   FIRST_TEST_SET, start)
            tasks.append((pilot_name, (job, learn_again)))
    results = pool.map(train_to_measure, [task for _, task in tasks])
    agree = []
    for (pilot_name, _), (job, shares) in zip(tasks, results):
        start = job[-1]
        agree.append(compare(f"damping {damping:g}, {pilot_name}, start {start}", values[pilot_name][0, start - 1],
                             shares))
    return agree


def tables_again(pool, damping, values):
    agree = []
    for pilot_name, size in TABLES.items():
        jobs = [(size, damping, number, start) for number in (*TUNING_SETS, FIRST_TEST_SET) for start in STARTS]
        tables = dict(pool.map(table_job, jobs))
        best = []                               # the pull chosen on the tuning sets, for each number of new readings
        for count in NEW_READINGS:
            mean = np.mean([tables[size, damping, number, start][2][count] for number in TUNING_SETS
                            for start in STARTS], axis=0)
            best.append(int(np.argmin(mean)))
        for start in STARTS:
            before, _, after = tables[size, damping, FIRST_TEST_SET, start]
            shares = [before, np.nan] + [after[count][pull] for count, pull in zip(NEW_READINGS, best)]
            agree.append(compare(f"damping {damping:g}, {pilot_name}, start {start}", values[pilot_name][0, start - 1],
                                 shares))
    return agree


def formula_again(damping, values):
    after = curves_after(FIRST_TEST_SET, damping)
    x, y = readings(after, np.random.default_rng([FORMULA_STREAM, FIRST_TEST_SET]), max(NEW_READINGS))
    shares = [np.nan, np.nan] + [known_formula(damping, FIRST_TEST_SET, x[:count], y[:count])
                                 for count in NEW_READINGS]
    return [compare(f"damping {damping:g}, known formula", values[FORMULA][0, 0], shares)]


def main():
    agree = []
    with Pool(WORKERS) as pool:
        for damping, file_name in DAMPINGS.items():
            with open(PILOT / f"fans_fair_{file_name}.pkl", "rb") as f:
                values, chosen, how = pickle.load(f)
            agree += networks_again(pool, damping, values, chosen, how)
            agree += tables_again(pool, damping, values)
            agree += formula_again(damping, values)
    assert all(agree), f"{agree.count(False)} of {len(agree)} differ from the pilot"
    print(f"all {len(agree)} reproduced")


if __name__ == "__main__":
    main()
