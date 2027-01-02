"""The two rivals that are not networks: a table, and the formula of the resonances itself.

    Table            For each fan, one value at each of `entries` speeds, evenly spaced, with straight lines between
                     them. It has 6 (entries - 1) + 1 numbers: 10 entries give 55, 19 give 109, 28 give 163 and 40 give
                     235. Before the drift it is fitted by least squares to the 8,000 readings of the sweep. After the
                     drift it is fitted to the new readings and pulled towards the old table, because the new readings
                     are few. The strength of the pull is chosen on the tuning sets.
    Known formula    The formula of structure.py, with the strengths and the old places of the 18 resonances known.
                     After the drift it moves the places until it fits the new readings. No network is told this much:
                     the formula shows how well the best informed method does.

Press Run, or: python fans/rivals.py   It computes both rivals for every repeat and writes results/rivals_<n>.tsv
(a few minutes; nothing is trained).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the repository

import numpy as np                                                  # noqa: E402
from scipy.optimize import least_squares                            # noqa: E402

from fans.protocol import DAMPINGS, REPEATS, RESULTS, starts, test_sets, tuning_sets  # noqa: E402
from fans.structure import (DRIFT, FANS, NEW_READINGS, NOISE, RESONANCES, curves_after,  # noqa: E402
                            curves_before, new_readings, on_the_old_scale, power_curves, resonances,
                            share_missed, sweep_readings, test_readings, total)

ENTRIES = {55: 10, 109: 19, 163: 28, 235: 40}   # number of parameters of a table: its entries for each fan
PULLS = tuple(10.0 ** np.arange(-3, 4))         # strengths of the pull towards the old table
FORMULA_STEPS = 8                               # steps of least squares in which the formula moves its places
WORKERS = 10                                    # computed at the same time; the results do not depend on it
COLUMNS = ("rival", "parameters", "damping", "fan_set", "start", "before", "after_0", "after_50", "after_100",
           "after_200", "after_400")


def table_columns(x, entries):
    """What each number of a table adds to the reading at the speeds x: [reading, number]. The first number is a
    constant. The first entry of every fan is left out, because the constant stands for it."""
    knots = np.linspace(-1, 1, entries)
    columns = [np.ones(len(x))]
    for fan in range(FANS):
        for entry in range(1, entries):
            one_entry = np.zeros(entries)
            one_entry[entry] = 1
            columns.append(np.interp(x[:, fan], knots, one_entry))
    return np.column_stack(columns)


def fit_table(x, y, entries):
    """The numbers of the table that fits the readings y at the speeds x best (least squares)."""
    return np.linalg.lstsq(table_columns(x, entries), y, rcond=None)[0]


def table(parameters, damping, set_number, start):
    """One table on one set of fans. Returns the share it misses before the drift, the share the old table misses
    after the drift, and the share missed after fitting the new readings: {number of new readings: one share for each
    strength of the pull}."""
    entries = ENTRIES[parameters]
    before = curves_before(set_number, damping)
    old = fit_table(*sweep_readings(before, set_number, start), entries)
    X, Y = test_readings(before, set_number, "before")
    missed_before = share_missed(table_columns(X, entries) @ old, Y)
    after = curves_after(set_number, damping)
    X, Y = test_readings(after, set_number, "after")
    tested = table_columns(X, entries)
    missed_at_once = share_missed(tested @ old, Y)
    missed_after = {}
    for count in NEW_READINGS:
        x, y = new_readings(after, set_number, start, count)
        read = table_columns(x, entries)
        shares = []
        for pull in PULLS:
            # the table nearest to the old one, at the distance that the pull allows, that fits the new readings
            new = old + read.T @ np.linalg.solve(read @ read.T + pull * np.eye(count), y - read @ old)
            shares.append(share_missed(tested @ new, Y))
        missed_after[count] = shares
    return missed_before, missed_at_once, missed_after


def known_formula(damping, set_number, x, y):
    """The share missed after the drift by the formula, once it has moved its places to fit the new readings y at the
    speeds x."""
    old_places, strengths = resonances(set_number)
    X, Y = test_readings(curves_after(set_number, damping), set_number, "after")

    def reading(places, x):
        curves = power_curves(places.reshape(FANS, RESONANCES), strengths, damping)
        return total(on_the_old_scale(curves, set_number, damping), x)

    def misfit(places):
        # every new reading counts, and so does the knowledge that no place moved by more than the drift
        return np.concatenate([reading(places, x) - y, NOISE * (places - old_places.ravel()) / DRIFT])

    places = least_squares(misfit, old_places.ravel(), max_nfev=FORMULA_STEPS).x
    return share_missed(reading(places, X), Y)


def table_job(job):
    return job, table(*job)


def formula_job(job):
    damping, set_number, start = job
    after = curves_after(set_number, damping)
    return job, [known_formula(damping, set_number, *new_readings(after, set_number, start, count))
                 for count in NEW_READINGS]


def run(pool, repeat):
    """Both rivals on the sets of one repeat. The pull of each table is chosen on the tuning sets, as the settings of
    the networks are; the lines of the file are the test sets."""
    tuning = [(number, start) for number in tuning_sets(repeat) for start in starts("choose", repeat)]
    testing = [(number, start) for number in test_sets(repeat) for start in starts("measure", repeat)]
    jobs = [(size, damping, number, start) for size in ENTRIES for damping in DAMPINGS
            for number, start in tuning + testing]
    tables = dict(pool.imap_unordered(table_job, jobs, chunksize=4))
    formulas = dict(pool.imap_unordered(formula_job, [(damping, *place) for damping in DAMPINGS for place in testing]))
    lines = ["\t".join(COLUMNS)]
    for size in ENTRIES:
        for damping in DAMPINGS:
            best = []                           # for each number of new readings, the place of the best pull
            for count in NEW_READINGS:
                mean = np.mean([tables[size, damping, number, start][2][count] for number, start in tuning], axis=0)
                best.append(int(np.argmin(mean)))
            for number, start in testing:
                before, at_once, after = tables[size, damping, number, start]
                shares = [before, at_once] + [after[count][pull] for count, pull in zip(NEW_READINGS, best)]
                lines.append("\t".join(["Table", str(size), str(damping), str(number), str(start)]
                                       + [f"{share:.6g}" for share in shares]))
    for damping in DAMPINGS:
        for number, start in testing:
            shares = [f"{share:.6g}" for share in formulas[damping, number, start]]
            lines.append("\t".join(["Known formula", "-", str(damping), str(number), str(start), "-", "-"] + shares))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"rivals_{repeat}.tsv").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    with Pool(WORKERS) as pool:
        for repeat in REPEATS:
            run(pool, repeat)
            print(f"repeat {repeat}: rivals done", flush=True)
