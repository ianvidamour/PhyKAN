"""Trains every network of the fans study, computes the rivals (rivals.py), then the tables (compare.py).
Press Run, or: python fans/run_fans.py

A run can stop at any time; running it again continues (networks already in results/ are not trained again).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the repository

from fans import compare, rivals                                    # noqa: E402
from fans.protocol import (COLUMNS, MOMENTS, RELEARNING_COLUMNS, RELEARNING_RATES, REPEATS,  # noqa: E402
                           RESULTS, SIZES, STOPS, UNITS, WAYS, choose_rate, choose_relearning, choose_units, jobs,
                           load, load_relearning, relearning_path, results_path, settings)
from fans.structure import NEW_READINGS, curves_after, new_readings, test_readings  # noqa: E402
from fans.training import learn, missed, relearn                    # noqa: E402

# Networks trained at the same time; the results do not depend on it. 10 suits the laptop on which the study was
# written (12 fast cores). On another computer: its number of processor cores, less two.
WORKERS = 10


def train_to_choose(job):
    """One network of the stage "choose": the share it misses before the drift."""
    _, before = learn(*job[1:])
    return job, [before]


def search_relearning(job):
    """One tuning network learns again in every way, at every rate and from every number of new readings. Each row:
    the way, the rate, the number of new readings, and the share missed at each stop."""
    _, _, damping, _, _, _, _, number, start = job
    network, _ = learn(*job[1:])
    after = curves_after(number, damping)
    X, Y = test_readings(after, number, "after")
    rows = []
    for count in NEW_READINGS:
        x, y = new_readings(after, number, start, count)
        for way in WAYS:
            for again in RELEARNING_RATES:
                shares = relearn(network, way, again, x, y, X, Y, STOPS)
                rows.append((way, again, count, *[shares[stop] for stop in STOPS]))
    return job, rows


def train_to_measure(task):
    """One network of the stage "measure": the share it misses at each of MOMENTS. task: the job, and how the network
    learns again, {number of new readings: (way, rate, steps)}."""
    job, how = task
    _, _, damping, _, _, _, _, number, start = job
    network, before = learn(*job[1:])
    after = curves_after(number, damping)
    X, Y = test_readings(after, number, "after")
    shares = [before, missed(network, X, Y)]
    for count in NEW_READINGS:
        way, again, steps = how[count]
        x, y = new_readings(after, number, start, count)
        shares.append(relearn(network, way, again, x, y, X, Y, (steps,))[steps])
    return job, shares


def open_table(path, columns):
    """Opens a table of results to add lines to it. A new table gets the names of its columns first."""
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text("\t".join(columns) + "\n")
    return path.open("a")


def as_line(values):
    return "\t".join(str(value) for value in values) + "\n"


def finish_networks(pool, repeat, done, work, tasks):
    """Trains the networks of `tasks` and stores each as soon as it finishes. work: train_to_choose or
    train_to_measure."""
    with open_table(results_path(repeat), COLUMNS) as table:
        for job, shares in pool.imap_unordered(work, tasks):
            done[job] = shares
            no_value = ["-"] * (len(MOMENTS) - len(shares))
            table.write(as_line([*job, *shares, *no_value]))
            table.flush()


def finish_search(pool, repeat, searched, wanted):
    """Searches how the networks of `wanted` learn again, and stores each search as soon as it finishes."""
    with open_table(relearning_path(repeat), RELEARNING_COLUMNS) as table:
        for job, rows in pool.imap_unordered(search_relearning, wanted):
            searched[job] = {(way, again, count): shares for way, again, count, *shares in rows}
            table.write("".join(as_line([*job[1:], *row]) for row in rows))
            table.flush()


def run_repeat(pool, repeat):
    done, searched = load(repeat), load_relearning(repeat)
    for size in SIZES:
        cells = [cell for cell in settings() if cell[3] == size]
        while True:                             # until no network's best rate is at the edge of the rates tried
            wanted = []
            for version, damping, name, _ in cells:
                for units in UNITS[version][name]:
                    _, _, untried = choose_rate(done, repeat, version, damping, name, size, units)
                    for rate in untried:
                        wanted += jobs("choose", repeat, version, damping, name, size, units, rate)
            if not wanted:
                break
            finish_networks(pool, repeat, done, train_to_choose, [job for job in wanted if job not in done])
        chosen = {cell: choose_units(done, repeat, *cell) for cell in cells}
        wanted = []
        for cell in cells:
            wanted += jobs("choose", repeat, *cell, *chosen[cell])
        finish_search(pool, repeat, searched, [job for job in wanted if job not in searched])
        tasks = []
        for cell in cells:
            how = choose_relearning(searched, repeat, *cell, *chosen[cell])
            for job in jobs("measure", repeat, *cell, *chosen[cell]):
                if job not in done:
                    tasks.append((job, how))
        finish_networks(pool, repeat, done, train_to_measure, tasks)
        print(f"repeat {repeat}, {size} parameters: done", flush=True)


if __name__ == "__main__":
    with Pool(WORKERS) as pool:
        for repeat in REPEATS:
            run_repeat(pool, repeat)
            if not (RESULTS / f"rivals_{repeat}.tsv").exists():
                rivals.run(pool, repeat)
    compare.main()
