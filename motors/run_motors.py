"""Trains every network of the motors study, then computes the tables (compare.py). Press Run, or:
python motors/run_motors.py

A run can stop at any time; running it again continues (networks already in results/ are not trained again). About an
hour for each repeat with 10 workers.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # the repository

from motors import compare                                          # noqa: E402
from motors.protocol import (COLUMNS, REPEATS, SIZES, choose_rate, jobs, load, results_path,  # noqa: E402
                             settings)
from motors.training import train                                   # noqa: E402

WORKERS = 10             # networks trained at the same time; the results do not depend on it


def run_job(job):
    return job, train(*job[1:])


def finish(pool, repeat, done, wanted):
    """Trains the networks of `wanted` that are not done, and stores each as soon as it finishes."""
    waiting = [job for job in wanted if job not in done]
    path = results_path(repeat)
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text("\t".join(COLUMNS) + "\n")
    with path.open("a") as table:
        for job, scores in pool.imap_unordered(run_job, waiting):
            done[job] = scores
            table.write("\t".join(str(value) for value in (*job, *scores)) + "\n")
            table.flush()


def run_repeat(pool, repeat):
    done = load(repeat)
    for size in SIZES:
        cells = [cell for cell in settings() if cell[1] == size]
        while True:                             # until no network's best rate is at the edge of the rates tried
            wanted = []
            for cell in cells:
                _, untried = choose_rate(done, repeat, *cell)
                for rate in untried:
                    wanted += jobs("choose", repeat, *cell, rate)
            if not wanted:
                break
            finish(pool, repeat, done, wanted)
        wanted = []
        for cell in cells:
            best, _ = choose_rate(done, repeat, *cell)
            wanted += jobs("measure", repeat, *cell, best)
        finish(pool, repeat, done, wanted)
        print(f"repeat {repeat}, {size} parameters: done", flush=True)


if __name__ == "__main__":
    with Pool(WORKERS) as pool:
        for repeat in REPEATS:
            run_repeat(pool, repeat)
    compare.main()
