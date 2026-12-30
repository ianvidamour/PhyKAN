"""Does the code give the stored results again? Trains two stored networks of every kind, one without and one with the
unpredictable part, and compares. Press Run, or: python motors/checks/reproduce.py   (about a minute)

On another computer the last digits may differ, so a difference of one part in a thousand is allowed.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))        # the repository

from motors.networks import NAMES                                   # noqa: E402
from motors.protocol import NOISES, load                            # noqa: E402
from motors.run_motors import run_job                               # noqa: E402

WORKERS = 4
REPEAT, SIZE = 1, 37


def main():
    done = load(REPEAT)
    wanted = []
    for name in NAMES:
        for noise in NOISES:
            wanted.append(next(job for job in done if job[:4] == ("measure", name, SIZE, noise)))
    with Pool(WORKERS) as pool:
        for job, (left, _) in pool.imap(run_job, wanted):
            stored = done[job][0]
            print(f"{job[1]}, noise {job[3]:g}, machine set {job[5]}: stored {stored:.10f}, again {left:.10f}",
                  "identical" if left == stored else "", flush=True)
            assert abs(left / stored - 1) < 1e-3
    print("all networks reproduced")


if __name__ == "__main__":
    main()
