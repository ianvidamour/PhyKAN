"""The protocol: how each network is tuned and measured, and where its results are kept.

    choose      every learning rate is tried on six machine sets, two starts each. The rate with the lowest mean squared
                reading wins. While it is the smallest or the largest tried, the next one is tried as well.
    measure     20 new machine sets, three new starts each, at the chosen rate.

The whole is repeated three times, and no repeat shares a machine set with another. All of this was fixed before the
first run. results/repeat_<n>.tsv has one line for each network trained.
"""
from pathlib import Path

import numpy as np

from motors.networks import NAMES

RESULTS = Path(__file__).resolve().parent / "results"
COLUMNS = ("stage", "network", "parameters", "noise", "rate", "machine_set", "start", "vibration_left",
           "squared_reading")
REPEATS = (1, 2, 3)
SIZES = (73, 37, 109)                           # numbers of parameters, in the order in which they are run
NOISES = (0.0, 1.0)                             # variance of the unpredictable part
RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0)
FIRST_RATES = {"PhyKAN Q": (1e-3, 3e-3, 0.01, 0.03),            # always tried
               "Additive sigmoid": (0.01, 0.03, 0.1, 0.3),
               "Standard sigmoid": (0.01, 0.03, 0.1, 0.3),
               "Standard SiLU": (3e-3, 0.01, 0.03, 0.1)}


def tuning_sets(repeat):
    first = 91 + 10 * repeat                    # 101 to 106, 111 to 116, 121 to 126
    return range(first, first + 6)


def test_sets(repeat):
    first = 181 + 20 * repeat                   # 201 to 220, 221 to 240, 241 to 260
    return range(first, first + 20)


def starts(stage, repeat):
    """The seeds of the random starts."""
    first = {1: 1, 2: 21, 3: 31}[repeat]
    return range(first, first + {"choose": 2, "measure": 3}[stage])


def jobs(stage, repeat, name, size, noise, rate):
    """Every network of one stage at one rate: the first seven columns of its lines."""
    sets = tuning_sets(repeat) if stage == "choose" else test_sets(repeat)
    return [(stage, name, size, noise, rate, number, start) for number in sets for start in starts(stage, repeat)]


def results_path(repeat):
    return RESULTS / f"repeat_{repeat}.tsv"


def load(repeat):
    """{the first seven columns: (vibration left, squared reading)}"""
    done = {}
    if results_path(repeat).exists():
        for line in results_path(repeat).read_text().splitlines()[1:]:
            stage, name, size, noise, rate, number, start, left, reading = line.split("\t")
            job = (stage, name, int(size), float(noise), float(rate), int(number), int(start))
            done[job] = (float(left), float(reading))
    return done


def choose_rate(done, repeat, name, size, noise):
    """The best rate so far (None before the first four are done), and the rates that must still be tried."""
    def finished(rate):
        return all(job in done for job in jobs("choose", repeat, name, size, noise, rate))

    missing = [rate for rate in FIRST_RATES[name] if not finished(rate)]
    if missing:
        return None, missing
    readings = {}
    for rate in RATES:
        if finished(rate):
            readings[rate] = np.mean([done[job][1] for job in jobs("choose", repeat, name, size, noise, rate)])
    best = min(readings, key=readings.get)
    place = RATES.index(best)
    neighbours = RATES[max(place - 1, 0):place + 2]
    return best, [rate for rate in neighbours if rate not in readings]


def settings():
    """Every network, size and noise: (name, size, noise)."""
    return [(name, size, noise) for size in SIZES for name in NAMES for noise in NOISES]
