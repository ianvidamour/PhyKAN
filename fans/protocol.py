"""The protocol: how each network is tuned and measured, and where its results are kept.

    choose              every learning rate is tried on six sets of fans, two starts each. The rate with the lowest
                        mean share missed wins. While it is the smallest or the largest tried, the next one is tried as
                        well. With the start on the peaks, a network of sigmoids is tried with plain and with squared
                        units, and the better kind wins.
    choose relearning   the networks of the chosen rate learn again after the drift, in both ways and at seven rates.
                        For each number of new readings, the way, the rate and the number of steps with the lowest
                        mean share missed win.
    measure             20 new sets of fans, three new starts each, with everything that was chosen.

The whole is repeated three times, and no repeat shares a set of fans with another. The sets of the pilot (1 to 23)
are not used. results/repeat_<n>.tsv has one line for each network of "choose" and "measure", and
results/repeat_<n>_relearning.tsv has the search of "choose relearning".
"""
from pathlib import Path

import numpy as np

from fans.networks import NAMES
from fans.structure import NEW_READINGS

RESULTS = Path(__file__).resolve().parent / "results"
# A network is missed by this share: before the drift, right after it, and after learning again from new readings
MOMENTS = ("before", "after_0") + tuple(f"after_{count}" for count in NEW_READINGS)
COLUMNS = ("stage", "version", "damping", "network", "parameters", "units", "rate", "fan_set", "start") + MOMENTS
REPEATS = (1, 2, 3)
VERSIONS = ("random start", "start on the peaks")
DAMPINGS = (0.02, 0.01)                         # of the structure
SIZES = (109, 55, 163)                          # numbers of parameters, in the order in which they are run
RATES = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0)
FIRST_RATES = {"PhyKAN Q": (1e-3, 3e-3, 0.01, 0.03),            # always tried
               "Additive sigmoid": (0.01, 0.03, 0.1, 0.3),
               "Standard sigmoid": (0.01, 0.03, 0.1, 0.3),
               "Standard SiLU": (3e-3, 0.01, 0.03, 0.1)}
# The kinds of units a network is tried with. A squared filter is the curve of one resonance, and a squared sigmoid
# draws a bump better; the SiLU has no squared version in the study.
UNITS = {"random start": {name: ("plain",) for name in NAMES},
         "start on the peaks": {"PhyKAN Q": ("squared",), "Additive sigmoid": ("plain", "squared"),
                                "Standard sigmoid": ("plain", "squared"), "Standard SiLU": ("plain",)}}
WAYS = ("all", "places")                        # of learning again after the drift (training.py)
RELEARNING_RATES = (3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3)
STOPS = (30, 100, 300, 600)                     # steps after which learning again may stop
RELEARNING_COLUMNS = (("version", "damping", "network", "parameters", "units", "rate", "fan_set", "start", "relearned",
                       "relearning_rate", "new_readings") + tuple(f"steps_{stop}" for stop in STOPS))


def tuning_sets(repeat):
    first = 91 + 10 * repeat                    # 101 to 106, 111 to 116, 121 to 126
    return range(first, first + 6)


def test_sets(repeat):
    first = 181 + 20 * repeat                   # 201 to 220, 221 to 240, 241 to 260
    return range(first, first + 20)


def starts(stage, repeat):
    """The numbers of the random starts."""
    first = {1: 1, 2: 21, 3: 31}[repeat]
    return range(first, first + {"choose": 2, "measure": 3}[stage])


def settings():
    """Every version, damping, network and size: (version, damping, name, size)."""
    return [(version, damping, name, size) for size in SIZES for version in VERSIONS for damping in DAMPINGS
            for name in NAMES]


def jobs(stage, repeat, version, damping, name, size, units, rate):
    """Every network of one stage at one rate: the first nine columns of its lines."""
    sets = tuning_sets(repeat) if stage == "choose" else test_sets(repeat)
    return [(stage, version, damping, name, size, units, rate, number, start)
            for number in sets for start in starts(stage, repeat)]


def results_path(repeat):
    return RESULTS / f"repeat_{repeat}.tsv"


def relearning_path(repeat):
    return RESULTS / f"repeat_{repeat}_relearning.tsv"


def load(repeat):
    """{the first nine columns: the shares missed}. A network of the stage "choose" has one share, before the drift.
    A network of the stage "measure" has six, one for each of MOMENTS."""
    done = {}
    if results_path(repeat).exists():
        for line in results_path(repeat).read_text().splitlines()[1:]:
            stage, version, damping, name, size, units, rate, number, start, *shares = line.split("\t")
            job = (stage, version, float(damping), name, int(size), units, float(rate), int(number), int(start))
            done[job] = [float(share) for share in shares if share != "-"]
    return done


def load_relearning(repeat):
    """The search of how to learn again: {the columns of a tuning network, as in its "choose" job: {(way, rate of
    learning again, number of new readings): the share missed at each of STOPS}}. A network whose search was cut
    short is left out."""
    found = {}
    if relearning_path(repeat).exists():
        for line in relearning_path(repeat).read_text().splitlines()[1:]:
            version, damping, name, size, units, rate, number, start, way, again, count, *shares = line.split("\t")
            job = ("choose", version, float(damping), name, int(size), units, float(rate), int(number), int(start))
            found.setdefault(job, {})[way, float(again), int(count)] = [float(share) for share in shares]
    whole = len(WAYS) * len(RELEARNING_RATES) * len(NEW_READINGS)
    return {job: shares for job, shares in found.items() if len(shares) == whole}


def choose_rate(done, repeat, version, damping, name, size, units):
    """For one kind of units: the best rate so far (None before the first four are done), its mean share missed, and
    the rates that must still be tried."""
    def finished(rate):
        return all(job in done for job in jobs("choose", repeat, version, damping, name, size, units, rate))

    missing = [rate for rate in FIRST_RATES[name] if not finished(rate)]
    if missing:
        return None, None, missing
    missed = {}
    for rate in RATES:
        if finished(rate):
            tried = jobs("choose", repeat, version, damping, name, size, units, rate)
            missed[rate] = np.mean([done[job][0] for job in tried])
    best = min(missed, key=missed.get)
    place = RATES.index(best)
    neighbours = RATES[max(place - 1, 0):place + 2]
    return best, missed[best], [rate for rate in neighbours if rate not in missed]


def choose_units(done, repeat, version, damping, name, size):
    """The kind of units and the rate that miss least on the tuning sets: (units, rate), or None while a rate must
    still be tried."""
    choices = []
    for units in UNITS[version][name]:
        rate, missed, untried = choose_rate(done, repeat, version, damping, name, size, units)
        if untried:
            return None
        choices.append((missed, units, rate))
    missed, units, rate = min(choices)
    return units, rate


def choose_relearning(searched, repeat, version, damping, name, size, units, rate):
    """How the network learns again, for each number of new readings: {number: (way, rate, steps)}, or None while the
    search is not finished."""
    tuned = jobs("choose", repeat, version, damping, name, size, units, rate)
    if not all(job in searched for job in tuned):
        return None
    how = {}
    for count in NEW_READINGS:
        lowest = np.inf
        for way in WAYS:
            for again in RELEARNING_RATES:
                mean = np.mean([searched[job][way, again, count] for job in tuned], axis=0)     # one for each stop
                for stop, missed in zip(STOPS, mean):
                    if missed < lowest:
                        lowest = missed
                        how[count] = (way, again, stop)
    return how
