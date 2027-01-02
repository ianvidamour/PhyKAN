"""The protocol: how one architecture is tuned, trained and tested, on several data sets at a time. It is the protocol
of the Fourier smoothness study (fourier/METHODOLOGY.md); README.md lists what is different here and why.

    tune        3 networks at each of four learning rates, for every data set. While the rate with the lowest median
                validation error is the smallest or the largest one tried on a data set, the next one is trained there.
    measure     the same tuning, on new data sets, and then 3 new networks at the chosen rate of each data set. Each
                keeps the weights with its lowest validation error and is scored once on the test poses, against the
                true positions.

The learning rate is chosen on the measured validation positions, never on the true ones: a real arm has no others.
"""
import os

import numpy as np

from common.selection import neighbour
from robot_arm.arm import TEST, data_set, seed_of
from robot_arm.training import STEPS, positions, train

RATES = (0.001, 0.003, 0.01, 0.03)              # the learning rates that are always tried
STARTS = 3                                      # networks at each rate, and new networks at the chosen rate
TUNING, FINAL = 0, 1                            # networks that choose and networks that are tested share no start


def lowest(curves):
    """The lowest validation error of each network. Infinite if training diverged from the beginning."""
    return np.where(np.isfinite(curves), curves, np.inf).min(axis=-1)


def best_rate(curves, d):
    """The rate with the lowest median validation error on data set d, and that error.
    curves: {(data set, rate): validation errors, [start, check]}."""
    medians = {rate: np.median(lowest(found)) for (e, rate), found in curves.items() if e == d}
    rate = min(sorted(medians), key=medians.get)
    return rate, medians[rate]


def start_seed(model, number, purpose, start):
    """The seed of a start: the same for every learning rate, different for every data set and architecture."""
    versions = ("original", "q", "sigmoid", "silu", "relu")
    family = ("phykan", "standard").index(model.family)
    return seed_of("start", family, versions.index(model.version), len(model.hidden), *model.hidden, number, purpose,
                   start)


def fit(model, data, numbers, jobs, purpose, steps):
    """One network for each job: (place of the data set, rate, number of the start)."""
    which = [d for d, _, _ in jobs]
    rates = [rate for _, rate, _ in jobs]
    seeds = [start_seed(model, numbers[d], purpose, start) for d, _, start in jobs]
    return train(model, data, which, seeds, rates, (purpose,), steps)


def tuning(model, data, numbers, steps):
    """Validation errors of every rate tried, {(data set, rate): [start, check]}."""
    curves = {}
    wanted = {(d, rate) for d in range(len(data)) for rate in RATES}
    while wanted:
        jobs = [(d, rate, start) for d, rate in sorted(wanted) for start in range(STARTS)]
        result = fit(model, data, numbers, jobs, TUNING, steps)
        for (d, rate, start), curve in zip(jobs, result.curve):
            curves.setdefault((d, rate), []).append(curve)
        wanted = set()
        for d in range(len(data)):              # the chosen rate and both its neighbours must have been tried
            rate, error = best_rate(curves, d)
            assert np.isfinite(error), f"{model.name}: every network diverged on data set {numbers[d]}"
            for near in (neighbour(rate, -1), neighbour(rate, 1)):
                if (d, near) not in curves:
                    wanted.add((d, near))
    return curves


def tune(model, numbers, steps=STEPS):
    """Returns what is saved in stage one:

    data_sets   number of each data set
    rates       every rate that was tried on some data set
    curves      validation errors, [data set, rate, start, check]; NaN where a rate was not tried
    chosen      the chosen rate, [data set]
    validation  median validation error of the networks at that rate, [data set]
    """
    data = [data_set(number) for number in numbers]
    return tuned(tuning(model, data, numbers, steps), numbers)


def tuned(curves, numbers):
    rates = sorted({rate for _, rate in curves})
    checks = np.shape(next(iter(curves.values())))[1]
    table = np.full((len(numbers), len(rates), STARTS, checks), np.nan, dtype=np.float32)
    for (d, rate), found in curves.items():
        table[d, rates.index(rate)] = found
    best = [best_rate(curves, d) for d in range(len(numbers))]
    return dict(data_sets=np.array(numbers), rates=np.array(rates), curves=table,
                chosen=np.array([rate for rate, _ in best]), validation=np.array([error for _, error in best]))


def measure(model, numbers, steps=STEPS):
    """Returns what is saved in stage two: the same as tune and, for the new networks,

    test            mean squared error against the true positions, square metres, [data set, start]
    test_measured   the same against the measured positions, [data set, start]
    distance        mean distance between output and true position, metres, [data set, start]
    weights         [data set, start, parameter]
    """
    data = [data_set(number) for number in numbers]
    found = tuned(tuning(model, data, numbers, steps), numbers)
    jobs = [(d, rate, start) for d, rate in enumerate(found["chosen"].tolist()) for start in range(STARTS)]
    weights = fit(model, data, numbers, jobs, FINAL, steps).best
    scores = np.array([test(model, data[d], w) for (d, _, _), w in zip(jobs, weights)])
    scores = scores.reshape(len(numbers), STARTS, 3)
    return dict(found, test=scores[..., 0], test_measured=scores[..., 1], distance=scores[..., 2],
                weights=weights.reshape(len(numbers), STARTS, -1))


def test(model, data, weights):
    """The scores of one network on the test poses, which played no part before. Infinite if training diverged."""
    output = positions(model, weights, data.x[-TEST:])
    miss = output - data.true[-TEST:]
    scores = (miss ** 2).mean(), ((output - data.measured[-TEST:]) ** 2).mean(), np.sqrt((miss ** 2).sum(axis=1)).mean()
    return [score if np.isfinite(score) else np.inf for score in scores]


def save(path, found):
    """Writes under another name first, so that a file with its final name is always whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.partial")
    with open(partial, "wb") as f:
        np.savez_compressed(f, **found)
    partial.replace(path)
