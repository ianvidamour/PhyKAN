"""The protocol: how a network is tuned, trained and tested. One network and several members of a family of functions at
a time.

    tune_model      stage one, to choose the architecture. 25 networks at each of six learning rates, for every
                    budget. If the rate with the lowest median validation error at a budget is the smallest or the
                    largest one tried, one more is trained, until it is not. With `previous`, it continues from a
                    saved file and trains only the rates that are missing.
    run_model       stage two, to measure the kept networks on new members. The same tuning, now for every budget, and
                    then 25 new networks at the chosen rate for exactly the budget. Every network keeps the weights that
                    had its lowest validation error, and is scored once on the test points, which played no part before.

Every budget is an experiment of its own. The tuning saves time in one way: the learning rate never changes during
training, so the first 500 iterations of a run of 10,000 are a run of 500, and one long run serves for all budgets.
"""
import os

import numpy as np
import torch
from torch.func import vmap

from smoothness.functions import Function, test_data, training_data
from smoothness.networks import WIDTH, start_seed
from smoothness.training import CHECK_EVERY, get_engine

RATES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)         # the learning rates that are always tried
BUDGETS = (500, 1000, 2000, 5000, 10_000)               # training iterations; the architectures are chosen at the last
LONGER = 20_000                                         # the kept networks also run this long, only to see the curves
STARTS = 25                                             # networks at each rate

# Every rate that can be tried: 1e-7, 3e-7, 1e-6 ... 100, 300. Below, a rate is given by its place in this list.
LADDER = []
for power in range(-7, 3):
    LADDER += [float(f"1e{power}"), float(f"3e{power}")]


def lowest(curves, budget=None):
    """The lowest validation error of each network, within a budget. Infinite if training diverged from the beginning or
    the rate was not tried."""
    if budget is not None:
        curves = curves[..., :budget // CHECK_EVERY]
    return np.where(np.isfinite(curves), curves, np.inf).min(axis=-1)


def choose(curves, budgets):
    """The chosen rate for each function and budget, [function, budget]: the one with the lowest median validation
    error. curves: validation errors, [function, rate, start, check]."""
    chosen = []
    for budget in budgets:
        medians = np.median(lowest(curves, budget), axis=2)         # [function, rate]
        chosen.append(medians.argmin(axis=1))
    return np.stack(chosen, axis=1)


class Trainer:
    """Trains one model on several functions at once."""

    def __init__(self, network, functions, engine):
        self.network, self.functions = network, functions
        self.train, self.device = get_engine(engine)
        self.data = [training_data(function) for function in functions]

    def fit(self, jobs, stream, budget):
        """One network for each job: (place of the function, place of the rate, number of the start). A start serves for
        every rate."""
        weights = {}
        for f, _, start in jobs:
            if (f, start) not in weights:
                seed = start_seed(stream, self.functions[f], self.network, start)
                weights[f, start] = self.network.start(seed).numpy()
        which = [f for f, _, _ in jobs]
        starts = np.array([weights[f, start] for f, _, start in jobs])
        rates = [LADDER[rate] for _, rate, _ in jobs]
        return self.train(self.network, self.data, which=which, starts=starts, rates=rates, steps=budget)

    def test(self, f, weights):
        """Test error on one function of each row of weights. Infinite if training diverged."""
        x, y = test_data(self.functions[f])
        x, y = x.to(self.device), y.to(self.device)
        training = self.data[f].x.to(self.device)       # sets the means and variances of a normalised network

        def error(one_network):
            return ((self.network.predict(one_network, x, training) - y) ** 2).mean()

        errors = []
        for part in np.array_split(weights, 3):         # in three parts, to need less memory
            errors.append(vmap(error)(torch.tensor(part).to(self.device)).cpu().numpy())
        errors = np.concatenate(errors)
        return np.where(np.isfinite(errors), errors, np.inf)


def tune(trainer, budgets, starts, previous=None):
    """Returns the validation errors, [function, rate, start, check], the rates tried and the chosen rates. previous:
    (curves, rates) of a saved file of the same functions; a rate counts as tried for a function if anything of it was
    saved."""
    functions = range(len(trainer.functions))
    curves = np.full((len(functions), len(LADDER), starts, budgets[-1] // CHECK_EVERY), np.nan, dtype=np.float32)
    tried = set()                                       # (function, rate)
    if previous is not None:
        saved_curves, saved_rates = previous
        assert saved_curves.shape[0] == len(functions), "the saved file does not match"
        assert saved_curves.shape[2:] == curves.shape[2:], "the saved file does not match"
        for i, rate in enumerate(saved_rates):
            place = LADDER.index(float(rate))
            curves[:, place] = saved_curves[:, i]
            for f in functions:
                if not np.isnan(saved_curves[f, i]).all():
                    tried.add((f, place))

    wanted = set()
    for f in functions:
        for rate in RATES:
            wanted.add((f, LADDER.index(rate)))
    if tried:                                           # a saved search: its results are real, so check its edges
        wanted |= neighbours(curves, budgets)
    wanted -= tried
    while wanted:
        jobs = []
        for f, rate in sorted(wanted):
            for start in range(starts):
                jobs.append((f, rate, start))
        result = trainer.fit(jobs, "tuning", budgets[-1])
        for (f, rate, start), curve in zip(jobs, result.curve):
            curves[f, rate, start] = curve
        tried |= wanted
        wanted = neighbours(curves, budgets) - tried
    used = sorted({rate for _, rate in tried})
    return curves, used, choose(curves, budgets)


def neighbours(curves, budgets):
    """Every chosen rate and both its neighbours: all of them must have been tried; if one was not, the chosen rate
    was at the edge. Only for results that exist: a chosen rate at either end of LADDER (also what an untried function
    would give) stops the run instead of reaching outside it."""
    chosen = choose(curves, budgets)
    assert 0 < chosen.min() and chosen.max() < len(LADDER) - 1, "the best rate is outside LADDER"
    found = set()
    for f, rates in enumerate(chosen.tolist()):
        for rate in rates:
            found |= {(f, rate - 1), (f, rate), (f, rate + 1)}
    return found


def train_and_test(trainer, b, budget, chosen, starts):
    """New networks at the chosen rate of each function, for budget number b. Returns the test errors, the validation
    errors and the largest gain into the output (PhyKAN only), each [function, start]."""
    functions = range(len(trainer.functions))
    first = 1000 * (b + 1)                              # every budget has its own new starts
    jobs = []
    for f in functions:
        for start in range(starts):
            jobs.append((f, chosen[f], first + start))
    result = trainer.fit(jobs, "final", budget)
    shape = len(functions), starts
    weights = result.best.reshape(*shape, -1)
    test = np.array([trainer.test(f, weights[f]) for f in functions])
    return test, lowest(result.curve).reshape(shape), largest_gain(trainer.network, result.best).reshape(shape)


def largest_gain(network, weights):
    """The largest gain of the filters into the output, for each row of weights."""
    if network.family != "phykan":
        return np.full(len(weights), np.nan)
    if network.output_bias:                     # the last weight is the bias
        network, weights = network.without_bias, weights[:, :-1]
    last = int(np.prod(network.shapes[-1]))
    raw_gains = weights[:, -last:].reshape(len(weights), -1, 3)[..., 0]
    gains = np.tanh(raw_gains / (2 * WIDTH))    # tanh(x / 2) = 2 sigmoid(x) - 1
    return network.output_gain * np.abs(gains).max(axis=1)


def trainer_of(network, alpha, numbers, engine):
    functions = [Function(network.inputs, alpha, number) for number in numbers]
    return Trainer(network, functions, engine)


def tune_model(network, alpha, numbers, engine, budgets=BUDGETS, starts=STARTS, previous=None):
    """Stage one. Returns what is saved:

    members     number of each function
    budgets     training iterations
    rates       every rate that was tried
    chosen      place of the chosen rate in `rates`, [function, budget]
    curves      validation errors, [function, rate, start, check]
    """
    curves, used, chosen = tune(trainer_of(network, alpha, numbers, engine), budgets, starts, previous)
    return dict(members=np.array(numbers), rates=np.array(LADDER)[used], budgets=np.array(budgets),
                curves=curves[:, used], chosen=np.searchsorted(used, chosen))


def run_model(network, alpha, numbers, engine, budgets=(*BUDGETS, LONGER), starts=STARTS):
    """Stage two. Returns the same as tune_model and, for the new networks at the chosen rate, each as
    [function, budget, start]:

    test            test errors
    validation      validation errors
    largest_gain    largest gain into the output (PhyKAN only)
    """
    found = tune_model(network, alpha, numbers, engine, budgets, starts)
    trainer = trainer_of(network, alpha, numbers, engine)
    places = np.array([LADDER.index(rate) for rate in found["rates"]])
    chosen = places[found["chosen"]]                    # places in LADDER, [function, budget]
    tests, validations, gains = [], [], []
    for b, budget in enumerate(budgets):
        test, validation, gain = train_and_test(trainer, b, budget, chosen[:, b], starts)
        tests.append(test)
        validations.append(validation)
        gains.append(gain)
    return dict(found, test=np.stack(tests, axis=1), validation=np.stack(validations, axis=1),
                largest_gain=np.stack(gains, axis=1))


def save(path, found):
    """Writes under another name first, so that a file with its final name is always whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.partial")
    with open(partial, "wb") as f:
        np.savez_compressed(f, **found)
    partial.replace(path)
