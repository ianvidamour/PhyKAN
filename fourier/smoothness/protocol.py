"""The protocol: how a network is tuned, trained and tested. One network and several members of a family of functions at a time.

    tune_model      stage one, to choose the architecture. 25 networks at each of six learning rates, for every budget. If the rate with
                    the lowest median validation error at a budget is the smallest or the largest one tried, one more is trained, until it is
                    not. With `previous`, it continues from a saved file and trains only the rates that are missing.
    run_model       stage two, to measure the winners on new members. The same tuning, now for every budget, and then 25 new networks at the
                    chosen rate for exactly the budget. Every network keeps the weights that had its lowest validation error, and is
                    scored once on the test points, which played no part before.

Every budget is an experiment of its own. The tuning saves time in one way: the learning rate never changes during training, so the first
500 iterations of a run of 10,000 are a run of 500, and one long run serves for all budgets.
"""
import os

import numpy as np
import torch
from torch.func import vmap

from smoothness.functions import Function, test_data, training_data
from smoothness.networks import WIDTH, start_seed
from smoothness.training import CHECK_EVERY, get_engine

RATES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)         # the learning rates that are always tried
BUDGETS = (500, 1000, 2000, 5000, 10_000)               # training iterations. The architectures are chosen at the last one
LONGER = 20_000                                         # the winners also run this long, only to see how the curves continue
STARTS = 25                                             # networks at each rate

# Every rate that can be tried: 1e-7, 3e-7, 1e-6 ... 100, 300. Below, a rate is given by its place in this list.
LADDER = tuple(float(f'{digit}e{power}') for power in range(-7, 3) for digit in (1, 3))
NEIGHBOURS = (-1, 0, 1)                                 # the rates that must have been tried: below, the chosen one, above


def lowest(curves, budget=None):
    """The lowest validation error of each network, within a budget. Infinite if training diverged from the beginning or the rate was not tried."""
    curves = curves if budget is None else curves[..., :budget // CHECK_EVERY]
    return np.where(np.isfinite(curves), curves, np.inf).min(axis=-1)


def choose(curves, budgets, summary=np.median):
    """The chosen rate for each function and budget, [function, budget]. curves: validation errors, [function, rate, start, check]."""
    return np.stack([summary(lowest(curves, budget), axis=2).argmin(axis=1) for budget in budgets], axis=1)


class Trainer:
    """Trains one model on several functions at once."""

    def __init__(self, network, functions, engine):
        self.network, self.functions = network, functions
        self.train, self.device = get_engine(engine)
        self.data = [training_data(function) for function in functions]

    def fit(self, jobs, stream, budget):
        """One network for each job: (place of the function, place of the rate, number of the start). A start serves for every rate."""
        weights = {(f, start): self.network.start(start_seed(stream, self.functions[f], self.network, start)).numpy()
                   for f, start in {(f, start) for f, _, start in jobs}}
        return self.train(self.network, self.data, which=[f for f, _, _ in jobs],
                          starts=np.array([weights[f, start] for f, _, start in jobs]),
                          rates=[LADDER[rate] for _, rate, _ in jobs], steps=budget)

    def test(self, f, weights):
        """Test error on one function of each row of weights. Infinite if training diverged."""
        x, y = (v.to(self.device) for v in test_data(self.functions[f]))
        training = self.data[f].x.to(self.device)       # sets the means and variances of a normalised network
        error = vmap(lambda w: ((self.network.predict(w, x, training) - y) ** 2).mean())
        errors = np.concatenate([error(torch.tensor(part).to(self.device)).cpu().numpy() for part in np.array_split(weights, 3)])
        return np.where(np.isfinite(errors), errors, np.inf)


def tune(trainer, budgets, starts, previous=None):
    """Returns the validation errors, [function, rate, start, check], the rates tried and the chosen rates. previous: (curves, rates) of a
    saved file of the same functions; a rate counts as tried for a function if anything of it was saved."""
    functions = range(len(trainer.functions))
    curves = np.full((len(functions), len(LADDER), starts, budgets[-1] // CHECK_EVERY), np.nan, dtype=np.float32)
    tried = set()
    if previous is not None:
        old, rates = previous
        assert old.shape[0] == len(functions) and old.shape[2:] == curves.shape[2:], 'the saved file does not match'
        for i, rate in enumerate(rates):
            place = LADDER.index(float(rate))
            curves[:, place] = old[:, i]
            tried |= {(f, place) for f in functions if not np.isnan(old[f, i]).all()}
    wanted = {(f, LADDER.index(rate)) for f in functions for rate in RATES} - tried     # a fresh run: only the six rates
    if tried:                                           # a saved search: its results are real, so its edges can be checked now
        wanted |= neighbours(curves, budgets) - tried
    while wanted:
        jobs = [(f, rate, start) for f, rate in sorted(wanted) for start in range(starts)]
        for (f, rate, start), curve in zip(jobs, trainer.fit(jobs, 'tuning', budgets[-1]).curve):
            curves[f, rate, start] = curve
        tried |= wanted
        wanted = neighbours(curves, budgets) - tried
    return curves, sorted({rate for _, rate in tried}), choose(curves, budgets)


def neighbours(curves, budgets):
    """Both neighbours of every chosen rate must have been tried; if one was not, the rate was at the edge. Only for results that exist: a
    chosen rate at either end of LADDER (also what an untried function would give) stops the run instead of reaching outside it."""
    chosen = choose(curves, budgets)
    assert 0 < chosen.min() and chosen.max() < len(LADDER) - 1, 'the best rate is outside LADDER'
    return {(f, rate + step) for f in range(len(chosen)) for rate in chosen[f].tolist() for step in NEIGHBOURS}


def train_and_test(trainer, b, budget, chosen, starts):
    """New networks at the chosen rate of each function. Returns the test errors, the validation errors and the largest gain into the output
    (PhyKAN only), each [function, start]."""
    functions, first = range(len(trainer.functions)), 1000 * (b + 1)            # every budget has its own new starts
    result = trainer.fit([(f, chosen[f], first + start) for f in functions for start in range(starts)], 'final', budget)
    shape = len(functions), starts
    weights = result.best.reshape(*shape, -1)
    test = np.array([trainer.test(f, weights[f]) for f in functions])
    return test, lowest(result.curve).reshape(shape), largest_gain(trainer.network, result.best).reshape(shape)


def largest_gain(network, weights):
    """The largest gain of the filters into the output, for each row of weights."""
    if network.family != 'phykan':
        return np.full(len(weights), np.nan)
    if network.output_bias:                     # the last weight is the bias
        network, weights = network.without_bias, weights[:, :-1]
    last = int(np.prod(network.shapes[-1]))
    raw = weights[:, -last:].reshape(len(weights), -1, 3)[..., 0]
    return network.output_gain * np.abs(np.tanh(raw / (2 * WIDTH))).max(axis=1)      # tanh(x / 2) = 2 sigmoid(x) - 1


def trainer_of(network, alpha, numbers, engine):
    return Trainer(network, [Function(network.inputs, alpha, number) for number in numbers], engine)


def tune_model(network, alpha, numbers, engine, budgets=BUDGETS, starts=STARTS, previous=None):
    """Stage one. Returns what is saved:

    members     number of each function                     budgets     training iterations
    rates       every rate that was tried                   chosen      place of the chosen rate in `rates`, [function, budget]
    curves      validation errors, [function, rate, start, check]
    """
    curves, used, chosen = tune(trainer_of(network, alpha, numbers, engine), budgets, starts, previous)
    return dict(members=np.array(numbers), rates=np.array(LADDER)[used], budgets=np.array(budgets), curves=curves[:, used],
                chosen=np.searchsorted(used, chosen))


def run_model(network, alpha, numbers, engine, budgets=(*BUDGETS, LONGER), starts=STARTS):
    """Stage two. Returns the same as tune_model and, for the new networks at the chosen rate, each [function, budget, start]:

    test        test errors             validation  validation errors           largest_gain    largest gain into the output (PhyKAN only)
    """
    found = tune_model(network, alpha, numbers, engine, budgets, starts)
    trainer, places = trainer_of(network, alpha, numbers, engine), [LADDER.index(rate) for rate in found['rates']]
    chosen = np.array(places)[found['chosen']]
    test, validation, gains = zip(*(train_and_test(trainer, b, budget, chosen[:, b], starts) for b, budget in enumerate(budgets)))
    return dict(found, test=np.stack(test, axis=1), validation=np.stack(validation, axis=1), largest_gain=np.stack(gains, axis=1))


def save(path, found):
    """Writes under another name first, so that a file with its final name is always whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f'.{os.getpid()}.partial')
    with open(partial, 'wb') as f:
        np.savez_compressed(f, **found)
    partial.replace(path)
