"""Training: many copies of one network at once, with Adam on all training points at every step.

    result = train(network, data, which, starts, rates, steps)

data    list of functions.Data
which   for each copy, the number of its data in that list
starts  starting weights, [copy, parameter]
rates   for each copy, its learning rate

Every CHECK_EVERY steps each copy is scored on its validation points, and the weights with the lowest score so far are
kept. There are two engines, and they do the same (checks/engines.py):

    generic.py      plain PyTorch, any computer. Read this one to see what training does.
    laptop.py       the same on an Apple graphics card, much faster (gpu/)
"""
from dataclasses import dataclass

import numpy as np

CHECK_EVERY = 100                               # steps between two looks at the validation points
BETA1, BETA2, EPSILON = 0.9, 0.999, 1e-8        # Adam, PyTorch's usual values


@dataclass
class Result:
    curve: np.ndarray           # validation error, [copy, check]; not a finite number if training diverged
    best: np.ndarray            # weights with the lowest validation error, [copy, parameter]
    last: np.ndarray            # weights after the last step, [copy, parameter]


def join(results):
    """Several results, one below the other."""
    return Result(curve=np.concatenate([r.curve for r in results]),
                  best=np.concatenate([r.best for r in results]),
                  last=np.concatenate([r.last for r in results]))


def get_engine(name):
    """The train function of an engine, and the PyTorch device it uses."""
    if name == "laptop":
        from smoothness.training import laptop
        return laptop.train, "mps"
    if name == "generic":
        from smoothness.training import generic
        return generic.train, "cpu"
    raise ValueError(f"Unknown engine {name}")
