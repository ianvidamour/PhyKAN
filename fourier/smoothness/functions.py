"""The functions that the networks learn, and their data points.

Every function is a sum over the inputs, y = f1(x1) + f2(x2) + ... Each part is a sum of 100 waves with random phases,
and wave k has strength k^-alpha: the larger alpha, the smoother the function.
"""
from dataclasses import dataclass

import numpy as np
import torch

from smoothness.seeds import seed

HARMONICS = 100                                 # waves for each input
TRAIN, VALIDATION, TEST = 1280, 320, 16384      # number of points


@dataclass(frozen=True)
class Function:
    """One random function. All networks that learn it get exactly the same data."""
    inputs: int
    alpha: float
    number: int                                 # 1, 2, ...

    @property
    def address(self):
        return self.inputs, round(1000 * self.alpha), self.number

    def __call__(self, x):
        """Value at each row of x, [point, input], scaled to variance 1."""
        x = np.asarray(x, dtype=np.float64)
        random = np.random.default_rng(seed("function", *self.address))
        phases = random.uniform(0, 2 * np.pi, (self.inputs, HARMONICS))
        k = np.arange(1, HARMONICS + 1)
        strength = k ** -float(self.alpha)
        total = 0
        for i in range(self.inputs):
            waves = np.cos(2 * np.pi * np.outer(x[:, i], k) + phases[i])         # [point, wave]
            total = total + waves @ strength
        return total / np.sqrt(self.inputs * np.sum(strength ** 2) / 2)

    def points(self, count, stream):
        """`count` points spread evenly over the inputs (a Sobol sequence), and the function there."""
        sobol = torch.quasirandom.SobolEngine(self.inputs, scramble=True, seed=seed(stream, *self.address))
        x = sobol.draw(count, dtype=torch.float64)
        return x.float(), torch.tensor(self(x), dtype=torch.float32)


@dataclass
class Data:
    x: torch.Tensor             # training points, [point, input], each input between 0 and 1
    y: torch.Tensor
    x_val: torch.Tensor         # validation points
    y_val: torch.Tensor


def training_data(function):
    """Training and validation points. The test points are deliberately not available here."""
    x, y = function.points(TRAIN + VALIDATION, "points")
    order = np.random.default_rng(seed("split", *function.address)).permutation(TRAIN + VALIDATION)
    train, val = torch.as_tensor(order[:TRAIN]), torch.as_tensor(order[TRAIN:])
    return Data(x[train], y[train], x[val], y[val])


def test_data(function):
    return function.points(TEST, "test points")
