"""The six functions of the regression study. Each has inputs drawn uniformly from a box and one output, no noise."""
import math

import torch

INPUTS = {"cosine": 2, "arm": 3, "friedman": 5, "wave": 1, "bump": 2, "feedback": 4}      # number of inputs


def draw(function, count, seed):
    """`count` examples of a function: inputs [count, inputs] and outputs [count]."""
    rng = torch.Generator().manual_seed(seed)
    x = torch.rand(count, INPUTS[function], generator=rng, dtype=torch.float64)            # uniform in [0, 1]
    if function in ("arm", "feedback"):
        x = 2 * x - 1                                                                      # uniform in [-1, 1]

    if function == "cosine":            # a cosine map of two inputs
        c = torch.cos(x[:, 0])
        y = c + x[:, 1] * c ** 2
    elif function == "arm":             # horizontal position of a three-link arm, inputs are the joint angles
        angles = torch.cumsum(x, dim=1)
        y = torch.cos(angles).mean(dim=1)
    elif function == "friedman":        # Friedman 1, divided by 30
        y = (10 * torch.sin(math.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4]) / 30
    elif function == "wave":            # two cycles of a sine
        y = torch.sin(4 * math.pi * x[:, 0])
    elif function == "bump":            # a localised peak
        distance2 = (x[:, 0] - 0.35) ** 2 + (x[:, 1] - 0.65) ** 2
        y = torch.exp(-distance2 / (2 * 0.15 ** 2))
    elif function == "feedback":        # four inputs with an interaction, through a tanh
        y = torch.tanh(x[:, 0] + x[:, 1] * x[:, 2] - x[:, 3])
    else:
        raise ValueError(function)
    return x, y
