"""What is specific to a standard network (MLP): weights, biases and the activation.

Orthogonal weights and zero biases at the start. Activation "silu": u * sigmoid(u);
"relu" is available for the photovoltaic comparison of the paper.
"""
import torch
from torch import nn

from .normalisation import DTYPE

ACTIVATIONS = {"silu": nn.functional.silu, "relu": torch.relu}


class MLP:
    """Building blocks network.py asks for."""
    hidden_bias = True

    def __init__(self, activation="silu"):
        self.activation = ACTIVATIONS[activation]

    def layer(self, inputs, outputs, rng, bias):
        layer = nn.Linear(inputs, outputs, bias=bias, dtype=DTYPE)
        nn.init.orthogonal_(layer.weight, generator=rng)
        if bias:
            nn.init.zeros_(layer.bias)
        return layer

    @staticmethod
    def condition(x):
        return x
