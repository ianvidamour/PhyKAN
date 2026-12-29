"""What is specific to a standard network (MLP): weights, biases and the activation.

Orthogonal weights and zero biases at the start. Activation "silu": u * sigmoid(u);
"relu" is available for the photovoltaic comparison of the paper; "sigmoid" is the logistic sigmoid.
"""
import torch
from torch import nn

from .normalisation import DTYPE

ACTIVATIONS = {"silu": nn.functional.silu, "relu": torch.relu, "sigmoid": torch.sigmoid}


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
    @torch.no_grad()
    def scale_output(layer, factor):
        """Start the output layer with `factor` times its weights (its bias starts at zero)."""
        layer.weight.mul_(factor)

    @staticmethod
    def condition(x):
        return x
