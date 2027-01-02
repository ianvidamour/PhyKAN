"""The networks: PhyKAN in three versions, and the standard network with three units.

    phykan      inputs -> a curve on every connection -> sum -> sigmoid node -> curves -> sum -> ... -> 3 outputs
                version "original"  the filter of the paper: gain, low corner, high corner
                version "q"         the filter with a trained sharpness: gain, centre, sharpness
                version "sigmoid"   a sigmoid in place of the filter: w sigmoid(a x + b)
    standard    inputs -> weights and biases -> units -> ... -> 3 outputs; unit "sigmoid", "silu" or "relu"

The curves of all three PhyKANs have three trained numbers, so the three versions differ only in the shape of the
curve. No network is normalised. Every network has one trained bias for each output.

The filters, the node and the standard layers are those of common/. ArmNetwork is the plain form, written for reading,
and it gives the starting weights. The networks are trained by training.py, which must give the same numbers
(checks/agreement.py).
"""
import math
from dataclasses import dataclass

import torch
from torch import nn

from common.constants import S as WIDTH
from common.mlp import ACTIVATIONS, MLP
from common.normalisation import DTYPE
from common.phykan import FilterBank

INPUTS, OUTPUTS = 6, 3
CURVES = 2                                      # on every connection of a PhyKAN
FILTER_KIND = {"original": "", "q": "q"}        # the names of the two filters in common/phykan.py
WORDS = {("phykan", "original"): "PhyKAN, original filter", ("phykan", "q"): "PhyKAN, Q filter",
         ("phykan", "sigmoid"): "Additive, sigmoid", ("standard", "sigmoid"): "Standard, sigmoid",
         ("standard", "silu"): "Standard, SiLU", ("standard", "relu"): "Standard, ReLU"}


@dataclass(frozen=True)
class Model:
    """What a network is, without its weights."""
    family: str                                 # "phykan" or "standard"
    version: str                                # the curve on the connections, or the unit
    hidden: tuple                               # nodes in each hidden layer

    @property
    def kind(self):
        return WORDS[self.family, self.version]

    @property
    def name(self):
        """Name used for the files, for example phykan_q_6-12-11-3."""
        return f"{self.family}_{self.version}_" + "-".join(str(n) for n in self.sizes)

    @property
    def sizes(self):
        return (INPUTS, *self.hidden, OUTPUTS)

    @property
    def parameters(self):
        return parameters_of(self.family, self.hidden)


def parameters_of(family, hidden):
    """Number of trained numbers."""
    sizes = (INPUTS, *hidden, OUTPUTS)
    count = 0
    for a, b in zip(sizes[:-1], sizes[1:]):
        if family == "phykan":
            count += a * b * CURVES * 3
        else:
            count += a * b + b                  # weights and biases; the last biases are the output biases
    return count + OUTPUTS if family == "phykan" else count


class SigmoidBank(nn.Module):
    """All connections between two layers, CURVES sigmoids on each: w sigmoid(a x + b). Numbers [from, to, curve, 3]:
    w, a, b. They start as PyTorch starts a layer of units with one input."""

    def __init__(self, inputs, outputs, curves, rng):
        super().__init__()
        raw = 2 * torch.rand(inputs, outputs, curves, 3, generator=rng, dtype=DTYPE) - 1
        raw[..., 0] /= math.sqrt(curves)
        self.raw = nn.Parameter(raw)

    def forward(self, activity):
        w, a, b = self.raw.unbind(dim=-1)
        return (w * torch.sigmoid(a * activity[:, :, None, None] + b)).sum(dim=(1, 3))


class ArmNetwork(nn.Module):
    def __init__(self, model, seed):
        super().__init__()
        self.model = model
        rng = torch.Generator().manual_seed(seed)
        layers = []
        for a, b in zip(model.sizes[:-1], model.sizes[1:]):
            if model.family == "standard":
                layers.append(MLP(model.version).layer(a, b, rng, bias=True))
            elif model.version == "sigmoid":
                layers.append(SigmoidBank(a, b, CURVES, rng))
            else:
                layers.append(FilterBank(a, b, CURVES, rng, FILTER_KIND[model.version]))
        self.layers = nn.ModuleList(layers)
        if model.family == "phykan":            # the last layer of a standard network has its own biases
            self.bias = nn.Parameter(torch.zeros(OUTPUTS, dtype=DTYPE))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if i > 0:                           # x is the sum arriving at each hidden node
                x = self.node(x)
            x = layer(x)
        return x + self.bias if self.model.family == "phykan" else x

    def node(self, total):
        if self.model.family == "phykan":
            return torch.sigmoid(total / WIDTH)
        return ACTIVATIONS[self.model.version](total)
