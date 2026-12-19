"""The network frame shared by PhyKAN and the MLP.

    x -> condition -> [layer -> normalisation -> activation] per hidden layer -> output layer

shape: the layer sizes as a string, inputs first and output last, e.g. "4-1-1-1".
The parts that differ between PhyKAN and an MLP come from phykan.py and mlp.py.
Parameter order (PyTorch's, used by the C++ trainer): PhyKAN output bias (a parameter of the
network itself, so listed first), hidden layers, normalisations, output layer. An MLP's output
layer has its own bias.
"""
import torch
from torch import nn

from .constants import T
from .mlp import MLP
from .normalisation import Normaliser, DTYPE
from .phykan import PhyKAN


def parse_shape(shape):
    sizes = [int(v) for v in shape.split("-")] if isinstance(shape, str) else list(shape)
    if len(sizes) < 3 or min(sizes) < 1:
        raise ValueError(f"shape needs inputs, at least one hidden layer and outputs: {shape}")
    return sizes


class Network(nn.Module):
    def __init__(self, network, shape, normalisation="none", value=None, seed=0,
                 filters=1, activation="silu", output_bias=True):
        super().__init__()
        self.spec = dict(network=network, shape="-".join(map(str, parse_shape(shape))),
                         normalisation=normalisation, value=value, filters=filters,
                         activation=activation, output_bias=output_bias)
        unit = PhyKAN(filters) if network == "phykan" else MLP(activation) if network == "mlp" else None
        if unit is None:
            raise ValueError("network must be 'phykan' or 'mlp'")
        self.unit = unit
        sizes = parse_shape(shape)
        hidden_bias = unit.hidden_bias and normalisation == "none"
        rng = torch.Generator().manual_seed(seed)
        self.hidden = nn.ModuleList(unit.layer(a, b, rng, hidden_bias) for a, b in zip(sizes[:-2], sizes[1:-1]))
        self.norms = nn.ModuleList(Normaliser(w, normalisation, value, learn_shift=unit.hidden_bias)
                                   for w in sizes[1:-1])
        self.output = unit.layer(sizes[-2], sizes[-1], rng, True)
        self.bias = nn.Parameter(torch.zeros((), dtype=DTYPE)) if network == "phykan" and output_bias else None

    @property
    def normalised(self):
        return self.spec["normalisation"] != "none"

    def forward(self, x, batch=False, calibrate=False, return_u=False):
        a = self.unit.condition(x)
        us = []
        for layer, norm in zip(self.hidden, self.norms):
            u = norm(layer(a), batch=batch, calibrate=calibrate)
            us.append(u)
            a = self.unit.activation(u)
        out = self.output(a)
        if self.bias is not None:
            out = out + self.bias
        out = out.squeeze(-1)
        return (out, us) if return_u else out

    @torch.no_grad()
    def calibrate(self, x):
        """Store mu, var from the states x, layer by layer."""
        self(x, calibrate=True)

    @torch.no_grad()
    def outside(self, x):
        """Fraction of (state, unit) pairs outside [-T, T] in each hidden layer, stored statistics."""
        _, us = self(x, return_u=True)
        return [float((u.abs() > T).double().mean()) for u in us]

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def statistics(self):
        """Stored (mu, var) of every hidden unit, layer by layer: array [units, 2]."""
        import numpy as np
        if not self.normalised:
            return np.empty((0, 2))
        return np.array([(m, v) for n in self.norms for m, v in zip(n.mu.tolist(), n.var.tolist())], dtype="d")

    @torch.no_grad()
    def load(self, flat, statistics):
        """Set all parameters from one flat array (parameter order) and the stored statistics."""
        offset = 0
        for p in self.parameters():
            p.copy_(torch.as_tensor(flat[offset:offset + p.numel()]).view_as(p))
            offset += p.numel()
        assert offset == len(flat)
        start = 0
        for n in self.norms:
            if n.kind != "none":
                w = len(n.mu)
                n.mu.copy_(torch.as_tensor(statistics[start:start + w, 0]))
                n.var.copy_(torch.as_tensor(statistics[start:start + w, 1]))
                start += w
        return self
