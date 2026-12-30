"""The network frame shared by PhyKAN and the MLP.

    x -> condition -> [layer -> normalisation -> activation] per hidden layer -> output layer

shape: the layer sizes as a string, inputs first and output last, e.g. "4-1-1-1". "4-1" has no hidden layer: the
inputs go straight to the output edges.
A network with no hidden layer has no node where the normalisation subtracts the mean of a sum of edges. With
normalisation "fixed", "batchnorm" or "centre" it therefore subtracts the mean of its output sum (no scale: no sigmoid
follows), during training as for a hidden node; common/CENTRING.md gives the reason. After training the stored
mean is a constant: plain_bias() gives the bias of the same network written without the subtraction.
The parts that differ between PhyKAN and an MLP come from phykan.py and mlp.py.
output_scale: the output layer starts at this multiple of its usual start (protocol 2: 0.01, so that the
untrained controller acts with mean near zero and almost no dependence on the state). For an MLP its weights
are scaled; for PhyKAN the physical gains of its edges. The output bias (MLP layer, PhyKAN scalar) starts at 0.
output_gain_limit: PhyKAN only; the output edges' physical gains range over +-output_gain_limit (default 1.5, the
range of every other edge).
filter: PhyKAN only; '' the corner filter of the paper, 'q' the Q filter (common/phykan.py).
Parameter order (PyTorch's, used by the C++ trainer): PhyKAN output bias (a parameter of the
network itself, so listed first), hidden layers, normalisations, output layer. An MLP's output
layer has its own bias.
"""
import numpy as np
import torch
from torch import nn

from .constants import T
from .mlp import MLP
from .normalisation import Normaliser, DTYPE, CENTRE
from .phykan import PhyKAN, S


def parse_shape(shape):
    sizes = [int(v) for v in shape.split("-")] if isinstance(shape, str) else list(shape)
    if len(sizes) < 2 or min(sizes) < 1:
        raise ValueError(f"shape needs inputs and outputs: {shape}")
    return sizes


class Network(nn.Module):
    def __init__(self, network, shape, normalisation="none", value=None, seed=0,
                 filters=1, activation="silu", output_bias=True, output_scale=1.0, output_gain_limit=1.5, filter=""):
        super().__init__()
        sizes = parse_shape(shape)
        self.spec = dict(network=network, shape="-".join(str(v) for v in sizes),
                         normalisation=normalisation, value=value, filters=filters,
                         activation=activation, output_bias=output_bias, output_scale=output_scale,
                         output_gain_limit=output_gain_limit, filter=filter)
        if network == "phykan":
            unit = PhyKAN(filters, filter)
        elif network == "mlp":
            unit = MLP(activation)
        else:
            raise ValueError("network must be 'phykan' or 'mlp'")
        self.unit = unit
        hidden_bias = unit.hidden_bias and normalisation == "none"
        rng = torch.Generator().manual_seed(seed)
        # Hidden layer l goes from sizes[l] to sizes[l + 1]; each is followed by its normalisation.
        hidden, norms = [], []
        for l in range(len(sizes) - 2):
            hidden.append(unit.layer(sizes[l], sizes[l + 1], rng, hidden_bias))
            norms.append(Normaliser(sizes[l + 1], normalisation, value, learn_shift=unit.hidden_bias))
        self.hidden = nn.ModuleList(hidden)
        self.norms = nn.ModuleList(norms)
        # No hidden layer: the output sum is centred instead (see the top of this file).
        if not hidden and normalisation != "none":
            self.centre = Normaliser(sizes[-1], CENTRE)
        else:
            self.centre = None
        self.output = unit.layer(sizes[-2], sizes[-1], rng, True)
        if output_scale != 1.0:          # a smaller start: the output is output_scale times the usual one
            unit.scale_output(self.output, output_scale)
        if network == "phykan" and output_gain_limit != 1.5:
            # A wider range for the output edges' physical gains (+-output_gain_limit instead of +-1.5; added
            # 26 December 2026 for the 4-1-1 network, whose output gain otherwise stops at the limit). The starting
            # physical gains are kept: the raw gains are solved again for the new range.
            with torch.no_grad():
                start = self.output.physical()[0]
                self.output.limit = output_gain_limit
                self.output.raw[..., 0] = S * torch.logit(0.5 + start / (2 * output_gain_limit))
        if network == "phykan" and output_bias:
            self.bias = nn.Parameter(torch.zeros((), dtype=DTYPE))
        else:
            self.bias = None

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
        if self.centre is not None:
            out = self.centre(out, batch=batch, calibrate=calibrate)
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

    def normalisers(self):
        """Every part that stores a mean and a variance: the hidden layers' normalisations, then a centred output."""
        return [*self.norms] + ([self.centre] if self.centre is not None else [])

    def plain_bias(self):
        """Output bias of the same network written without the centring of its output sum: the stored mean is a
        constant after training, so it goes into the bias (the value to set on the hardware)."""
        centre = 0.0 if self.centre is None else float(self.centre.mu[0])
        return float(self.bias) - centre      # PhyKAN: its bias is a scalar of the network

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def statistics(self):
        """Stored (mu, var) of every hidden unit, layer by layer, then of a centred output: array [units, 2]."""
        if not self.normalised:
            return np.empty((0, 2))
        rows = []
        for norm in self.normalisers():
            for j in range(len(norm.mu)):
                rows.append((float(norm.mu[j]), float(norm.var[j])))
        return np.array(rows, dtype="d")

    @torch.no_grad()
    def load(self, flat, statistics):
        """Set all parameters from one flat array (parameter order) and the stored statistics."""
        offset = 0
        for p in self.parameters():
            p.copy_(torch.as_tensor(flat[offset:offset + p.numel()]).view_as(p))
            offset += p.numel()
        assert offset == len(flat)
        start = 0
        for n in self.normalisers():
            if n.kind != "none":
                w = len(n.mu)
                n.mu.copy_(torch.as_tensor(statistics[start:start + w, 0]))
                n.var.copy_(torch.as_tensor(statistics[start:start + w, 1]))
                start += w
        return self
