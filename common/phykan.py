"""What is specific to PhyKAN: band-pass filter edges and the sigmoid node.

Model of arXiv:2606.23742 (Methods 4.2-4.4): activities are frequency-encoded, each edge is
a sum of K band-pass filters (first-order high- and low-pass stages and a gain), gains in
[-1.5, 1.5], corner frequencies 10^(3.65 + 1.9 sigma), the FPAA frequency warp, and the node
sigmoid h = 1 / (1 + exp(-u / S)). Hidden nodes have no bias.
"""
import math

import torch
from torch import nn

from .constants import S
from .normalisation import DTYPE

_WARP = 4e6 / math.pi      # FPAA clock warp: nu_d = (1 / (pi T_clk)) arctan(pi nu T_clk), T_clk = 0.25 us


def encode(activity):
    """Frequency (Hz) presented to the filters for an activity in [0, 1]."""
    return _WARP * torch.atan(10 ** (3.65 + 1.5 * activity) / _WARP)


class FilterBank(nn.Module):
    """All edges between two layers, K filters per edge; raw parameters [inputs, outputs, K, 3].

    Start: raw gain ~ U[-0.5/K, 0.5/K]; both raw corners at K evenly spaced centres in
    [-1, 1] plus U[-0.005, 0.005] (as the PV-control and CartPole code of the paper).
    """

    def __init__(self, inputs, outputs, filters, rng):
        super().__init__()
        shape = (inputs, outputs, filters)
        centres = torch.linspace(-1, 1, filters, dtype=DTYPE).view(1, 1, filters, 1)
        cutoffs = centres + 0.01 * (torch.rand(*shape, 2, generator=rng, dtype=DTYPE) - 0.5)
        gains = (torch.rand(*shape, 1, generator=rng, dtype=DTYPE) - 0.5) / filters
        self.raw = nn.Parameter(torch.cat((gains, cutoffs), dim=-1))
        self.limit = 1.5            # physical gains range over +-limit (network.py raises it for the output edges)

    def physical(self):
        """Gain, low-pass corner (Hz) and high-pass corner (Hz) of every filter."""
        g, low, high = torch.sigmoid(self.raw / S).unbind(dim=-1)
        return 2 * self.limit * (g - 0.5), 10 ** (3.65 + 1.9 * low), 10 ** (3.65 + 1.9 * high)

    def forward(self, activity):
        gain, low, high = self.physical()
        nu = encode(activity)[:, :, None, None]           # [example, input, 1, 1]
        nu2 = nu.square()
        response = gain * low * nu * torch.rsqrt((nu2 + high.square()) * (nu2 + low.square()))
        return response.sum(dim=(1, 3))                   # [example, output]


class PhyKAN:
    """Building blocks network.py asks for."""
    hidden_bias = False                 # hidden nodes have no bias

    def __init__(self, filters=1):
        self.filters = filters

    def layer(self, inputs, outputs, rng, bias):
        return FilterBank(inputs, outputs, self.filters, rng)

    @staticmethod
    @torch.no_grad()
    def scale_output(layer, factor):
        """Start the output edges with `factor` times their physical gains: gain = 3 (sigmoid(raw / S) - 0.5),
        so the raw gain becomes S logit(0.5 + factor gain / 3). The corners are unchanged."""
        raw = layer.raw
        gain = 3 * (torch.sigmoid(raw[..., 0] / S) - 0.5)
        raw[..., 0] = S * torch.logit(0.5 + factor * gain / 3)

    @staticmethod
    def condition(x):                   # inputs pass through the node sigmoid first
        return torch.sigmoid(x / S)

    @staticmethod
    def activation(u):
        return torch.sigmoid(u / S)
