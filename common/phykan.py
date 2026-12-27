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

# The standard of the repository: the values of the paper (arXiv:2606.23742, section 4.2, Eqs. 3, 6, 7 and 22).
ENCODE_LOG_F0, ENCODE_LOG_SPAN = 3.65, 1.5     # an activity x in [0, 1] becomes the frequency 10^(3.65 + 1.5 x), 4.5 to 141 kHz
CORNER_LOG_F0, CORNER_LOG_SPAN = 3.65, 1.9     # corner frequencies 10^(3.65 + 1.9 sigma), 4.5 to 355 kHz
GAIN_LIMIT = 1.5                               # physical gains in [-1.5, 1.5]
# The Q filter (kind "q"): a centre c in the corner range and a sharpness Q, response g / sqrt(1 + Q^2 (f/c - c/f)^2).
Q_LOG_F0, Q_LOG_SPAN = -1, 2                   # Q = 10^(-1 + 2 sigma), from 0.1 to 10
Q_START = 0.5                                  # the corner filter with both corners at c is the Q filter with Q = 0.5 and half the gain
# common/fast_trainer/trainer.cpp repeats these numbers in C++; change both together.
_WARP = 4e6 / math.pi      # FPAA clock warp: nu_d = (1 / (pi T_clk)) arctan(pi nu T_clk), T_clk = 0.25 us


def encode(activity):
    """Frequency (Hz) presented to the filters for an activity in [0, 1]."""
    return _WARP * torch.atan(10 ** (ENCODE_LOG_F0 + ENCODE_LOG_SPAN * activity) / _WARP)


class FilterBank(nn.Module):
    """All edges between two layers, K filters per edge; raw parameters [inputs, outputs, K, 3].

    Start: raw gain ~ U[-0.5/K, 0.5/K]; both raw corners at K evenly spaced centres in
    [-1, 1] plus U[-0.005, 0.005] (as the PV-control and CartPole code of the paper).
    kind "q": raw gain, centre and sharpness. It starts from the same random numbers as the corner filter, as the
    same function: the centre at the low corner, Q = Q_START and half the physical gain.
    """

    def __init__(self, inputs, outputs, filters, rng, kind=""):
        super().__init__()
        shape = (inputs, outputs, filters)
        centres = torch.linspace(-1, 1, filters, dtype=DTYPE).view(1, 1, filters, 1)
        cutoffs = centres + 0.01 * (torch.rand(*shape, 2, generator=rng, dtype=DTYPE) - 0.5)
        gains = (torch.rand(*shape, 1, generator=rng, dtype=DTYPE) - 0.5) / filters
        if kind == "q":
            gains = S * torch.logit(0.5 + (torch.sigmoid(gains / S) - 0.5) / 2)
            s = (math.log10(Q_START) - Q_LOG_F0) / Q_LOG_SPAN
            cutoffs = torch.cat((cutoffs[..., :1], torch.full_like(cutoffs[..., :1], S * math.log(s / (1 - s)))), dim=-1)
        elif kind:
            raise ValueError(f"filter kind must be '' or 'q': {kind}")
        self.kind = kind
        self.raw = nn.Parameter(torch.cat((gains, cutoffs), dim=-1))
        self.limit = GAIN_LIMIT     # physical gains range over +-limit (network.py raises it for the output edges)

    def physical(self):
        """Gain, low-pass corner (Hz) and high-pass corner (Hz) of every filter; kind "q": gain, centre (Hz) and Q."""
        g, low, high = torch.sigmoid(self.raw / S).unbind(dim=-1)
        if self.kind == "q":
            return 2 * self.limit * (g - 0.5), 10 ** (CORNER_LOG_F0 + CORNER_LOG_SPAN * low), 10 ** (Q_LOG_F0 + Q_LOG_SPAN * high)
        return 2 * self.limit * (g - 0.5), 10 ** (CORNER_LOG_F0 + CORNER_LOG_SPAN * low), 10 ** (CORNER_LOG_F0 + CORNER_LOG_SPAN * high)

    def forward(self, activity):
        gain, low, high = self.physical()
        nu = encode(activity)[:, :, None, None]           # [example, input, 1, 1]
        if self.kind == "q":
            x = nu / low                                   # low: the centre, high: Q
            return (gain * torch.rsqrt(1 + (high * (x - 1 / x)).square())).sum(dim=(1, 3))
        nu2 = nu.square()
        response = gain * low * nu * torch.rsqrt((nu2 + high.square()) * (nu2 + low.square()))
        return response.sum(dim=(1, 3))                   # [example, output]


class PhyKAN:
    """Building blocks network.py asks for."""
    hidden_bias = False                 # hidden nodes have no bias

    def __init__(self, filters=1, kind=""):
        self.filters, self.kind = filters, kind

    def layer(self, inputs, outputs, rng, bias):
        return FilterBank(inputs, outputs, self.filters, rng, self.kind)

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
