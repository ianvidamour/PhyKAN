"""The PhyKAN with memristors on its connections, for the Fourier smoothness study.

It is the PhyKAN of that study (fourier/smoothness/networks.py) with another curve on every connection. Everything else
is inherited: the layers, the nodes, the normalisation rule, the limits of the gains and the bias of the output. A curve
has three trained numbers, as a filter has:

    filter      gain, centre, sharpness
    memristor   gain, shift of the input, state of the memristor
"""
import math
from dataclasses import dataclass

import torch

from common.constants import GAMMA as SCALE, S as WIDTH
from common.phykan import GAIN_LIMIT
from development.memristor.paper_unit.circuit import response
from smoothness.networks import Network, joined, standardise

# The shift is subtracted from the input, which is between 0 and 1. These limits let the corner of any curve be anywhere
# in that range, or just outside it, where the curve is a straight line.
SHIFT = (-0.7, 1.0)
INPUTS, OUTPUT_GAIN = 5, 30                     # as the other PhyKANs of the study


@dataclass(frozen=True)
class MemristorNetwork(Network):
    """filters: here, the memristor circuits on each connection, for each layer of connections."""

    @property
    def name(self):
        """For example memristor_5d_0_c4_gain30_bias."""
        widths = joined(self.hidden) if self.hidden else "0"
        return f"memristor_{self.inputs}d_{widths}_c{joined(self.filters)}_gain{self.output_gain:g}_bias"

    def start_filters(self):
        """The shifts of the k curves of a connection are spread evenly, as the corners of the filters are. Every
        memristor starts half way between its two ends. The gains are small and random, as those of the filters."""
        parts = []
        for a, b, k, _ in self.shapes:
            raw = torch.stack((torch.linspace(-1, 1, k), torch.zeros(k)), dim=1).repeat(a, b, 1, 1)
            raw = raw + (torch.rand(raw.shape) - 0.5) * 0.01
            gains = (2 * torch.rand((a, b, k, 1)) - 1) * math.sqrt(6 / (k * (a + b)))
            parts.append(torch.cat((gains, raw), dim=3))
        parts[-1][..., 0] /= self.output_gain
        return parts

    def phykan_output(self, arrays, x, first):
        activity = x
        for raw in arrays[:-1]:
            z = SCALE * standardised(connections(activity, raw, GAIN_LIMIT), first)
            activity = torch.sigmoid(z / WIDTH)
        return connections(activity, arrays[-1], self.output_gain)[:, 0]


def standardised(z, first):
    """The rows from `first` on are the training points."""
    return standardise(z, z[first:])


def trained_numbers(raw, limit):
    """Raw numbers, [..., 3], to the gain, the shift and the state."""
    s = torch.sigmoid(raw / WIDTH)
    return limit * (2 * s[..., 0] - 1), SHIFT[0] + (SHIFT[1] - SHIFT[0]) * s[..., 1], s[..., 2]


def connections(activity, raw, limit):
    """Sum of the curves arriving at each node of the next layer, [point, to]. activity: [point, from]; raw: [from, to,
    curve, 3]."""
    gain, shift, state = trained_numbers(raw, limit)
    return (gain * response(activity[:, :, None, None] - shift, state)).sum(dim=(1, 3))


def models():
    """The three PhyKANs of the study, with memristors: 0, 1 and 2 hidden layers, 61 parameters each."""
    found = []
    for hidden, circuits in (((), (4,)), ((1,), (3, 5)), ((1, 1), (3, 2, 3))):
        found.append(MemristorNetwork("phykan", INPUTS, hidden, circuits, filter="memristor",
                                      normalisation="fixed" if hidden else "none", output_gain=OUTPUT_GAIN,
                                      output_bias=True))
    return found


def model(name):
    for network in models():
        if network.name == name:
            return network
    raise ValueError(f"no memristor network is called {name}")
