"""The PhyKAN with memristors on its connections, for the Fourier smoothness study.

It is the PhyKAN of that study (fourier/smoothness/networks.py) with another curve on every connection. Everything else
is inherited: the layers, the nodes, the normalisation rule, the limits of the gains and the bias of the output. A curve
has three trained numbers, as a filter has:

    filter      gain, centre, sharpness
    memristor   gain, shift of the input, state of the memristor

There are two versions. In the first, as submitted, the shift can make the input voltage of a circuit negative. The
circuit was designed for positive voltages, so in the second version (positive=True) the shift can only be added. The
corner of a curve is then always at the low end of the input; to have corners at the high end too, every second curve
receives 1 - x in place of x.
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
SHIFT_POSITIVE = (-0.7, 0.0)                    # subtracting a negative number: the voltage is from 0 to 1.7
INPUTS, OUTPUT_GAIN = 5, 30                     # as the other PhyKANs of the study


@dataclass(frozen=True)
class MemristorNetwork(Network):
    """filters: here, the memristor circuits on each connection, for each layer of connections."""
    positive: bool = False                      # True: the input voltage of every circuit is positive

    @property
    def shift_limits(self):
        return SHIFT_POSITIVE if self.positive else SHIFT

    @property
    def name(self):
        """For example memristor_5d_0_c4_gain30_bias, or memristor_positive_5d_0_c4_gain30_bias."""
        kind = "memristor_positive" if self.positive else "memristor"
        widths = joined(self.hidden) if self.hidden else "0"
        return f"{kind}_{self.inputs}d_{widths}_c{joined(self.filters)}_gain{self.output_gain:g}_bias"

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
            z = SCALE * standardised(connections(activity, raw, GAIN_LIMIT, self.positive), first)
            activity = torch.sigmoid(z / WIDTH)
        return connections(activity, arrays[-1], self.output_gain, self.positive)[:, 0]


def standardised(z, first):
    """The rows from `first` on are the training points."""
    return standardise(z, z[first:])


def trained_numbers(raw, limit, shifts=SHIFT):
    """Raw numbers, [..., 3], to the gain, the shift and the state."""
    s = torch.sigmoid(raw / WIDTH)
    return limit * (2 * s[..., 0] - 1), shifts[0] + (shifts[1] - shifts[0]) * s[..., 1], s[..., 2]


def connections(activity, raw, limit, positive=False):
    """Sum of the curves arriving at each node of the next layer, [point, to]. activity: [point, from]; raw: [from, to,
    curve, 3]."""
    gain, shift, state = trained_numbers(raw, limit, SHIFT_POSITIVE if positive else SHIFT)
    return (gain * response(voltages(activity, shift, positive), state)).sum(dim=(1, 3))


def voltages(activity, shift, positive):
    """Input voltage of every circuit, [point, from, to, curve]."""
    x = activity[:, :, None, None].expand(-1, *shift.shape)
    if positive:
        number = torch.arange(shift.numel(), device=x.device).reshape(shift.shape)      # of each curve in its layer
        x = torch.where(number % 2 == 1, 1 - x, x)
    return x - shift


def models(positive=False):
    """The three PhyKANs of the study, with memristors: 0, 1 and 2 hidden layers, 61 parameters each."""
    found = []
    for hidden, circuits in (((), (4,)), ((1,), (3, 5)), ((1, 1), (3, 2, 3))):
        found.append(MemristorNetwork("phykan", INPUTS, hidden, circuits, filter="memristor",
                                      normalisation="fixed" if hidden else "none", output_gain=OUTPUT_GAIN,
                                      output_bias=True, positive=positive))
    return found


def model(name):
    for network in models() + models(positive=True):
        if network.name == name:
            return network
    raise ValueError(f"no memristor network is called {name}")
