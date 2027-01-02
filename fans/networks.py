"""The four networks, at the same number of parameters. Input: the six fan speeds. Output: the reading of the sensor.

    PhyKAN Q            the PhyKAN of common/ with the Q filter and no hidden layer: filters on each input, added
    Additive sigmoid    sigmoid units that see one input each, added
    Standard sigmoid    one hidden layer; every unit sees all the inputs
    Standard SiLU       the same with SiLU units

Squared units. The sensor reads power, the square of the vibration. A network can therefore be built with the answer
of every unit squared before it is weighted and added. A squared Q filter is exactly the curve of one resonance.
"""
import torch

from common.constants import GAMMA
from common.network import Network
from common.normalisation import DTYPE
from common.phykan import FilterBank, encode
from fans.structure import FANS

NAMES = ("PhyKAN Q", "Additive sigmoid", "Standard sigmoid", "Standard SiLU")
UNITS_PER_INPUT = {55: 3, 109: 6, 163: 9}       # filters, or sigmoids, on each input
HIDDEN_UNITS = {55: 7, 109: 13, 163: 20}        # hidden units of the standard networks
OUTPUT_GAIN_LIMIT = 30.0                        # of the PhyKAN's filters, as in the Fourier study


class AdditiveSigmoid(torch.nn.Module):
    """output = c + the sum over inputs i and units j of v[i, j] sigmoid(w[i, j] x[i] + b[i, j])
    With squared units the sigmoid is squared."""
    normalised = False

    def __init__(self, units, seed, squared=False):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        shape = (FANS, units)
        slope = 4 * torch.randn(shape, generator=rng, dtype=DTYPE)
        centre = 2 * torch.rand(shape, generator=rng, dtype=DTYPE) - 1      # the sigmoids are spread over the speeds
        self.w = torch.nn.Parameter(slope)
        self.b = torch.nn.Parameter(-slope * centre)
        self.v = torch.nn.Parameter(torch.randn(shape, generator=rng, dtype=DTYPE) / (FANS * units) ** 0.5)
        self.c = torch.nn.Parameter(torch.zeros(1, dtype=DTYPE))
        self.squared = squared

    def forward(self, x, batch=False):
        units = torch.sigmoid(self.w * x[:, :, None] + self.b)
        if self.squared:
            units = units.square()
        return (self.v * units).sum(dim=(1, 2)) + self.c


class PowerFilters(FilterBank):
    """The Q filters of common/phykan.py with the answer of every filter squared before its gain:
    gain / (1 + Q^2 (f/c - c/f)^2), for the frequency f, the centre c and the sharpness Q of the filter."""

    def forward(self, activity):
        gain, centre, sharpness = self.physical()
        x = encode(activity)[:, :, None, None] / centre
        return (gain / (1 + (sharpness * (x - 1 / x)).square())).sum(dim=(1, 3))


def read_power(network):
    """Gives a PhyKAN without hidden layer the same filters with squared answers."""
    filters = network.output
    inputs, outputs, count, _ = filters.raw.shape
    squared = PowerFilters(inputs, outputs, count, torch.Generator(), filters.kind)
    squared.load_state_dict(filters.state_dict())
    squared.limit = filters.limit
    network.output = squared


def squared_sigmoid(u):
    return torch.sigmoid(u).square()


def speed_to_activity(x):
    """The speeds, from -1 to 1, as activities from 0 to 1, which the PhyKAN encodes as frequencies."""
    return (x + 1) / 2


def build(name, parameters, seed, squared=False):
    if name == "PhyKAN Q":
        network = Network("phykan", f"{FANS}-1", "fixed", GAMMA, seed=seed, filters=UNITS_PER_INPUT[parameters],
                          output_gain_limit=OUTPUT_GAIN_LIMIT, filter="q")
        network.unit.condition = speed_to_activity
        if squared:
            read_power(network)
        return network
    if name == "Additive sigmoid":
        return AdditiveSigmoid(UNITS_PER_INPUT[parameters], seed, squared)
    activation = {"Standard sigmoid": "sigmoid", "Standard SiLU": "silu"}[name]
    network = Network("mlp", f"{FANS}-{HIDDEN_UNITS[parameters]}-1", "none", seed=seed, activation=activation)
    if squared:
        if name != "Standard sigmoid":
            raise ValueError("squared units are part of the study for the sigmoid only")
        network.unit.activation = squared_sigmoid
    return network
