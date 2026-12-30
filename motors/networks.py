"""The four networks, at the same number of parameters. Input: the four shaft angles. Output: the command.

    PhyKAN Q            the PhyKAN of common/ with the Q filter and no hidden layer: filters on each input, added
    Additive sigmoid    sigmoid units that see one input each, added
    Standard sigmoid    one hidden layer; every unit sees all the inputs
    Standard SiLU       the same with SiLU units
"""
import torch

from common.constants import GAMMA
from common.network import Network
from common.normalisation import DTYPE
from motors.rig import MACHINES

NAMES = ("PhyKAN Q", "Additive sigmoid", "Standard sigmoid", "Standard SiLU")
UNITS_PER_INPUT = {37: 3, 73: 6, 109: 9}        # filters, or sigmoids, on each input
HIDDEN_UNITS = {37: 6, 73: 12, 109: 18}         # hidden units of the standard networks
OUTPUT_GAIN_LIMIT = 30.0                        # of the PhyKAN's filters, as in the Fourier study


class AdditiveSigmoid(torch.nn.Module):
    """output = c + the sum over inputs i and units j of v[i, j] sigmoid(w[i, j] x[i] + b[i, j])"""
    normalised = False

    def __init__(self, units, seed):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        shape = (MACHINES, units)
        slope = 4 * torch.randn(shape, generator=rng, dtype=DTYPE)
        centre = 2 * torch.rand(shape, generator=rng, dtype=DTYPE) - 1      # the sigmoids are spread over the turn
        self.w = torch.nn.Parameter(slope)
        self.b = torch.nn.Parameter(-slope * centre)
        self.v = torch.nn.Parameter(torch.randn(shape, generator=rng, dtype=DTYPE) / (MACHINES * units) ** 0.5)
        self.c = torch.nn.Parameter(torch.zeros(1, dtype=DTYPE))

    def forward(self, x, batch=False):
        units = torch.sigmoid(self.w * x[:, :, None] + self.b)
        return (self.v * units).sum(dim=(1, 2)) + self.c


def angle_to_activity(x):
    """The angles, from -1 to 1, as activities from 0 to 1, which the PhyKAN encodes as frequencies."""
    return (x + 1) / 2


def build(name, parameters, seed):
    if name == "PhyKAN Q":
        network = Network("phykan", f"{MACHINES}-1", "fixed", GAMMA, seed=seed, filters=UNITS_PER_INPUT[parameters],
                          output_gain_limit=OUTPUT_GAIN_LIMIT, filter="q")
        network.unit.condition = angle_to_activity
        return network
    if name == "Additive sigmoid":
        return AdditiveSigmoid(UNITS_PER_INPUT[parameters], seed)
    activation = {"Standard sigmoid": "sigmoid", "Standard SiLU": "silu"}[name]
    return Network("mlp", f"{MACHINES}-{HIDDEN_UNITS[parameters]}-1", "none", seed=seed, activation=activation)
