"""What the fans pilot took from three shared files of the exploratory folder (rig.py, machines.py and
imitation_screen.py), gathered here so that the pilot stands alone: the ladder of learning rates, the additive sigmoid
network, and the builder of the four networks. The numbers and the networks are unchanged.

The number of fans is the first word after the program's name, as in every program of the pilot:
python fans.py 6 WORKERS DAMPING
"""
import sys
from pathlib import Path

import torch

# The repository, for common/. It goes last: the pilot's own fans.py must be found before the folder fans/ itself.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from common.constants import GAMMA                                  # noqa: E402
from common.network import Network                                  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"               # the pilot's logs and stored results
M = int(sys.argv[1])
OUTPUT_GAIN_LIMIT = 30.0               # of a PhyKAN's output edges, as in the Fourier study
LADDER = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0)


class PerInput(torch.nn.Module):
    normalised = False

    def __init__(self, units, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        slope = 4 * torch.randn(M, units, generator=g, dtype=torch.float64)
        self.w = torch.nn.Parameter(slope)
        self.b = torch.nn.Parameter(-slope * (2 * torch.rand(M, units, generator=g, dtype=torch.float64) - 1))
        self.v = torch.nn.Parameter(torch.randn(M, units, generator=g, dtype=torch.float64) / (M * units) ** 0.5)
        self.c = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def forward(self, x, batch=False):
        return (self.v * torch.sigmoid(self.w * x[:, :, None] + self.b)).sum(dim=(1, 2)) + self.c


def build(kind, size, seed):
    if kind == "PhyKAN Q":
        net = Network("phykan", f"{M}-1", "fixed", GAMMA, seed=seed, filters=size,
                      output_gain_limit=OUTPUT_GAIN_LIMIT, filter="q")
        net.unit.condition = lambda x: (x + 1) / 2
        return net
    if kind == "Additive sigmoid":
        return PerInput(size, seed)
    return Network("mlp", f"{M}-{size}-1", "none", seed=seed, activation=kind.lower())
