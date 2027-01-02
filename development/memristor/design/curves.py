"""The curves an edge has to draw, and how a drawn curve is scored.

The curves are those of the Fourier study (fourier/): a sum of 100 waves with random phases, wave k of strength
1 / k^alpha. A family is all curves with the same alpha; its members differ in their phases.

The score is the share of the wanted curve's variance that the drawn curve misses. A constant and a straight line are
taken out of both curves first: an edge adds these two exactly, with a fixed current and one plain resistor.
"""
import numpy as np
import torch

REAL = torch.float64                            # the currents go from 1e-13 A to 1e-5 A: double precision is needed
FAMILIES = {4: "Smooth", 2: "Less smooth", 1: "Not smooth"}     # alpha: wave k has strength 1 / k^alpha
CURVES = 6                                      # members of a family
WAVES = 100
POINTS = 400                                    # inputs at which a curve is drawn
X = torch.linspace(0, 1, POINTS, dtype=REAL)    # the input of the edge


def targets(alpha, count=CURVES):
    """`count` curves of the family, [curve, point], each with mean 0 and variance 1."""
    random = np.random.default_rng(int(1000 * alpha))
    k = np.arange(1, WAVES + 1)
    phases = random.uniform(0, 2 * np.pi, (count, WAVES))
    waves = np.cos(2 * np.pi * np.outer(X.numpy(), k)[None] + phases[:, None, :])        # [curve, point, wave]
    y = torch.tensor(waves @ k ** -float(alpha))
    y = y - y.mean(dim=1, keepdim=True)
    return y / y.std(dim=1, keepdim=True)


# A constant and a straight line over the inputs, as two columns at right angles to each other, [point, 2].
_LINE = torch.linalg.qr(torch.stack((torch.ones(POINTS, dtype=REAL), X), dim=1)).Q


def without_line(curves):
    """The curves [..., point] with their best constant and straight line taken out."""
    return curves - (curves @ _LINE) @ _LINE.T
