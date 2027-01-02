"""The memristor unit of the paper: a voltage goes in, a voltage comes out; five settings.

The unit is the circuit drawn in the paper (one amplifier, one memristor, two resistors). With V the output, v the input
and I the current through the memristor, it obeys two equations (the drawn circuit by Kirchhoff's current law, and the
circuit script of the paper's published code, mode "BP"):

    V = RL ((v - V) / R - I)                    the resistors
    I = I0 exp(alpha (V + v - Rs I))            the memristor, conducting one way

They have an exact solution, so nothing is solved step by step and no second network has to imitate the circuit:

    V = rho v - (rho R / k) omega(z),    rho = RL / (R + RL),    k = alpha (rho R + Rs),    z = ln(k I0) + alpha (1 + rho) v

where omega(z) is the number w with w + ln w = z (the Wright omega function). The current is I = omega(z) / k.
At a low input the output rises along the straight line rho v; where the memristor starts to conduct the curve turns.

Everything is written with PyTorch, so a network can be trained through the unit: the gradient with respect to the
input and to every setting comes from the formula itself.
"""
import torch

REAL = torch.float64

# The ranges of the five settings in the paper's published code (the script that made the data for the trained copy of
# the circuit). Voltages in volts, alpha per volt. The unit of resistance is not stated there; currents are in volts
# divided by it. TO CONFIRM by the circuit's author.
RANGES = {"RL": (1.0, 100.0), "R": (1.0, 10.0), "Rs": (0.01 / 1.01, 1.0), "alpha": (10.0, 50.0), "I0": (1e-7, 1e-5)}
INPUT = (0.0, 1.0)                              # the input voltages of those data

LOWEST = -30.0                                  # below this the memristor does not conduct: omega < 1e-13


def omega(z):
    """The number w with w + ln w = z. A first guess, then three steps, each about four times more exact than the one
    before (Fritsch, Shafer and Crowley 1973)."""
    z = z.clamp(min=LOWEST)
    w = torch.nn.functional.softplus(z)
    w = torch.where(z > 1, z - torch.log(z.clamp(min=1)), w)
    for _ in range(3):
        rest = z - w - torch.log(w)
        a = 2 * (1 + w) * (1 + w + 2 / 3 * rest)
        w = w * (1 + rest / (1 + w) * (a - rest) / (a - 2 * rest))
    return w


def settings(numbers):
    """The five settings from five numbers between 0 and 1, as that script maps them: I0 on a logarithmic scale, the
    others on a straight one. numbers[..., 0] to numbers[..., 4] are RL, R, Rs, alpha and I0."""
    return {"RL": 1 + 99 * numbers[..., 0], "R": 1 + 9 * numbers[..., 1], "Rs": (numbers[..., 2] + 0.01) / 1.01,
            "alpha": 10 + 40 * numbers[..., 3], "I0": 10.0 ** (-7 + 2 * numbers[..., 4])}


def corner(RL, R, Rs, alpha, I0):
    """The curve is rho v - height omega(start + steepness v). Returns rho, height, start and steepness."""
    rho = RL / (R + RL)
    k = alpha * (rho * R + Rs)
    return rho, rho * R / k, torch.log(k * I0), alpha * (1 + rho)


def output(v, RL, R, Rs, alpha, I0):
    """Output voltage for the input voltage v: the exact solution."""
    rho, height, start, steepness = corner(RL, R, Rs, alpha, I0)
    return rho * v - height * omega(start + steepness * v)


def current(v, RL, R, Rs, alpha, I0):
    """Current through the memristor for the input voltage v."""
    rho, height, start, steepness = corner(RL, R, Rs, alpha, I0)
    return height * omega(start + steepness * v) / (rho * R)
