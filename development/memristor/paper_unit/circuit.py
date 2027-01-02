"""The curve of one memristor circuit: a voltage goes in, a voltage comes out.

The circuit is that of the paper (its Fig. 5a; equations of the circuit script of the paper's published code, active_synapse.py, "BP"). At a low
input the output rises in a straight line. Then the memristor starts to conduct and pulls the output down, along another
nearly straight line: one rounded corner. Two equations, with V the output, v the input and I the current:

    V = RL ((v - V) / R - I)                    the resistors
    I = I0 exp(alpha (V + v - Rs I))            the memristor

They have an exact solution, so no second network has to imitate the circuit:

    V = rise v - (rise R / k) omega(ln(k I0) + alpha (1 + rise) v),   rise = RL / (R + RL),   k = alpha (rise R + Rs)

where omega(z) is the number w with w + ln w = z (the Wright omega function): almost zero for a very negative z, and
close to z - ln z for a large one.

The memristor remembers one number, its state, between 0 (high resistance) and 1 (low resistance). As in the published
model of the device, the state moves all three properties of the memristor along straight lines (Aguirre, Sune and
Miranda 2022, Micromachines 13, 330, Eq. 7 and the text below it).
"""
import torch

# The fixed resistors: the values of the example in active_synapse.py. Voltages are in volts; the unit of resistance is
# free, and currents are in volts divided by it.
R, RL = 3.75, 1000.0
RISE = RL / (R + RL)                            # slope of the straight line at a low input

# The memristor at state 0 and at state 1: the ranges of the submitted paper (active_synapse_scaled.py). Which end
# belongs to which state is our reading of the published model. TO CONFIRM by the circuit's author.
CURRENT = (1e-7, 1e-5)                          # I0
SHARPNESS = (10.0, 50.0)                        # alpha, per volt
RESISTANCE = (0.01, 1.0)                        # Rs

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


def at_state(ends, state):
    return ends[0] + (ends[1] - ends[0]) * state


def corner(state):
    """The curve is RISE v - height omega(start + steepness v). Returns height, start and steepness."""
    current, alpha, resistance = at_state(CURRENT, state), at_state(SHARPNESS, state), at_state(RESISTANCE, state)
    k = alpha * (RISE * R + resistance)
    return RISE * R / k, torch.log(k * current), alpha * (1 + RISE)


def response(v, state):
    """Output voltage of the circuit for the input voltage v."""
    height, start, steepness = corner(state)
    return RISE * v - height * omega(start + steepness * v)
