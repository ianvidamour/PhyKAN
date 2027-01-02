"""One cell: a diode in series with a memristor.

Below a corner voltage the diode blocks and the cell carries no current. Above it the current rises, as steeply as the
resistance R of the memristor allows. R is the one trained number of a cell.

With the memristor taken as a plain resistor:

    I = Is (exp((V - R I) / (n VT)) - 1)

    exact solution    I = omega(z) / (a R) - Is,   a = 1 / (n VT),   z = ln(a R Is) + a (V + R Is)
                      omega(z) is the number w with w + ln w = z

With the memristor as it was measured (devices.py), its current also bends upwards with its own voltage Vm:

    memristor   I = (Vm / R) exp(b (sqrt(Vm) - sqrt(0.1)))      R   its resistance, read at 0.1 V
                                                                 b   its bend
    diode       Vd = n VT ln(1 + I / Is)
    cell        V = Vd + Vm                                      solved for Vm at every point

Numbers
    VT = 25.85 mV      the thermal voltage at room temperature
    n = 1 or 2         the ideality of the diode: an ideal diode and a poor one; real diodes lie between
    R                  381 kOhm to 1.905 MOhm: the high-resistance states of the measured device
    Is = 1 nA          the saturation current of the diode. ASSUMED. It moves every corner by the same voltage, which
                       the voltages of the wires take up.
"""
import math

import torch

VT = 0.02585                                    # volts
IS = 1e-9                                       # amperes
R_HIGH = 1.905e6                                # ohm: the highest state of the measured device
R_LOW = R_HIGH / 5                              # its high-resistance states span a factor of 5
READ_AT = 0.1                                   # volts at which the resistance of a memristor is read
ROOT = math.sqrt(READ_AT)
SOLVER_STEPS = 24                               # they solve the measured cell to 1e-11 of its current
LOWEST = -30.0                                  # below this, omega is smaller than 1e-13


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


def resistor_cell(v, resistance, ideality):
    """Current in amperes of a diode and a plain resistor in series, at the voltage v across both."""
    a = 1 / (ideality * VT)
    return omega(torch.log(a * resistance * IS) + a * (v + resistance * IS)) / (a * resistance) - IS


def corner(resistance, ideality):
    """Voltage at which a cell starts to conduct: where the diode's own resistance has fallen to R."""
    a = 1 / (ideality * VT)
    return -torch.log(a * resistance * IS) / a


def memristor(root, resistance, bend):
    """Current in amperes of the measured memristor alone. root: the square root of the voltage across it."""
    return root * root / resistance * torch.exp(bend * (root - ROOT))


def balance(root, volts, resistance, bend, ideality):
    """For a trial value of `root`, the square root of the memristor's voltage: the voltage of diode and memristor
    together minus the voltage `volts` across the cell, and the slope of this difference in `root`."""
    nvt = ideality * VT
    i = memristor(root, resistance, bend)
    slope = 2 * root + nvt * (root / resistance) * torch.exp(bend * (root - ROOT)) * (2 + bend * root) / (IS + i)
    return root * root + nvt * torch.log1p(i / IS) - volts, slope


def memristor_cell(v, resistance, bend, ideality):
    """Current in amperes of a diode and the measured memristor in series, at the voltage v across both.

    For v > 0 the unknown is the square root of the memristor's voltage. The voltage of diode and memristor together
    rises with it, from 0 to more than v as the root goes from 0 to sqrt(v). Newton steps find where it equals v;
    a step that leaves the two ends is replaced by the middle between them. For v <= 0 the diode blocks."""
    v, resistance, bend = torch.broadcast_tensors(v, resistance, bend)
    forward = v > 0
    volts = torch.where(forward, v, torch.full_like(v, 0.1))            # any positive value where the diode blocks
    with torch.no_grad():
        low = torch.zeros_like(volts)
        high = torch.sqrt(volts)
        as_resistor = resistor_cell(volts, resistance, ideality) * resistance      # first guess of the voltage
        root = torch.sqrt(as_resistor.clamp(min=1e-30)).clamp(max=high)
        for _ in range(SOLVER_STEPS):
            value, slope = balance(root, volts, resistance, bend, ideality)
            low = torch.where(value < 0, root, low)
            high = torch.where(value >= 0, root, high)
            newton = root - value / slope.clamp(min=1e-300)
            inside = (newton > low) & (newton < high)
            root = torch.where(inside, newton, 0.5 * (low + high))
    # One more step, outside no_grad: it carries how the solution moves with the resistance and the bend.
    value, slope = balance(root, volts, resistance, bend, ideality)
    root = root - value / slope.detach().clamp(min=1e-300)
    blocked = IS * torch.expm1(v.clamp(max=0.0) / (ideality * VT))
    return torch.where(forward, memristor(root, resistance, bend), blocked)
