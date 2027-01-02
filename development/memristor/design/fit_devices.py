"""Fits the published law to the measured curves of the SiOx memristor, state by state: data/devices.tsv.
Press Run, or: python development/memristor/design/fit_devices.py   (seconds)

The data are data/excelDataCombined.mat: 53 resistance states of one device, current against voltage in steps of
5 mV (Barmpatsalos and Mehonic, "SiOx memristor structure - Gradual RESET conductance modulation", Zenodo 2021,
doi 10.5281/zenodo.5728039, CC BY 4.0).

The steps of the paper that used these data are followed (Joksas, Wang, Barmpatsalos, Ng, Kenyon, Constantinides and
Mehonic, Advanced Science 2022, arXiv 2112.06887): the curve up to 0.5 V, curves with spikes left out, the resistance
read at 0.1 V, and the law of their equation 9, written here with two numbers for each state:

    I = c V exp(b sqrt(V))        c   conductance at small voltage, in siemens
                                  b   the bend, per square root of a volt; b = 0 is a plain resistor

For the states measured beyond 1 V, the table also gives the law's current at 1 V over the measured one: how far the
law, fitted up to 0.5 V, can be trusted at twice that voltage.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))        # the repository

from development.memristor.design.devices import COLUMNS, DATA      # noqa: E402

STEP = 0.005                                    # volts between two measured points
READ_AT = 0.1                                   # volts at which the resistance is read
UP_TO = 0.5                                     # volts up to which the law is fitted
SPIKE = 0.1                                     # a curve is left out when its second difference exceeds this


def law(v, c, b):
    return c * v * np.exp(b * np.sqrt(v))


def smooth_enough(current):
    """The test of the paper: no spike in the curve (second difference over the mean current)."""
    return (np.gradient(np.gradient(current)) / np.mean(current)).max() < SPIKE


def fit_state(current, voltage):
    """One state: the values of COLUMNS, or None when the curve has a spike."""
    points = int(UP_TO / STEP) + 1
    i, v = current[:points], voltage[:points]
    if not smooth_enough(i):
        return None
    at = int(READ_AT / STEP)
    resistance = v[at] / i[at]
    (c, b), _ = curve_fit(law, v, i, p0=[1 / resistance, 1.0])
    misfit = np.sqrt(np.mean((law(v[1:], c, b) - i[1:]) ** 2)) / np.mean(i[1:])
    measured_to = float(np.nanmax(voltage))
    further = None
    if measured_to >= 1.0:
        at_one = int(round(1.0 / STEP))
        further = float(law(voltage[at_one], c, b) / current[at_one])
    return float(resistance), float(c), float(b), float(misfit), measured_to, further


def main():
    data = loadmat(DATA / "excelDataCombined.mat")["data"]      # [point, (current, voltage, resistance), state]
    found = []
    for state in range(data.shape[2]):
        fitted = fit_state(data[:, 0, state], data[:, 1, state])
        if fitted is not None:
            found.append(fitted)
    found.sort()
    lines = ["\t".join(COLUMNS)]
    for values in found:
        lines.append("\t".join("" if value is None else repr(value) for value in values))
    (DATA / "devices.tsv").write_text("\n".join(lines) + "\n")
    print(f"{len(found)} of {data.shape[2]} states kept\n")
    print("  R at 0.1 V       1 / c    bend b   misfit   measured to   law / measured at 1 V")
    for resistance, c, b, misfit, measured_to, further in found:
        at_one_volt = "-" if further is None else f"{further:.2f}"
        print(f"{resistance:>12,.0f}{1 / c:>12,.0f}{b:>10.2f}{100 * misfit:>8.1f}%{measured_to:>11.2f} V"
              f"{at_one_volt:>14}")


if __name__ == "__main__":
    main()
