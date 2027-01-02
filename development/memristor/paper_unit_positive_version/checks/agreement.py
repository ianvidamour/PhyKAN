"""Is the memristor network right? About a minute. Press Run, or: python development/memristor/paper_unit/checks/agreement.py

1  circuit   the exact formula against the two equations of the circuit, for inputs from -1 to 1.5 V and all states
2  start     every curve can have its corner anywhere in the input range
3  voltages  in the version with positive voltages, no circuit can receive a negative one
4  training  100 steps on the graphics chip against the generic engine of the Fourier study (plain formula, gradients by
             PyTorch) in double precision. The yardstick is the generic engine in single precision, as in
             fourier/smoothness/checks/engines.py.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[3]), str(HERE.parents[3] / "fourier")]     # the repository, and the Fourier study

import numpy as np                                                          # noqa: E402
import torch                                                                # noqa: E402

from development.memristor.paper_unit import circuit, training                                     # noqa: E402
from development.memristor.paper_unit.networks import SHIFT, SHIFT_POSITIVE, models, voltages                                # noqa: E402
from smoothness.functions import Function, training_data                    # noqa: E402
from smoothness.training import generic                                     # noqa: E402

STARTS, RATE, STEPS = 5, 0.003, 100


def check_circuit():
    v = torch.linspace(-1, 1.5, 501, dtype=torch.float64)[:, None]
    state = torch.linspace(0, 1, 101, dtype=torch.float64)
    output = circuit.response(v, state)
    height, start, steepness = circuit.corner(state)
    current = height * circuit.omega(start + steepness * v) / (circuit.RISE * circuit.R)
    resistors = output - circuit.RL * ((v - output) / circuit.R - current)
    alpha = circuit.at_state(circuit.SHARPNESS, state)
    law = circuit.at_state(circuit.CURRENT, state) * torch.exp(
        alpha * (output + v - circuit.at_state(circuit.RESISTANCE, state) * current))
    worst = resistors.abs().max().item(), (law - current).abs().max().item()
    print(f"1  circuit: the two equations hold to {worst[0]:.0e} and {worst[1]:.0e}")
    return max(worst) < 1e-9


def check_corners():
    v = torch.linspace(-1, 1.5, 2501, dtype=torch.float64)[:, None]
    peak = v[circuit.response(v, torch.linspace(0, 1, 101, dtype=torch.float64)).argmax(dim=0), 0]
    lowest, highest = (peak + SHIFT[0]).max().item(), (peak + SHIFT[1]).min().item()
    print(f"2  corners: at any state the peak can be moved from {lowest:.2f} to {highest:.2f}; the inputs are 0 to 1")
    return lowest <= 0 and highest >= 1


def check_voltages():
    ends = torch.tensor([[0.0], [1.0]])                                     # the lowest and the highest input
    found = [voltages(ends, torch.full((1, 1, 4), shift), positive=True) for shift in SHIFT_POSITIVE]
    lowest, highest = torch.stack(found).min().item(), torch.stack(found).max().item()
    print(f"3  voltages: from {lowest:.2f} to {highest:.2f} V in the positive version")
    return lowest >= 0


def check_training(network):
    data = [training_data(Function(5, 4, 900))]                             # a function that no study uses
    starts = np.array([network.start(s).numpy() for s in range(STARTS)])
    arguments = network, data, [0] * STARTS, starts, [RATE] * STARTS, STEPS
    exact = generic.train(*arguments, dtype=torch.float64)

    def distance(result):
        moved = np.linalg.norm(exact.last - starts, axis=1)
        return np.median(np.linalg.norm(result.last - exact.last, axis=1) / moved)

    yardstick, found = distance(generic.train(*arguments)), distance(training.train(*arguments))
    scores = np.abs(training.train(*arguments).curve / exact.curve - 1).max()       # on the validation points
    ok = found <= max(10 * yardstick, 1e-5) and scores < 0.01
    print(f"4  {network.name:47s} {network.parameters} parameters   generic {yardstick:.0e}   chip {found:.0e}   "
          f"validation {scores:.0e}   "
          f"{'ok' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    passed = [check_circuit(), check_corners(), check_voltages()]
    passed += [check_training(network) for network in models() + models(positive=True)]
    print("All agree" if all(passed) else "SOMETHING IS WRONG")
