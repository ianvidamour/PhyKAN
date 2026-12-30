"""Checks of the rig and of the best possible command. Press Run, or: python motors/checks/rig.py   (seconds)

1. The rig's filter, computed sample by sample from its definition, agrees with SciPy's.
2. The best command is a sum of one curve per machine: for each wave of each machine, minus the wave divided by the
   rig's answer at that frequency. It leaves no vibration.
3. Nothing is left of the answer to a command after MEMORY samples.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import freqz

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))        # the repository

from motors.rig import (A, ANSWER, B, HARMONICS, MACHINES, SAMPLES, angles, answer, machine_set,  # noqa: E402
                        vibration)


def by_definition(command):
    force = np.zeros(len(command))
    for t in range(len(command)):
        for k in range(min(len(B), t + 1)):
            force[t] += B[k] * command[t - k]
        for k in range(1, min(len(A), t + 1)):
            force[t] -= A[k] * force[t - k]
    return force


def best_waves(speeds, waves):
    best = np.zeros_like(waves)
    for machine in range(MACHINES):
        frequencies = np.arange(1, HARMONICS + 1) * speeds[machine]
        gain = freqz(B, A, frequencies, fs=SAMPLES)[1]
        best[machine] = -waves[machine] / gain
    return best


def main():
    command = np.random.default_rng(1).standard_normal(4000)
    difference = np.abs(by_definition(command) - answer(command)).max()
    print(f"the filter, definition against SciPy: largest difference {difference:.1e}")
    assert difference < 1e-10
    impulse = np.zeros(4000)
    impulse[0] = 1
    after = answer(impulse)[len(ANSWER):]
    lost = (after ** 2).sum() / (ANSWER ** 2).sum()
    print(f"share of the answer after its first {len(ANSWER)} samples: {lost:.1e}")
    assert lost < 1e-3
    for number in range(201, 206):
        speeds, waves = machine_set(number)
        x = angles(0, 30 * SAMPLES, speeds)
        shaking = vibration(x, waves)
        left = (shaking + answer(vibration(x, best_waves(speeds, waves))))[5 * SAMPLES:]
        share = (left ** 2).mean() / shaking.var()
        print(f"machine set {number}, turns per second {speeds.round(1)}: the best command leaves {share:.1e}")
        assert share < 1e-10
    print("all checks passed")


if __name__ == "__main__":
    main()
