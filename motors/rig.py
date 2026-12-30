"""The machines, the rig they shake, and the vibration that is left.

The rig is the active suspension of Grenoble (Landau et al., European Journal of Control 19, 2013): an actuator pushes
on a base to cancel its vibration. Its published model, a linear filter, gives the force that a command produces.

Four machines turn on the base, each at its own constant speed. The vibration of a machine is a curve of its shaft
angle, the same at every turn, and the vibrations add up. The curves were measured on two motors that share a base
(motors/measure_curves.py). Two machines have the curve of motor 1 and two that of motor 2.

    force on the base = vibration of the machines + answer of the rig to the command

Assumed: the curve of a motor is the same at another speed.
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import lfilter

DATA = Path(__file__).resolve().parent / "data"
SAMPLES = 800                   # samples per second, those of the published model
MEMORY = 400                    # samples: later than half a second, less than 0.1% of the answer to a command is left
MACHINES = 4
HARMONICS = 20                  # a curve is a sum of waves that repeat 1 to 20 times a turn
SLOWEST, FASTEST = 50, 95       # turns per second, the range of the benchmark of the rig


def load_model():
    """The two lists of coefficients of the rig's filter."""
    path = DATA / "model_sec.mat"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. It is the file model_sec.mat of "
                                "github.com/macs-lab/macs-arb-adaptive-regulation-benchmark")
    model = loadmat(path)
    return model["A"].ravel(), model["B"].ravel()


def load_curves():
    """The waves of each motor's curve as complex numbers, [motor, harmonic]."""
    table = np.loadtxt(DATA / "motor_curves.tsv", skiprows=1)
    cosine, sine = table[:, 2].reshape(2, HARMONICS), table[:, 3].reshape(2, HARMONICS)
    return cosine - 1j * sine


A, B = load_model()
CURVES = load_curves()
ANSWER = lfilter(B, A, np.eye(1, MEMORY).ravel())      # the force that follows a single command of size 1


def machine_set(number):
    """Set `number` of four machines: the speed of each, and its waves. Speeds and starting angles are drawn at
    random; the vibration of the whole set has variance 1."""
    rng = np.random.default_rng([31, number])
    speeds = rng.uniform(SLOWEST, FASTEST, MACHINES)
    starts = rng.uniform(0, 1, MACHINES)                # in turns
    harmonic = np.arange(1, HARMONICS + 1)
    waves = []
    for machine in range(MACHINES):
        curve = CURVES[machine % 2]
        turned = curve * np.exp(2j * np.pi * harmonic * starts[machine])
        sampled = harmonic * speeds[machine] < SAMPLES / 2      # faster waves do not exist at this sampling rate
        waves.append(turned * sampled)
    waves = np.array(waves)
    return speeds, waves / np.sqrt((np.abs(waves) ** 2).sum() / 2)


def angles(first, count, speeds):
    """The input of the networks: the shaft angle of every machine, from -1 to 1 over a turn, [sample, machine]."""
    seconds = (first + np.arange(count))[:, None] / SAMPLES
    return (2 * (seconds * speeds) + 1) % 2 - 1


def vibration(x, waves):
    """The sum of the machines' curves at the shaft angles x."""
    total = np.zeros(len(x))
    for machine in range(MACHINES):
        once = np.exp(1j * np.pi * x[:, machine])       # one wave per turn; its powers are the other harmonics
        wave = np.ones(len(x), complex)
        for h in range(HARMONICS):
            wave = wave * once
            if waves[machine, h] != 0:
                total += (waves[machine, h] * wave).real
    return total


def answer(command):
    """The force of the rig that follows a command, sample by sample."""
    return lfilter(B, A, command)
