"""Learning the command from reward, the same way for every network.

Every sample brings one reward, minus the square of the force that the sensor on the base reads:

    reading = vibration + answer of the rig to the command + a part that nobody can predict

The network is never told the vibration. It explores: a random force is added to the rig's answer, and actions that
brought more reward than the average of that second are made more likely (policy gradient). A command goes on acting on
the force for many samples; the published model of the rig says how, so the gradient passes through the model. The
training makes one step of Adam per second of machine time, with the seconds in order, as a real rig would give them;
the learning rate falls to zero along a cosine.
"""
import numpy as np
import torch

from motors.networks import build
from motors.rig import ANSWER, MEMORY, SAMPLES, angles, answer, machine_set, vibration

SECONDS = 5000                                  # of machine time, and steps of training
EXPLORATION = 0.3                               # size of the random force, relative to the vibration
TEST_SECONDS = 20
CALIBRATION_SECONDS = 5                         # the PhyKAN stores the mean of its sum over the last seconds

_COMMAND_NOISE = EXPLORATION / np.sqrt((ANSWER ** 2).sum())     # the random command that gives this random force
_KERNEL = torch.as_tensor(ANSWER[::-1].copy()).reshape(1, 1, -1)


def train(name, parameters, noise, rate, set_number, start):
    """Trains one network and tests it. noise: variance of the unpredictable part (the vibration has variance 1).
    Returns (vibration left, mean squared reading) of the test."""
    torch.set_num_threads(1)
    network = build(name, parameters, start)
    speeds, waves = machine_set(set_number)
    rng = np.random.default_rng([33, set_number, start])
    optimiser = torch.optim.Adam(network.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, SECONDS)
    for second in range(SECONDS):
        x = angles(second * SAMPLES, SAMPLES + MEMORY - 1, speeds)
        shaking = vibration(x, waves)[MEMORY - 1:]
        command = network(torch.as_tensor(x), batch=network.normalised).reshape(1, 1, -1)
        force = torch.nn.functional.conv1d(command, _KERNEL).reshape(-1)
        explored = np.convolve(_COMMAND_NOISE * rng.standard_normal(len(x)), ANSWER, "valid")
        tried = force.detach().numpy() + explored
        reward = -(shaking + tried + np.sqrt(noise) * rng.standard_normal(SAMPLES)) ** 2
        advantage = torch.as_tensor(reward - reward.mean())
        loss = (advantage * (torch.as_tensor(tried) - force) ** 2 / (2 * EXPLORATION ** 2)).mean()
        if not torch.isfinite(loss):
            return 1.0, float("inf")            # training diverged: counted as no help at all
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    return test(network, speeds, waves, noise, set_number)


def test(network, speeds, waves, noise, set_number):
    """On later seconds, without exploration: the share of the vibration's power that is left, and the mean squared
    reading of the sensor, which a real rig could also measure."""
    if network.normalised:
        first = (SECONDS - CALIBRATION_SECONDS) * SAMPLES
        network.calibrate(torch.as_tensor(angles(first, CALIBRATION_SECONDS * SAMPLES, speeds)))
    x = angles((4 * SECONDS + 100) * SAMPLES, TEST_SECONDS * SAMPLES + MEMORY, speeds)
    shaking = vibration(x, waves)
    with torch.no_grad():
        command = network(torch.as_tensor(x)).reshape(-1).numpy()
    left = (shaking + answer(command))[MEMORY:]
    unpredictable = np.sqrt(noise) * np.random.default_rng([32, set_number]).standard_normal(len(left))
    share = (left ** 2).mean() / (shaking[MEMORY:] ** 2).mean()
    return float(share), float(((left + unpredictable) ** 2).mean())
