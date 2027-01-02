"""Learning the reading of the sensor, the same way for every network.

Before the drift. At every step the network is given 256 fresh readings at random speeds, and it is changed so that
the mean squared difference between its output and the readings becomes smaller: 3,000 steps of Adam, with a learning
rate that falls to zero along a cosine. The network is never told where the resonances are. With the start on the
peaks (start.py) it first sets its units by a sweep.

After the drift. Only a few new readings exist. The network goes on from what it had learned, with Adam at a constant
rate on all the new readings at once. There are two ways:

    all       every parameter may change
    places    only where its curves sit may change: the centres of the filters, the shifts of the sigmoids, the biases
              of the hidden units; and the constant that is added to the output

A network is tested on readings without noise, at speeds it has not seen.
"""
import copy

import numpy as np
import torch

from fans.networks import build
from fans.start import peaks, place
from fans.structure import FANS, STREAM, curves_before, readings, share_missed, test_readings

STEPS = 3000                            # of training before the drift
BATCH = 256                             # fresh readings at every step
CALIBRATION = 8000                      # speeds at which the PhyKAN stores the mean of its sum, after the training


def missed(network, x, y):
    """The share of the readings y that the network misses at the speeds x. An output that is not a number counts as
    having learned nothing."""
    with torch.no_grad():
        output = network(torch.as_tensor(x)).reshape(-1).numpy()
    share = share_missed(output, y)
    return share if np.isfinite(share) else 1.0


def learn(version, damping, name, parameters, units, rate, set_number, start):
    """Trains one network before the drift. units: "plain" or "squared". Returns the network and the share it
    misses."""
    torch.set_num_threads(1)
    curves = curves_before(set_number, damping)
    squared = units == "squared"
    network = build(name, parameters, 100 * set_number + start, squared)
    if version == "start on the peaks":
        place(network, name, squared, damping, *peaks(curves, set_number, start))
    rng = np.random.default_rng([STREAM["training"], set_number, start])
    optimiser = torch.optim.Adam(network.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, STEPS)
    for _ in range(STEPS):
        x, y = readings(curves, rng, BATCH)
        output = network(torch.as_tensor(x), batch=network.normalised).reshape(-1)
        loss = ((output - torch.as_tensor(y)) ** 2).mean()
        if not torch.isfinite(loss):            # the training diverged
            break
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
    if network.normalised:
        network.calibrate(torch.as_tensor(rng.uniform(-1, 1, (CALIBRATION, FANS))))
    return network, missed(network, *test_readings(curves, set_number, "before"))


def may_change(network, way):
    """For every parameter of a network, 1 where learning again may change it and 0 where it may not."""
    masks = []
    for name, parameter in network.named_parameters():
        mask = torch.ones_like(parameter)
        if way == "places":
            if name == "output.raw":            # PhyKAN: of gain, centre and sharpness, only the centre
                mask[...] = 0
                mask[..., 1] = 1
            elif name in ("w", "v") or name.endswith("weight"):     # slopes and weights stay; shifts and biases move
                mask[...] = 0
        masks.append(mask)
    return masks


def relearn(network, way, rate, x, y, X, Y, stops):
    """Learning again after the drift, from the new readings y at the speeds x. The network given is not changed: a
    copy of it learns. Returns the share missed on the test readings X, Y before the first step (steps 0) and at each
    of the stops: {steps: share}."""
    network = copy.deepcopy(network)
    x, y = torch.as_tensor(x), torch.as_tensor(y)
    optimiser = torch.optim.Adam(network.parameters(), lr=rate)
    masks = may_change(network, way)
    shares = {0: missed(network, X, Y)}
    for step in range(1, max(stops) + 1):
        loss = ((network(x).reshape(-1) - y) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        for parameter, mask in zip(network.parameters(), masks):
            parameter.grad *= mask
        optimiser.step()
        if step in stops:
            shares[step] = missed(network, X, Y)
    return shares
