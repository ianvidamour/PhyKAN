"""Training: many copies of one network at once, with Adam, on random batches of the measured positions.

The copies differ in their data set, their start and their learning rate, and they do not interact. Every CHECK_EVERY
steps each copy is scored on its validation poses, and the weights with the lowest score so far are kept, as in the
Fourier study.

The formulas are those of networks.ArmNetwork. The slow part, the sum of the curves on the connections, has a fast
version for each kind of computer (curves.py): an Apple graphics chip, or an NVIDIA graphics card. Without either it
is plain PyTorch, slow. checks/agreement.py compares everything with the plain network and PyTorch's own Adam.
"""
from dataclasses import dataclass

import numpy as np
import torch

from common.constants import S as WIDTH
from common.mlp import ACTIVATIONS
from common.phykan import CORNER_LOG_F0, CORNER_LOG_SPAN, GAIN_LIMIT, Q_LOG_F0, Q_LOG_SPAN, encode
from robot_arm.arm import TRAIN, VALIDATION, seed_of
from robot_arm.curves import sum_of_curves
from robot_arm.networks import ArmNetwork

STEPS, BATCH = 100_000, 500                     # as in the paper
CHECK_EVERY = 1_000                             # steps between two looks at the validation poses
LAST_RATE = 0.05                                # the learning rate falls steadily to this fraction of itself
BETA1, BETA2, EPSILON = 0.9, 0.999, 1e-8        # Adam, PyTorch's usual values
TOGETHER = 120                                  # copies trained at once
if torch.cuda.is_available():
    DEVICE = "cuda"                             # an NVIDIA graphics card
elif torch.backends.mps.is_available():
    DEVICE = "mps"                              # the graphics chip of an Apple computer
else:
    DEVICE = "cpu"


@dataclass
class Result:
    curve: np.ndarray           # validation error, [copy, check]
    best: np.ndarray            # weights with the lowest validation error, [copy, parameter]


def connections(activity, raw, version):
    """The sum arriving at each node of the next layer, [copy, pose, to]. activity: [copy, pose, from]; raw: the trained
    numbers, [copy, from, to, curve, 3]."""
    if version == "sigmoid":
        signal, curves = activity, raw
    else:
        signal = encode(activity)
        gain, first, second = torch.sigmoid(raw / WIDTH).unbind(dim=-1)
        gain = 2 * GAIN_LIMIT * (gain - 0.5)
        first = 10 ** -(CORNER_LOG_F0 + CORNER_LOG_SPAN * first)            # 1 / low corner, or 1 / centre
        if version == "q":
            second = 10 ** (Q_LOG_F0 + Q_LOG_SPAN * second)                 # sharpness
        else:
            second = 10 ** -(CORNER_LOG_F0 + CORNER_LOG_SPAN * second)      # 1 / high corner
        curves = torch.stack((gain, first, second), dim=-1)
    return sum_of_curves(signal, curves, version)


def predict(arrays, x, model):
    """Outputs of all copies, [copy, pose, 3]. arrays: the weights of ArmNetwork, in its order, with the copies as the
    first dimension."""
    if model.family == "phykan":
        bias, *layers = arrays
        for i, raw in enumerate(layers):
            if i > 0:
                x = torch.sigmoid(x / WIDTH)
            x = connections(x, raw, model.version)
        return x + bias[:, None]
    for i in range(0, len(arrays), 2):
        if i > 0:
            x = ACTIVATIONS[model.version](x)
        x = torch.bmm(x, arrays[i].transpose(1, 2)) + arrays[i + 1][:, None]
    return x


def starts(model, seeds, dtype=torch.float32):
    """The starting weights of ArmNetwork for each seed, one array for each of its parameters."""
    copies = [[p.detach().to(dtype) for p in ArmNetwork(model, seed).parameters()] for seed in seeds]
    return [torch.stack(same) for same in zip(*copies)]


def flat(arrays):
    """All weights of each copy in one row, [copy, parameter]."""
    return torch.cat([a.reshape(len(a), -1) for a in arrays], dim=1)


def unflat(weights, model):
    """The opposite of flat."""
    shapes = [p.shape for p in ArmNetwork(model, 0).parameters()]
    parts = weights.split([shape.numel() for shape in shapes], dim=1)
    return [part.reshape(len(weights), *shape) for part, shape in zip(parts, shapes)]


def train(model, data, which, seeds, rates, batches, steps=STEPS):
    """data: list of data sets. For each copy: which data set, the seed of its start and its learning rate. batches: the
    address of the random batches, the same places in the list of training poses for every copy."""
    results = []
    for first in range(0, len(seeds), TOGETHER):
        part = slice(first, first + TOGETHER)
        results.append(train_together(model, data, which[part], seeds[part], rates[part], batches, steps))
    return Result(np.concatenate([r.curve for r in results]), np.concatenate([r.best for r in results]))


def train_together(model, data, which, seeds, rates, batches, steps, device=DEVICE, dtype=torch.float32):
    def send(array):
        return torch.as_tensor(np.stack(array), dtype=dtype, device=device)

    x = send([d.x[:TRAIN] for d in data])
    y = send([d.measured[:TRAIN] for d in data])
    x_val = send([d.x[TRAIN:TRAIN + VALIDATION] for d in data])
    y_val = send([d.measured[TRAIN:TRAIN + VALIDATION] for d in data])
    which = torch.as_tensor(np.asarray(which), device=device)
    rates = torch.as_tensor(np.asarray(rates), dtype=dtype, device=device)
    arrays = [a.to(device).requires_grad_() for a in starts(model, seeds, dtype)]
    mean = [torch.zeros_like(a) for a in arrays]                            # Adam's running averages
    square = [torch.zeros_like(a) for a in arrays]
    best = flat(arrays).detach().clone()
    lowest = torch.full((len(seeds),), torch.inf, dtype=dtype, device=device)
    random = np.random.default_rng(seed_of("batches", *batches))
    curve = []

    for step in range(1, steps + 1):
        place = (step - 1) % CHECK_EVERY
        if place == 0:
            poses = torch.as_tensor(random.integers(TRAIN, size=(CHECK_EVERY, BATCH)), device=device)
        now = poses[place]
        output = predict(arrays, x[:, now][which], model)
        errors = (output - y[:, now][which]).square().mean(dim=(1, 2))
        gradients = torch.autograd.grad(errors.sum(), arrays)               # of each copy: they do not interact
        with torch.no_grad():
            rate = rates * LAST_RATE ** ((step - 1) / steps) / (1 - BETA1 ** step)
            for a, m, s, g in zip(arrays, mean, square, gradients):
                m += (1 - BETA1) * (g - m)
                s += (1 - BETA2) * (g ** 2 - s)
                size = (s / (1 - BETA2 ** step)).sqrt() + EPSILON
                a -= rate.view(-1, *[1] * (a.dim() - 1)) * m / size
            if step % CHECK_EVERY == 0:
                score = validation_error(arrays, x_val, y_val, which, model)
                better = score < lowest                                     # False if the score is not finite
                lowest = torch.where(better, score, lowest)
                best = torch.where(better[:, None], flat(arrays), best)
                curve.append(score)
    curve = torch.stack(curve, dim=1).cpu().numpy() if curve else np.empty((len(seeds), 0))
    return Result(curve, best.cpu().numpy())


def validation_error(arrays, x_val, y_val, which, model):
    """In six parts, to need less memory."""
    total = 0
    parts = list(zip(x_val.chunk(6, dim=1), y_val.chunk(6, dim=1)))
    for x, y in parts:
        total = total + (predict(arrays, x[which], model) - y[which]).square().mean(dim=(1, 2))
    return total / len(parts)


@torch.no_grad()
def positions(model, weights, x):
    """Outputs of one network for the poses x, in double precision, as an array [pose, 3]."""
    arrays = unflat(torch.as_tensor(weights, dtype=torch.float64)[None], model)
    return predict(arrays, torch.as_tensor(x)[None], model)[0].numpy()
