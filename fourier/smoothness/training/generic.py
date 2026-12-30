"""Generic engine: plain PyTorch, any computer.

The copies do not depend on each other, so they are shared out over the CPU cores. Each core trains BATCH copies
together. PyTorch works out the gradients by itself from the formula of the network (Network.predict).
"""
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
from torch.func import vmap

from smoothness.training import BETA1, BETA2, CHECK_EVERY, EPSILON, Result, join

WORKERS = int(os.environ.get("WORKERS", os.cpu_count() or 1))       # CPU cores to use
BATCH = 5                                                           # copies trained together on one core


def train(network, data, which, starts, rates, steps, dtype=torch.float32):
    rates = np.asarray(rates)
    jobs = []
    count = math.ceil(len(starts) / BATCH)
    for part in np.array_split(np.arange(len(starts)), count):              # part: the numbers of the copies of a job
        data_of_part = [data[which[i]] for i in part]
        jobs.append((network, data_of_part, starts[part], rates[part], steps, dtype))
    if len(jobs) == 1 or WORKERS == 1:
        return join([train_batch(*job) for job in jobs])
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        return join(list(pool.map(train_batch, *zip(*jobs))))


def train_batch(network, data, starts, rates, steps, dtype):
    torch.set_num_threads(1)
    x = torch.stack([d.x for d in data]).to(dtype)                          # one more dimension in front: the copy
    y = torch.stack([d.y for d in data]).to(dtype)
    x_val = torch.stack([d.x_val for d in data]).to(dtype)
    y_val = torch.stack([d.y_val for d in data]).to(dtype)
    weights = torch.tensor(starts, dtype=dtype, requires_grad=True)
    rates = torch.tensor(rates, dtype=dtype)[:, None]
    mean, square = torch.zeros_like(weights), torch.zeros_like(weights)     # Adam's running averages
    best = weights.detach().clone()
    lowest = torch.full((len(starts),), torch.inf, dtype=dtype)
    curve = []
    predict = vmap(network.predict)                                         # the formula, for all copies at once

    for step in range(1, steps + 1):
        errors = ((predict(weights, x) - y) ** 2).mean(dim=1)
        gradient, = torch.autograd.grad(errors.sum(), weights)              # of each copy: they do not interact
        with torch.no_grad():
            mean += (1 - BETA1) * (gradient - mean)
            square += (1 - BETA2) * (gradient ** 2 - square)
            size = (square / (1 - BETA2 ** step)).sqrt() + EPSILON
            weights -= rates / (1 - BETA1 ** step) * mean / size
            if step % CHECK_EVERY == 0:
                score = ((predict(weights, x_val, x) - y_val) ** 2).mean(dim=1)
                better = score < lowest                                     # False if the score is not finite
                lowest = torch.where(better, score, lowest)
                best[better] = weights[better]
                curve.append(score)
    curve = torch.stack(curve, dim=1) if curve else torch.empty(len(starts), 0)
    return Result(curve.numpy(), best.numpy(), weights.detach().numpy())


def gradient(network, data, which, weights, dtype=torch.float32):
    """Gradient of the training error of each copy. Used by checks/engines.py."""
    x = torch.stack([data[i].x for i in which]).to(dtype)
    y = torch.stack([data[i].y for i in which]).to(dtype)
    weights = torch.tensor(weights, dtype=dtype, requires_grad=True)
    errors = ((vmap(network.predict)(weights, x) - y) ** 2).mean(dim=1)
    return torch.autograd.grad(errors.sum(), weights)[0].numpy()
