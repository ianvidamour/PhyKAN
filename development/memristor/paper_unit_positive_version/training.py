"""The fast trainer of the memristor networks, for the graphics chip of an Apple computer. It is the laptop engine of
the Fourier study (fourier/smoothness/training/laptop.py) with the program of gpu.py. On any other computer, use the
generic engine of that study: it needs only the formula of the network. checks/agreement.py compares the two.
"""
from functools import lru_cache

import numpy as np
import torch

from development.memristor.paper_unit.gpu import write_program
from smoothness.functions import TRAIN, VALIDATION
from smoothness.training import BETA1, BETA2, CHECK_EVERY, Result, join
from smoothness.training.laptop import COPIES, THREADS, gpu, gradient_space


@lru_cache(maxsize=8)                           # keeps each program, so that it is built only once
def program(network):
    return torch.mps.compile_shader(write_program(network, THREADS, TRAIN, VALIDATION)).train


def load(data):
    """Training and validation points on the chip, stored as [data set, input, point]."""
    x, x_val = torch.stack([d.x.T for d in data]), torch.stack([d.x_val.T for d in data])
    assert x.shape[2] == TRAIN and x_val.shape[2] == VALIDATION
    return gpu(x), gpu(torch.stack([d.y for d in data])), gpu(x_val), gpu(torch.stack([d.y_val for d in data]))


def train(network, data, which, starts, rates, steps):
    which, rates = np.asarray(which), np.asarray(rates)
    results = []
    for i in range(0, len(starts), COPIES):
        part = slice(i, i + COPIES)
        results.append(train_batch(network, data, which[part], starts[part], rates[part], steps))
    return join(results)


def train_batch(network, data, which, starts, rates, steps):
    arrays, copies = load(data), len(starts)
    weights, best = gpu(starts), gpu(starts)
    mean, square = torch.zeros_like(weights), torch.zeros_like(weights)     # Adam's running averages
    lowest = torch.full((copies,), torch.inf, device="mps")
    score = torch.zeros(copies, device="mps")
    which, rates = gpu(which, torch.int32), gpu(rates)
    sums = gradient_space(network, copies)
    curve = []
    for done in range(0, steps, CHECK_EVERY):                               # each call does up to CHECK_EVERY steps
        count = min(CHECK_EVERY, steps - done)
        t = np.arange(done + 1, done + count + 1, dtype=np.float64)
        correction = np.stack([1 / (1 - BETA1 ** t), 1 / np.sqrt(1 - BETA2 ** t)], axis=1)          # Adam's, per step
        check = count == CHECK_EVERY
        program(network)(weights, mean, square, best, lowest, score, *arrays, which, rates, gpu(correction),
                         count, int(check), sums, threads=copies * THREADS, group_size=THREADS)
        if check:
            curve.append(score.clone())
    curve = torch.stack(curve, dim=1).cpu().numpy() if curve else np.empty((copies, 0))
    return Result(curve, best.cpu().numpy(), weights.cpu().numpy())
