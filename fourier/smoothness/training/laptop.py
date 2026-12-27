"""Laptop engine: trains hundreds of copies at once on an Apple graphics card (GPU), in single precision.

The program that runs on the GPU is in gpu/. This file sends it the data, tells it how many steps to do, and collects
the results. Give it the computer to itself: a heavy job on the CPU makes the GPU about 2.5 times slower.
"""
from functools import lru_cache

import numpy as np
import torch

from smoothness.functions import TRAIN, VALIDATION
from smoothness.training.gpu.program import write_program
from smoothness.networks import encode
from smoothness.training import BETA1, BETA2, CHECK_EVERY, Result, join

COPIES = 480                    # trained together; more brings no further speed on an M3 Max
THREADS = 128                   # that share the work of one copy, from timings on an M3 Max


@lru_cache(maxsize=64)          # keeps each program, so that it is built only once
def program(network):
    text = write_program(network, THREADS, TRAIN, VALIDATION)
    return torch.mps.compile_shader(text).train


def gpu(array, dtype=torch.float32):
    """A copy of an array on the GPU."""
    return torch.as_tensor(np.ascontiguousarray(array)).to(dtype).contiguous().to('mps')


def gradient_space(network, copies):
    """Room for the partial sums of the gradient: one set for every 32 threads."""
    return torch.empty(copies * THREADS // 32 * network.parameters, device='mps')


def load(network, data):
    """Training and validation points on the GPU, stored as [data set, input, point]. The inputs of a PhyKAN are
    turned into frequencies here, because they never change."""
    def inputs(name):
        x = torch.stack([getattr(d, name).double().T for d in data])
        return gpu(encode(x) if network.family == 'phykan' else x)

    x, x_val = inputs('x'), inputs('x_val')
    y, y_val = (gpu(torch.stack([getattr(d, name) for d in data])) for name in ('y', 'y_val'))
    assert x.shape[2] == TRAIN and x_val.shape[2] == VALIDATION
    return x, y, x_val, y_val


def train(network, data, which, starts, rates, steps):
    which, rates = np.asarray(which), np.asarray(rates)
    results = []
    for i in range(0, len(starts), COPIES):
        part = slice(i, i + COPIES)
        results.append(train_batch(network, data, which[part], starts[part], rates[part], steps))
    return join(results)


def train_batch(network, data, which, starts, rates, steps):
    arrays = load(network, data)
    copies, threads = len(starts), THREADS
    weights, best = gpu(starts), gpu(starts)
    mean, square = torch.zeros_like(weights), torch.zeros_like(weights)     # Adam's running averages
    lowest, score = torch.full((copies,), torch.inf, device='mps'), torch.zeros(copies, device='mps')
    which, rates = gpu(which, torch.int32), gpu(rates)
    sums = gradient_space(network, copies)
    curve = []
    for done in range(0, steps, CHECK_EVERY):                               # each call does up to CHECK_EVERY steps
        count = min(CHECK_EVERY, steps - done)
        t = np.arange(done + 1, done + count + 1, dtype=np.float64)
        correction = gpu(np.stack([1 / (1 - BETA1 ** t), 1 / np.sqrt(1 - BETA2 ** t)], axis=1))     # Adam's, per step
        check = count == CHECK_EVERY
        program(network)(weights, mean, square, best, lowest, score, *arrays, which, rates, correction,
                         count, int(check), sums, threads=copies * threads, group_size=threads)
        if check:
            curve.append(score.clone())
    curve = torch.stack(curve, dim=1).cpu().numpy() if curve else np.empty((copies, 0))
    return Result(curve, best.cpu().numpy(), weights.cpu().numpy())


def gradient(network, data, which, weights):
    """Gradient of the training error of each copy. Used by checks/engines.py. After one step, Adam's running average of the
    gradient is (1 - BETA1) times the gradient; the learning rate is 0, so nothing else happens."""
    copies, threads = len(weights), THREADS
    weights = gpu(weights)
    mean, square, best = (torch.zeros_like(weights) for _ in range(3))
    lowest, score, rates = (torch.zeros(copies, device='mps') for _ in range(3))
    program(network)(weights, mean, square, best, lowest, score, *load(network, data), gpu(which, torch.int32),
                     rates, gpu(np.ones((1, 2))), 1, 0, gradient_space(network, copies),
                     threads=copies * threads, group_size=threads)
    return mean.cpu().numpy() / (1 - BETA1)
