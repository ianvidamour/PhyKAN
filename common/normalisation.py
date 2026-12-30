"""Normalisation of a hidden layer, one class for every variant.

    u = gamma * (z - mu) / sqrt(var + EPS) + beta       (per hidden unit)

kind "none"       u = z
kind "fixed"      gamma stays at `value`
kind "batchnorm"  gamma starts at `value` and is learned
kind "centre"     u = z - mu + beta: only the mean is subtracted, there is no scale. network.py also uses it for
                  the output sum of a network with no hidden layer (common/CENTRING.md)
beta (the shift) starts at 0. It is learned when `learn_shift` is true; network.py sets this
for batchnorm, and for networks whose hidden units have a bias (an MLP), because subtracting
mu cancels that bias and beta takes its place. Otherwise beta stays 0.

mu and var: from the batch being processed when batch=True (with gradient through them,
as in standard batch normalisation), otherwise the stored values. calibrate=True stores
the batch values first. When acting, one state at a time, the stored values are used.
"""
import torch
from torch import nn

from .constants import EPS

DTYPE = torch.float64
CENTRE = "centre"
KINDS = ("none", "fixed", "batchnorm", CENTRE)


class Normaliser(nn.Module):
    def __init__(self, width, kind, value=None, learn_shift=False):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"normalisation must be one of {KINDS}")
        self.kind = kind
        self.register_buffer("mu", torch.zeros(width, dtype=DTYPE))
        self.register_buffer("var", torch.ones(width, dtype=DTYPE))
        if kind == "none":
            return
        beta = torch.zeros(width, dtype=DTYPE)
        if kind != CENTRE:
            gamma = torch.full((width,), float(value), dtype=DTYPE)
            if kind == "batchnorm":
                self.gamma = nn.Parameter(gamma)
            else:
                self.register_buffer("gamma", gamma)
        if learn_shift or kind == "batchnorm":
            self.beta = nn.Parameter(beta)
        else:
            self.register_buffer("beta", beta)

    def forward(self, z, batch=False, calibrate=False):
        if self.kind == "none":
            return z
        if calibrate:
            self.mu.copy_(z.mean(0))
            self.var.copy_(z.var(0, correction=0))
        if batch:
            mu, var = z.mean(0), z.var(0, correction=0)
        else:
            mu, var = self.mu, self.var
        if self.kind == CENTRE:
            return z - mu + self.beta
        return self.gamma * (z - mu) / torch.sqrt(var + EPS) + self.beta
