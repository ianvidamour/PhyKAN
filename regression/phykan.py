"""Train a PhyKAN on one of six continuous functions. Requires PyTorch, and the shared code in common/.

    python -m pip install torch
    python regression/phykan.py         (from the repository; or python phykan.py in this folder)
    python phykan.py --task arm --depth 6 --filters 6 --methods fixed learned
    python phykan.py --methods fixed learned --runs 100 --seed 8201

The default compares the same twelve-layer network with and without
normalisation on one training draw. Use --help for the other options.
The 100-run command is slower. It covers one benchmark and architecture.
"""

import argparse
import math
import sys
from pathlib import Path
from statistics import median, quantiles

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # the repository, for common/
from common.constants import EPS, GAMMA, S, T      # noqa: E402  the rule: S = 0.5, RHO = 0.5, DELTA = 0.05
from common.phykan import FilterBank                # noqa: E402  the filters of the paper (arXiv:2606.23742, section 4.2)


# 1. The scale GAMMA comes from the slope of h(u) = sigmoid(u / S): common/constants.py.
METHODS = ("plain", "standard", "learned", "fixed")


def normaliser(width, method):
    """Apply to the incoming filter sums, just before the hidden sigmoid."""
    if method == "plain":
        return nn.Identity()
    if method not in METHODS:
        raise ValueError(method)

    layer = nn.BatchNorm1d(width, eps=EPS)
    nn.init.constant_(layer.weight, 1.0 if method == "standard" else GAMMA)
    nn.init.zeros_(layer.bias)
    if method == "fixed":
        # Freeze gamma and beta only. Batch statistics still change on every
        # update, and gradients still reach all filters in preceding layers.
        layer.requires_grad_(False)
    return layer


# 2. Each connection has K filters; the bank adds their signed responses (FilterBank, common/phykan.py).


class PhyKAN(nn.Module):
    def __init__(self, inputs, depth, filters, method, seed, width=5):
        super().__init__()
        rng = torch.Generator().manual_seed(19000 + seed)
        sizes = [inputs] + [width] * depth + [1]
        self.banks = nn.ModuleList(
            FilterBank(n_in, n_out, filters, rng)
            for n_in, n_out in zip(sizes, sizes[1:])
        )
        self.norms = nn.ModuleList(normaliser(width, method) for _ in range(depth))

    def forward(self, x):
        x = torch.sigmoid(x / S)                 # Original input encoding.
        for bank, norm in zip(self.banks, self.norms):
            z = bank(x)                          # Sum of filter responses.
            u = norm(z)                          # One scale per hidden unit.
            x = torch.sigmoid(u / S)
        return self.banks[-1](x)                 # Raw output, no normalisation.

    @torch.no_grad()
    def calibrate(self, train_x):
        """After training, replace running estimates with training-set statistics.

        Work from input to output so each layer receives the calibrated
        activities of the preceding layer. No targets or test inputs enter here.
        """
        self.eval()
        x = torch.sigmoid(train_x / S)
        for bank, norm in zip(self.banks, self.norms):
            z = bank(x)
            if isinstance(norm, nn.BatchNorm1d):
                norm.running_mean.copy_(z.mean(dim=0))
                norm.running_var.copy_(z.var(dim=0, correction=0))
            x = torch.sigmoid(norm(z) / S)


@torch.no_grad()
def inference_coefficients(norm):
    """For deployment, replace a calibrated normaliser by u = a * z + b."""
    if norm.training:
        raise ValueError("Calibrate the trained network first.")
    a = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    b = norm.bias - a * norm.running_mean
    return a, b


# 3. Each run draws fresh training and test examples, shared across methods.
INPUTS = {"cosine": 2, "arm": 3, "friedman": 5, "wave": 1, "bump": 2, "feedback": 4}


def samples(task, seed, *, test=False):
    count, stream = (2048, 3) if test else (128, 1)
    rng = torch.Generator().manual_seed(500000 * stream + seed)
    x = torch.rand(count, INPUTS[task], generator=rng)
    if task in ("arm", "feedback"):
        x = 2 * x - 1

    if task == "cosine":
        c = x[:, 0].cos()
        y = c + x[:, 1] * c.square()
    elif task == "arm":
        y = x.cumsum(dim=1).cos().mean(dim=1)
    elif task == "friedman":
        interaction = 10 * torch.sin(math.pi * x[:, 0] * x[:, 1])
        y = (interaction + 20 * (x[:, 2] - 0.5).square() + 10 * x[:, 3] + 5 * x[:, 4]) / 30
    elif task == "wave":
        y = torch.sin(4 * math.pi * x[:, 0])
    elif task == "bump":
        distance_sq = (x[:, 0] - 0.35).square() + (x[:, 1] - 0.65).square()
        y = torch.exp(-distance_sq / (2 * 0.15**2))
    elif task == "feedback":
        y = torch.tanh(x[:, 0] + x[:, 1] * x[:, 2] - x[:, 3])
    return x, y[:, None]


def fit(model, train_x, train_y, seed, rate=0.003):
    """Train every gain and both cutoffs, including in all hidden layers."""
    rng = torch.Generator().manual_seed(2300000 + seed)
    trainable = [p for p in model.parameters() if p.requires_grad]
    adam = torch.optim.Adam(trainable, lr=rate)
    model.train()
    for _ in range(1000):
        ids = torch.randperm(len(train_x), generator=rng)[:32]
        prediction = model(train_x[ids])
        loss = (prediction - train_y[ids]).square().mean()
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
    model.calibrate(train_x)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=INPUTS, default="cosine")
    parser.add_argument("--depth", type=int, choices=[2, 6, 12], default=12)
    parser.add_argument("--filters", type=int, choices=[2, 6], default=2)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=["plain", "fixed"])
    parser.add_argument("--rate", type=float, default=0.003, help="Adam learning rate")
    parser.add_argument("--seed", type=int, default=3101, help="First training draw")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1 or not 0 < args.rate < math.inf:
        parser.error("Use a positive run count and a finite positive learning rate.")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Choose each method only once.")

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    print(f"{args.task}, {args.depth} hidden layers, {args.filters} filters per connection")
    print(f"T = {T:.6f}, gamma = {GAMMA:.6f}, Adam learning rate = {args.rate:g}")
    errors = {method: [] for method in args.methods}
    for seed in range(args.seed, args.seed + args.runs):
        train_x, train_y = samples(args.task, seed)
        test_x, test_y = samples(args.task, seed, test=True)
        baseline = (test_y - train_y.mean()).square().mean().item()
        print(f"Seed {seed}    test MSE for the constant predictor = {baseline:.7g}")
        for method in args.methods:
            model = PhyKAN(INPUTS[args.task], args.depth, args.filters, method, seed)
            fit(model, train_x, train_y, seed, args.rate)
            with torch.no_grad():
                mse = (model(test_x) - test_y).square().mean().item()
            errors[method].append(mse)
            print(f"  {method:10s} test MSE = {mse:.7g}", flush=True)

    if args.runs > 1:
        print("Median test MSE and middle 50% across training runs")
        for method, values in errors.items():
            lower, _, upper = quantiles(values, n=4, method="inclusive")
            print(f"  {method:10s} {median(values):.7g}  [{lower:.7g}, {upper:.7g}]")


if __name__ == "__main__":
    main()
