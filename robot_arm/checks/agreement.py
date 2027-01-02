"""Does the fast training do exactly what the plain network and PyTorch's own Adam do?

For every architecture: 200 steps from the same starts, for two copies with different data sets and learning rates, in
double precision on the processor against ArmNetwork with torch.optim.Adam; then the outputs and gradients of the
graphics chip or card, if there is one (single precision), against double precision. About a minute.
Press Run, or: python robot_arm/checks/agreement.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))        # the repository

from robot_arm import training                                      # noqa: E402
from robot_arm.arm import TRAIN, data_set, seed_of                  # noqa: E402
from robot_arm.models import models                                 # noqa: E402
from robot_arm.networks import ArmNetwork                           # noqa: E402
from robot_arm.training import BATCH, DEVICE, LAST_RATE, flat, predict, starts, train_together, unflat  # noqa: E402

STEPS = 200                                     # the validation poses are looked at once, at the end
SEEDS, RATES = (11, 12), (0.003, 0.01)
CHIP_TOLERANCE = 1e-4                           # single precision, relative to the largest value


def plain_training(model, data, seed, rate):
    network = ArmNetwork(model, seed)
    adam = torch.optim.Adam(network.parameters(), lr=rate)
    random = np.random.default_rng(seed_of("batches", 0))
    poses = random.integers(TRAIN, size=(STEPS, BATCH))
    x, y = torch.tensor(data.x), torch.tensor(data.measured)
    for step in range(STEPS):
        adam.param_groups[0]["lr"] = rate * LAST_RATE ** (step / STEPS)
        loss = (network(x[poses[step]]) - y[poses[step]]).square().mean()
        adam.zero_grad()
        loss.backward()
        adam.step()
    return torch.cat([p.detach().flatten() for p in network.parameters()])


def gradients(model, data, device, dtype):
    arrays = [a.to(device).requires_grad_() for a in starts(model, SEEDS, dtype)]
    x = torch.tensor(np.stack([d.x[:BATCH] for d in data]), dtype=dtype, device=device)
    y = torch.tensor(np.stack([d.measured[:BATCH] for d in data]), dtype=dtype, device=device)
    output = predict(arrays, x, model)
    error = (output - y).square().mean()
    return [output.detach().cpu().double()] + [g.cpu().double() for g in torch.autograd.grad(error, arrays)]


def main():
    torch.set_num_threads(4)
    data = [data_set(901), data_set(902)]       # no stage uses these numbers
    usual, training.CHECK_EVERY = training.CHECK_EVERY, STEPS
    passed = True
    for model in models(500):
        fast = train_together(model, data, [0, 1], SEEDS, RATES, (0,), STEPS, "cpu", torch.float64).best
        plain = torch.stack([plain_training(model, data[i], SEEDS[i], RATES[i]) for i in range(2)]).numpy()
        difference = np.abs(fast - plain).max()
        assert np.array_equal(flat(unflat(torch.tensor(fast), model)).numpy(), fast)
        line = f"{model.name:32s} training {difference:.1e}"
        ok = difference < 1e-9
        if DEVICE != "cpu":
            pairs = zip(gradients(model, data, DEVICE, torch.float32), gradients(model, data, "cpu", torch.float64))
            worst = max(((a - b).abs().max() / b.abs().max()).item() for a, b in pairs)
            line += f"   {DEVICE} {worst:.1e}"
            ok = ok and worst < CHIP_TOLERANCE
        passed = passed and ok
        print(line, "" if ok else "  DIFFERENT", flush=True)
    training.CHECK_EVERY = usual
    print("All agree" if passed else "NOT THE SAME")


if __name__ == "__main__":
    main()
