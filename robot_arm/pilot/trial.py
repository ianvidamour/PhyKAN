"""Six-axis arm: sigmoid, SiLU and ReLU networks at the size of the paper's tuned PhyKAN (1,998 parameters).

The arm is a black box: the published equations plus noise of +-0.1 rad on every joint. The networks learn from the noisy
positions; every choice uses noisy validation points; the final error is against the true position.

Task, split, training length and batches are those of the paper's tuning study (Review_Responses/Smoothness_Checks/
Robot_Tuning in the paper's published repository). The data are generated here from the same equations, so they are not
its files: the comparison with its PhyKAN and ReLU is of averages, not run by run.

    python trial.py check      equations, network sizes and the time of a step
    python trial.py screen     every unit, layout, learning rate and decay on runs 0-2; validation only
    python trial.py repeat     the best setting of each unit on new runs 6-9; error against the true position
"""
import csv
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from published_equations import fw_kin, noised_fw_kin

HERE = Path(__file__).resolve().parent / "results"           # where the tables are kept
NOISE = 0.1                                             # rad
STEPS, BATCH = 100_000, 500
LAYOUTS = {"two layers": [6, 115, 10, 3],               # three of that study's five layouts, 1,998 parameters each
           "three layers": [6, 25, 33, 26, 3],
           "four layers": [6, 25, 24, 23, 23, 3]}
UNITS = {"sigmoid": torch.sigmoid, "silu": torch.nn.functional.silu, "relu": torch.relu}
RATES = (0.001, 0.003, 0.01, 0.03)
DECAYS = (1.0, 0.97)                                    # the rate is multiplied by this every 1,000 steps
SCREEN_RUNS, REPEAT_RUNS = (0, 1, 2), (6, 7, 8, 9)
DEVICE = "mps"


def make_data():
    """20,000 random poses: inputs in [0, 1], noisy positions and true positions, in metres."""
    torch.manual_seed(20261230)
    x = torch.rand(20_000, 6)
    true = fw_kin(x)[1]
    noisy = noised_fw_kin(x, NOISE)[1]
    return x, noisy, true


def split(run):
    """That study's split: the first 15,000 poses shuffled by the run number, 12,000 to train and 3,000 to validate."""
    order = np.random.RandomState(run).permutation(15_000)
    return order[:12_000], order[12_000:]


def start(layout, run):
    """PyTorch's usual starting weights, with that study's seed."""
    torch.manual_seed(81_000 + run)
    arrays = []
    for a, b in zip(layout[:-1], layout[1:]):
        layer = torch.nn.Linear(a, b)
        arrays += [layer.weight.detach().clone(), layer.bias.detach().clone()]
    return arrays


def predict(arrays, x, unit):
    """x: [network, point, input]. The networks do not interact."""
    for i in range(0, len(arrays), 2):
        if i:
            x = unit(x)
        x = torch.bmm(x, arrays[i].transpose(1, 2)) + arrays[i + 1][:, None]
    return x


def mean_squared_error(arrays, x, y, unit):
    return (predict(arrays, x, unit) - y).square().mean((1, 2))


def train(data, unit, layout, settings, steps=STEPS):
    """One network for each setting (rate, decay, run), all trained together with Adam. Returns the weights after the
    last step and the validation error there, as in that study."""
    x, noisy, _ = data
    unit = UNITS[unit]
    splits = [split(run) for _, _, run in settings]
    train_x = torch.stack([x[a] for a, _ in splits]).to(DEVICE)
    train_y = torch.stack([noisy[a] for a, _ in splits]).to(DEVICE)
    val_x = torch.stack([x[b] for _, b in splits]).to(DEVICE)
    val_y = torch.stack([noisy[b] for _, b in splits]).to(DEVICE)
    starts = [start(LAYOUTS[layout], run) for _, _, run in settings]
    arrays = [torch.stack(same).to(DEVICE).requires_grad_() for same in zip(*starts)]
    mean = [torch.zeros_like(a) for a in arrays]        # Adam's running averages
    square = [torch.zeros_like(a) for a in arrays]
    rates = torch.tensor([rate for rate, _, _ in settings], device=DEVICE)
    decays = torch.tensor([decay for _, decay, _ in settings], device=DEVICE)
    draws = np.random.default_rng(1701)
    for step in range(1, steps + 1):
        if step % 1000 == 1:                            # the same batches for every network
            points = torch.tensor(draws.integers(12_000, size=(1000, BATCH)), device=DEVICE)
            rate = rates * decays ** ((step - 1) // 1000)
        batch = points[(step - 1) % 1000]
        error = mean_squared_error(arrays, train_x[:, batch], train_y[:, batch], unit).sum()
        gradients = torch.autograd.grad(error, arrays)
        with torch.no_grad():
            for a, m, s, g in zip(arrays, mean, square, gradients):
                m.lerp_(g, 0.1)
                s.lerp_(g * g, 0.001)
                size = (s / (1 - 0.999 ** step)).sqrt() + 1e-8
                a -= rate.view(-1, *[1] * (a.dim() - 1)) / (1 - 0.9 ** step) * m / size
    with torch.no_grad():
        validation = mean_squared_error(arrays, val_x, val_y, unit)
    return [a.detach() for a in arrays], validation.cpu().numpy()


def geometric_mean(values):
    values = np.asarray(values, dtype=float)
    return float(np.exp(np.log(values).mean())) if np.isfinite(values).all() else np.inf


def write(name, rows):
    with open(HERE / name, "w", newline="") as f:
        table = csv.DictWriter(f, rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def check():
    x, noisy, true = make_data()
    print("noise in the positions, mean squared error", (noisy - true).square().mean().item())
    print("variance of x, y, z", true.var(0).tolist())
    for name, layout in LAYOUTS.items():
        print(name, layout, sum(a.numel() for a in start(layout, 0)), "parameters")
    # my Adam and forward pass against PyTorch's own, one network, 200 steps
    layout = LAYOUTS["three layers"]
    global DEVICE
    device, DEVICE = DEVICE, "cpu"
    mine, _ = train((x, noisy, true), "silu", "three layers", [(0.003, 0.97, 0)], steps=200)
    arrays = [a.requires_grad_() for a in start(layout, 0)]
    adam = torch.optim.Adam(arrays, lr=0.003)
    points = np.random.default_rng(1701).integers(12_000, size=(1000, BATCH))
    rows = split(0)[0]
    for step in range(1, 201):
        adam.param_groups[0]["lr"] = 0.003 * 0.97 ** ((step - 1) // 1000)
        batch = rows[points[step - 1]]
        h = x[batch]
        for i in range(0, len(arrays), 2):
            h = torch.nn.functional.linear(h if i == 0 else torch.nn.functional.silu(h), arrays[i], arrays[i + 1])
        adam.zero_grad()
        (h - noisy[batch]).square().mean().backward()
        adam.step()
    print("largest difference from PyTorch's Adam after 200 steps",
          max((a - b[0]).abs().max().item() for a, b in zip(arrays, mine)))
    DEVICE = device
    settings = list(product(RATES, DECAYS, SCREEN_RUNS))
    train((x, noisy, true), "silu", "four layers", settings, steps=100)
    t = time.time()
    train((x, noisy, true), "silu", "four layers", settings, steps=1000)
    print(f"{len(settings)} networks: {(time.time() - t):.2f} ms a step on {device}")


def screen():
    data = make_data()
    settings = list(product(RATES, DECAYS, SCREEN_RUNS))
    rows = []
    for unit, layout in product(UNITS, LAYOUTS):
        t = time.time()
        _, validation = train(data, unit, layout, settings)
        for (rate, decay, run), error in zip(settings, validation):
            rows.append(dict(unit=unit, layout=layout, rate=rate, decay=decay, run=run, validation=float(error)))
        write("screen.csv", rows)
        print(unit, layout, f"{time.time() - t:.0f} s", flush=True)


def best_settings():
    with open(HERE / "screen.csv") as f:
        rows = list(csv.DictReader(f))
    found = {}
    for unit in UNITS:
        groups = {}
        for row in rows:
            if row["unit"] == unit:
                key = row["layout"], float(row["rate"]), float(row["decay"])
                groups.setdefault(key, []).append(float(row["validation"]))
        scores = {key: geometric_mean(errors) for key, errors in groups.items()}
        found[unit] = sorted(scores.items(), key=lambda pair: pair[1])
    return found


def repeat():
    data = make_data()
    x, _, true = data
    rows = []
    for unit, ranking in best_settings().items():
        (layout, rate, decay), _ = ranking[0]
        arrays, validation = train(data, unit, layout, [(rate, decay, run) for run in REPEAT_RUNS])
        test_x = x[15_000:].to(DEVICE).expand(len(REPEAT_RUNS), -1, -1)
        miss = predict(arrays, test_x, UNITS[unit]).cpu() - true[15_000:]
        for i, run in enumerate(REPEAT_RUNS):
            rows.append(dict(unit=unit, layout=layout, rate=rate, decay=decay, run=run, validation=float(validation[i]),
                             test=miss[i].square().mean().item(),
                             median_distance_mm=1000 * miss[i].norm(dim=1).median().item()))
        print(unit, layout, rate, decay, "test", geometric_mean([r["test"] for r in rows if r["unit"] == unit]), flush=True)
    write("repeat.csv", rows)


if __name__ == "__main__":
    {"check": check, "screen": screen, "repeat": repeat}[sys.argv[1]]()
