"""Six-axis arm: one network, four different curves on its connections.

    original    PhyKAN filter with two corners          gain, low corner, high corner
    q           PhyKAN filter with a trained sharpness  gain, centre, sharpness
    sigmoid     w sigmoid(a x + b)                      w, a, b
    silu        w silu(a x + b)                         w, a, b

Every curve has three trained numbers and everything else is the same: layers, curves on each connection, the sigmoid
node after each sum, the output bias, the data, the batches, the learning rates and the number of runs. So a difference
comes from the curve. The task, the split and the training length are those of trial.py.

    python connections.py check       against the code of the Fourier study and the slow reference
    python connections.py timing      time of a step
    python connections.py short       every setting, a quarter of the training length, runs 0-2; validation only
    python connections.py long        the best 4 settings of each curve at the full length, runs 0-2; validation only
    python connections.py repeat      the best setting of each curve on new runs 6-9; error against the true position
"""
import csv
import math
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.constants import EPS, GAMMA as SCALE, S as WIDTH
from common.phykan import (CORNER_LOG_F0, CORNER_LOG_SPAN, GAIN_LIMIT, Q_LOG_F0, Q_LOG_SPAN, Q_START, encode)
from curves_gpu import SumOfCurves
from trial import BATCH, HERE, REPEAT_RUNS, SCREEN_RUNS, geometric_mean, make_data, split

CURVES = ("original", "q", "sigmoid", "silu")
LAYOUTS = {"12-10, 3 curves": ([6, 12, 10, 3], 3),      # nodes in each layer, curves on each connection
           "13-16, 2 curves": ([6, 13, 16, 3], 2),
           "6-8, 6 curves": ([6, 6, 8, 3], 6)}
NORMALISATIONS = ("none", "fixed")                      # of the sum before each node; fixed: the rule of the repository
RATES = (0.003, 0.01, 0.03, 0.1)
ENDS = (1.0, 0.05)                                      # the learning rate falls steadily to this fraction of itself
LONG, SHORT = 100_000, 25_000                           # training steps
KEPT = 4
DEVICE = "mps"
FAST = True                                             # False: the slow reference also on the graphics chip


def start(curve, layout, run):
    """Starting weights: for each layer of connections [from, to, curve, 3], and the output bias."""
    torch.manual_seed(81_000 + run)
    nodes, k = LAYOUTS[layout]
    layers = []
    for a, b in zip(nodes[:-1], nodes[1:]):
        if curve in ("original", "q"):                  # as in the Fourier study
            corners = torch.linspace(-1, 1, k).view(1, 1, k, 1).repeat(a, b, 1, 2)
            corners = corners + (torch.rand(corners.shape) - 0.5) * 0.01
            gains = (2 * torch.rand(a, b, k, 1) - 1) * math.sqrt(6 / (k * (a + b)))
            layer = torch.cat((gains, corners), dim=3)
            if curve == "q":                            # the same function as the original filter: Q = 0.5, half gain
                layer[..., 0] = 2 * WIDTH * torch.atanh(torch.tanh(layer[..., 0] / (2 * WIDTH)) / 2)
                s = (math.log10(Q_START) - Q_LOG_F0) / Q_LOG_SPAN
                layer[..., 2] = WIDTH * math.log(s / (1 - s))
        else:                                           # PyTorch's usual start for one input and k units
            layer = 2 * torch.rand(a, b, k, 3) - 1
            layer[..., 0] /= math.sqrt(k)
        layers.append(layer)
    return layers + [torch.zeros(1, nodes[-1])]


def connections(activity, layer, curve):
    """Sum of the curves arriving at each node. activity: [network, point, from]; layer: [network, from, to, curve, 3];
    returns [network, point, to]. On the graphics chip the same sum is done by curves_gpu.py, about ten times faster."""
    if activity.device.type == "mps" and FAST:
        return connections_gpu(activity, layer, curve)
    layer = layer[:, None]                              # one more dimension for the points
    if curve in ("original", "q"):
        gain, first, second = torch.sigmoid(layer / WIDTH).unbind(-1)
        gain = GAIN_LIMIT * (2 * gain - 1)
        f = encode(activity)[..., None, None]
        centre = 10 ** (CORNER_LOG_F0 + CORNER_LOG_SPAN * first)
        if curve == "q":
            x = f / centre
            response = torch.rsqrt(1 + (10 ** (Q_LOG_F0 + Q_LOG_SPAN * second) * (x - 1 / x)).square())
        else:
            up, down = f / 10 ** (CORNER_LOG_F0 + CORNER_LOG_SPAN * second), f / centre
            response = up * torch.rsqrt((1 + up.square()) * (1 + down.square()))
    else:
        gain, slope, shift = layer.unbind(-1)
        z = slope * activity[..., None, None] + shift
        response = torch.sigmoid(z) if curve == "sigmoid" else torch.nn.functional.silu(z)
    return (gain * response).sum((2, 4))


def connections_gpu(activity, layer, curve):
    if curve in ("sigmoid", "silu"):
        return SumOfCurves.apply(activity, layer, curve)
    gain, first, second = torch.sigmoid(layer / WIDTH).unbind(-1)
    gain = GAIN_LIMIT * (2 * gain - 1)
    p = 10 ** -(CORNER_LOG_F0 + CORNER_LOG_SPAN * first)
    if curve == "q":
        q = 10 ** (Q_LOG_F0 + Q_LOG_SPAN * second)
    else:
        q = 10 ** -(CORNER_LOG_F0 + CORNER_LOG_SPAN * second)
    return SumOfCurves.apply(encode(activity), torch.stack((gain, p, q), -1), curve)


def predict(arrays, x, curve, normalisation, training=None):
    """x: [network, point, input]. A normalised sum takes its mean and variance from x, or from `training` when it is
    given: those points then go through the network together with x."""
    points = x.shape[1]
    first = 0
    if normalisation == "fixed" and training is not None:
        x, first = torch.cat((x, training), dim=1), points
    for i, layer in enumerate(arrays[:-1]):
        if i:
            if normalisation == "fixed":
                use = x[:, first:]
                x = SCALE * (x - use.mean(1, keepdim=True)) / torch.sqrt(use.var(1, keepdim=True, correction=0) + EPS)
            x = torch.sigmoid(x / WIDTH)
        x = connections(x, layer, curve)
    return x[:, :points] + arrays[-1]


def train(data, curve, layout, normalisation, settings, steps):
    """One network for each setting (rate, end, run), all trained together with Adam. Returns the weights after the last
    step and the validation error there."""
    x, noisy, _ = data
    splits = [split(run) for _, _, run in settings]
    train_x = torch.stack([x[a] for a, _ in splits]).to(DEVICE)
    train_y = torch.stack([noisy[a] for a, _ in splits]).to(DEVICE)
    starts = [start(curve, layout, run) for _, _, run in settings]
    arrays = [torch.stack(same).to(DEVICE).requires_grad_() for same in zip(*starts)]
    mean = [torch.zeros_like(a) for a in arrays]
    square = [torch.zeros_like(a) for a in arrays]
    rates = torch.tensor([rate for rate, _, _ in settings], device=DEVICE)
    ends = torch.tensor([end for _, end, _ in settings], device=DEVICE)
    draws = np.random.default_rng(1701)
    for step in range(1, steps + 1):
        if step % 1000 == 1:
            points = torch.tensor(draws.integers(12_000, size=(1000, BATCH)), device=DEVICE)
            rate = rates * ends ** ((step - 1) / steps)
        batch = points[(step - 1) % 1000]
        output = predict(arrays, train_x[:, batch], curve, normalisation)
        error = (output - train_y[:, batch]).square().mean((1, 2)).sum()
        gradients = torch.autograd.grad(error, arrays)
        with torch.no_grad():
            for a, m, s, g in zip(arrays, mean, square, gradients):
                m.lerp_(g, 0.1)
                s.lerp_(g * g, 0.001)
                size = (s / (1 - 0.999 ** step)).sqrt() + 1e-8
                a -= rate.view(-1, *[1] * (a.dim() - 1)) / (1 - 0.9 ** step) * m / size
    arrays = [a.detach() for a in arrays]
    validation = []
    for i, (_, rows) in enumerate(splits):
        miss = score(arrays, i, curve, normalisation, x[rows], train_x[i]) - noisy[rows]
        validation.append(miss.square().mean().item())
    return arrays, validation, train_x


@torch.no_grad()
def score(arrays, i, curve, normalisation, x, training):
    """Predictions of network i, on the CPU."""
    one = [a[i:i + 1] for a in arrays]
    return predict(one, x.to(DEVICE)[None], curve, normalisation, training[None])[0].cpu()


def write(name, rows):
    with open(HERE / name, "w", newline="") as f:
        table = csv.DictWriter(f, rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def ranking(name, curve):
    """Settings (layout, normalisation, rate, end) of one curve, best first, by validation error over the runs."""
    groups = {}
    with open(HERE / name) as f:
        for row in csv.DictReader(f):
            if row["curve"] == curve:
                key = row["layout"], row["normalisation"], float(row["rate"]), float(row["end"])
                groups.setdefault(key, []).append(float(row["validation"]))
    return sorted(groups, key=lambda key: geometric_mean(groups[key]))


def run_settings(data, curve, wanted, runs, steps):
    """Train settings (layout, normalisation, rate, end), those with the same layout and normalisation together."""
    rows = []
    for layout, normalisation in dict.fromkeys(key[:2] for key in wanted):
        pairs = [key[2:] for key in wanted if key[:2] == (layout, normalisation)]
        settings = [(rate, end, run) for (rate, end), run in product(pairs, runs)]
        t = time.time()
        arrays, validation, training = train(data, curve, layout, normalisation, settings, steps)
        for i, (rate, end, run) in enumerate(settings):
            rows.append(dict(curve=curve, layout=layout, normalisation=normalisation, rate=rate, end=end, run=run,
                             steps=steps, validation=validation[i]))
            if steps == LONG and runs == REPEAT_RUNS:
                x, _, true = data
                miss = score(arrays, i, curve, normalisation, x[15_000:], training[i]) - true[15_000:]
                rows[-1].update(test=miss.square().mean().item(),
                                median_distance_mm=1000 * miss.norm(dim=1).median().item())
        print(curve, layout, normalisation, f"best {np.nanmin(validation):.3e}", f"{time.time() - t:.0f} s", flush=True)
    return rows


def stage(name):
    data = make_data()
    rows = []
    for curve in CURVES:
        if name == "short":
            wanted = list(product(LAYOUTS, NORMALISATIONS, RATES, ENDS))
            rows += run_settings(data, curve, wanted, SCREEN_RUNS, SHORT)
        elif name == "long":
            rows += run_settings(data, curve, ranking("connections_short.csv", curve)[:KEPT], SCREEN_RUNS, LONG)
        else:
            rows += run_settings(data, curve, ranking("connections_long.csv", curve)[:1], REPEAT_RUNS, LONG)
        write(f"connections_{name}.csv", rows)


def check():
    global DEVICE
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fourier"))
    from smoothness.networks import filter_layer
    for name in LAYOUTS:
        print(name, sum(a.numel() for a in start("q", name, 0)), "parameters")
    data = make_data()
    x = data[0][:300].double()
    for curve, kind in (("original", ""), ("q", "q")):
        layers = [a.double() for a in start(curve, "12-10, 3 curves", 0)]
        with torch.no_grad():
            for a in layers[:-1]:
                a += 0.5 * torch.randn_like(a)          # away from the start
            for normalisation in NORMALISATIONS:
                h = x
                for i, layer in enumerate(layers[:-1]):
                    if i:
                        if normalisation == "fixed":
                            h = SCALE * (h - h.mean(0)) / torch.sqrt(h.var(0, correction=0) + EPS)
                        h = torch.sigmoid(h / WIDTH)
                    h = filter_layer(h, layer, kind, GAIN_LIMIT)
                mine = predict([a[None] for a in layers], x[None], curve, normalisation)[0]
                print(curve, normalisation, "largest difference from the Fourier code", (mine - h).abs().max().item())
    a, b = start("original", "12-10, 3 curves", 0), start("q", "12-10, 3 curves", 0)
    y = [predict([w[None] for w in part], data[0][None, :300], c, "fixed") for part, c in ((a, "original"), (b, "q"))]
    print("original and Q filter at the start: largest difference", (y[0] - y[1]).abs().max().item())
    for curve, normalisation in product(CURVES, NORMALISATIONS):     # chip against the reference in double precision
        starts = [start(curve, "13-16, 2 curves", run) for run in range(3)]
        found = []
        for device, dtype in (("cpu", torch.float64), ("mps", torch.float32)):
            arrays = [torch.stack(same).to(device, dtype).requires_grad_() for same in zip(*starts)]
            inputs = data[0][None, :500].expand(3, -1, -1).to(device, dtype)
            output = predict(arrays, inputs, curve, normalisation)
            error = (output - data[1][None, :500].to(device, dtype)).square().mean()
            found.append([output.detach()] + list(torch.autograd.grad(error, arrays)))
        worst = [((a - b.cpu()).abs().max() / a.abs().max()).item() for a, b in zip(*found)]
        print(curve, normalisation, "chip against reference, relative: values and gradients",
              " ".join(f"{w:.1e}" for w in worst))


def timing():
    data = make_data()
    settings = list(product(RATES, ENDS, SCREEN_RUNS))
    for curve, layout in product(CURVES, LAYOUTS):
        train(data, curve, layout, "fixed", settings, 20)
        t = time.time()
        train(data, curve, layout, "fixed", settings, 300)
        print(curve, layout, f"{(time.time() - t) / 0.3:.1f} ms a step, {len(settings)} networks", flush=True)


if __name__ == "__main__":
    stages = {"check": check, "timing": timing}
    stages[sys.argv[1]]() if sys.argv[1] in stages else stage(sys.argv[1])
