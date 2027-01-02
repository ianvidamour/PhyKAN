"""Which element on the connections: the filter, the sigmoid or the fixed peak? The proper version of scaling.py.

Run in an exploratory folder on 31 December 2026 and 1 January 2027, and copied here as it was run. It reads the
networks of the Fourier study and changes nothing there.

WHY. scaling.py (2 functions and 3 starts in each cell) showed two things. The wiring, one curve on every connection
and the curves added, beats standard networks of the same size by more the more inputs there are, also when the inputs
interact through hidden sums. But it could not rank the three elements that can sit on a connection: each of them failed
to train in some cells, and the networks did not start alike (the filters start spread over the range of the input, the
sigmoid units start as almost straight lines). This test gives every network the same care and enough repeats.

WHAT IS LEARNED. D inputs, uniform in [0, 1]. Each input acts through its own curve of the Fourier study. z is the sum
of the D curves, with variance 1; z_a and z_b are such sums over the first and the second half of the inputs. Seven
kinds of function, each scaled to variance 1, six new functions of each kind and size (numbers 101 to 106):

    sum, smooth         y = z, curves of the smooth family (alpha 4)     the Fourier study; a table per input stores it
    sum, less smooth    y = z, alpha 2
    sum, not smooth     y = z, alpha 1
    square              y = z^2                 one hidden sum, then a curve with one turning point
    wave                y = sin(2.5 z)          one hidden sum, then a curve with three turning points
    product             y = z_a z_b             two hidden sums; no single input predicts anything by itself
    two stages          y = (z_a^2 - 1 + z_b)^2 a hidden sum is bent, added to a second sum, and the result is bent again
For every function the share of its variance that the best possible table per input explains is stored beside the
results ("table_share").

THE NETWORKS. Four, at the same number of parameters (within 5%).
    PhyKAN        Q filters on every connection (3 trained numbers each), the repository's formulas
    Additive      sigmoid units on every connection (3 trained numbers each: slope, offset, height)
    Fixed peaks   Gaussian peaks at fixed, equally spaced places on every connection, only their heights trained: three
                  peaks for every filter, so the same number of parameters. A table with smooth entries.
    Standard      units that each see all inputs
The first three have the same wiring and differ only in the element. Elements on a connection: 4 for a plain sum (the
Fourier study's network without a hidden layer); otherwise 3 from every input and 5 after every hidden node. Hidden
nodes: one for square and wave, two for the product, two and then one for the two stages. At a hidden node the sum is
given mean 0 and standard deviation 1 over the training points, and activity = sigmoid(slope times that).

THE SAME CARE FOR EVERY NETWORK. Each of the first three is tried in the same four versions, and each version has its
learning rate tuned in the same way:
    the slope at the hidden node    "narrow node", 0.394, the repository's rule: 2.5 standard deviations of the sum use
                                    the activities 0.27 to 0.73;  "wide node", 1: they use 0.08 to 0.92
    the start                       "usual start": the element's own. Filters as the repository starts them, sigmoid
                                    units as PyTorch starts a layer (the repository's additive network), peaks with small
                                    random heights.
                                    "common start": one rule for all three elements. The elements of a connection start
                                    with their centres at the middles of equal parts of the range of what arrives (0 to
                                    1 from an input; the activities of 2.5 standard deviations after a node), each as
                                    wide as one part. Heights from the inputs are small and random. Heights after a node
                                    are fitted so that the curve starts as a straight line: the network starts as a sum
                                    of one curve per input.
A plain sum has no node: two versions (the two starts), and one for the peaks, whose places are fixed.
The standard network is tried in eight versions: sigmoid or SiLU units, one or two hidden layers, with or without the
sums arriving at its units given mean 0 and variance 1; started as PyTorch starts it.

THE PROTOCOL, that of the Fourier study in small. Training: 5,000 iterations of Adam on all training points (64 for
every input); every 100 iterations the error on 1,024 validation points is measured and the weights with the lowest are
kept.
    1. Tuning. Every version: 5 starts at each rate from 0.001 to 0.1; the rate with the lowest median validation error;
       when that is the lowest or highest rate tried, two more on that side, until it is not.
    2. Choice. For each of the four networks, the version with the lowest median validation error.
    3. Measuring. 10 new starts of the chosen version at its rate, each scored once on 8,192 test points: the share of
       the function's variance that is missed (1 = no better than the mean). The PhyKAN and the additive network exactly
       as in the repository (usual start, narrow node) are measured as well, whatever was chosen.
The test points play no part in any choice.

Run:    python proper.py check                       our formulas against the repository's, and the starts
        python proper.py time 16 wave                seconds for one cell
        python proper.py worker 4,8,16,32            works through the cells of these sizes; several workers share them
        python proper_report.py                      tables of what is finished
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPOSITORY = Path(__file__).resolve().parents[3]            # pilot/, this study, development/, then the repository
sys.path[:0] = [str(REPOSITORY), str(REPOSITORY / "fourier")]
from smoothness.functions import Function                                                   # noqa: E402
from smoothness.networks import (ENCODE_LOG_F0, ENCODE_LOG_SPAN, GAIN_LIMIT, LOG_F0, LOG_Q0, LOG_QSPAN, LOG_SPAN,   # noqa: E402
                                 SCALE, WIDTH, Network, encode, filter_layer, standardise)

HERE = Path(__file__).resolve().parent
RESULTS, CLAIMS = HERE / "proper_results", HERE / "proper_claims"

SMOOTHNESS = {"sum, smooth": 4, "sum, less smooth": 2, "sum, not smooth": 1}
KINDS = (*SMOOTHNESS, "square", "wave", "product", "two stages")
MEMBERS = (101, 102, 103, 104, 105, 106)
POINTS_PER_INPUT, VALIDATION, TEST = 64, 1024, 8192

RATES = (0.001, 0.003, 0.01, 0.03, 0.1)                  # the rates every version starts with
LADDER = (0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)     # every rate that may be tried
TUNING_STARTS, STARTS = 5, 10
ITERATIONS, CHECK_EVERY = 5000, 100

OUTPUT_GAIN = 30                    # largest gain of the filters into the output, as in the Fourier study
NARROW, WIDE = SCALE / WIDTH, 1.0   # the slope at a hidden node: the repository's 0.394, and 1
REACH = 2.5                         # standard deviations of the sum at a node over which the elements after it are spread
RIDGE = 0.01                        # keeps the heights of the fitted line small when the elements overlap
ELEMENTS = {"PhyKAN": "filter", "Additive": "sigmoid", "Fixed peaks": "peak"}
PEAKS_FOR_A_FILTER = 3              # so that the networks have the same number of parameters


# ---- The functions

def raw(kind, D, member, x):
    if kind in SMOOTHNESS:
        return Function(D, SMOOTHNESS[kind], member)(x)
    if kind in ("square", "wave"):
        z = Function(D, 4, member)(x)                    # mean 0 and variance 1 (whole periods of cosines)
        return z ** 2 if kind == "square" else np.sin(2.5 * z)
    half = D // 2
    z_a, z_b = Function(half, 4, member)(x[:, :half]), Function(half, 4, 500 + member)(x[:, half:])
    return z_a * z_b if kind == "product" else (z_a ** 2 - 1 + z_b) ** 2


def scale_of(kind, D, member):
    """Mean and standard deviation of the function, from a large sample."""
    values = raw(kind, D, member, np.random.default_rng([61, KINDS.index(kind), D, member]).uniform(0, 1, (100_000, D)))
    return values.mean(), values.std()


def points(kind, D, member, part, count, scale):
    x = np.random.default_rng([62, KINDS.index(kind), D, member, part]).uniform(0, 1, (count, D))
    y = (raw(kind, D, member, x) - scale[0]) / scale[1]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def table_share(kind, D, member, scale, bins=32):
    """Share of the variance that the best sum of one curve per input explains: what tables per input can store.
    The inputs are independent, so the best such sum is the sum of the means of y at each value of one input."""
    x = np.random.default_rng([63, KINDS.index(kind), D, member]).uniform(0, 1, (200_000, D))
    y = (raw(kind, D, member, x) - scale[0]) / scale[1]
    share = 0
    for i in range(D):
        which = np.minimum((x[:, i] * bins).astype(int), bins - 1)
        means = np.bincount(which, weights=y, minlength=bins) / np.bincount(which, minlength=bins)
        share += np.mean(means[which] ** 2)
    return float(share)


# ---- The networks with one curve on every connection

def filter_settings(centre, width):
    """Raw centre and raw sharpness of Q filters whose response peaks at the activity `centre` and falls to half power
    `width` away from it (both in units of activity). The repository's numbers are raw values r with
    sigmoid(r / WIDTH) = s, centre frequency 10^(LOG_F0 + LOG_SPAN s) and Q = 10^(LOG_Q0 + LOG_QSPAN s)."""
    s_centre = ((ENCODE_LOG_F0 + ENCODE_LOG_SPAN * centre - LOG_F0) / LOG_SPAN).clamp(0.02, 0.98)
    ratio = 10 ** (ENCODE_LOG_SPAN * width)                   # frequency at half power over the centre frequency
    q = (1 / (ratio - 1 / ratio)).clamp(0.12, 8)              # from 1 = Q (ratio - 1 / ratio)
    s_q = (torch.log10(q) - LOG_Q0) / LOG_QSPAN
    return WIDTH * torch.logit(s_centre), WIDTH * torch.logit(s_q)


def filter_response(activity, raw_centre, raw_q):
    """Response of a Q filter with gain 1: the repository's formula (filter_layer), for one filter."""
    centre = 10 ** (LOG_F0 + LOG_SPAN * torch.sigmoid(raw_centre / WIDTH))
    q = 10 ** (LOG_Q0 + LOG_QSPAN * torch.sigmoid(raw_q / WIDTH))
    x = encode(activity) / centre
    return 1 / torch.sqrt(1 + (q * (x - 1 / x)) ** 2)


class Wired:
    """The wiring of the PhyKAN with one of three elements on every connection.

    element     "filter", "sigmoid" or "peak"
    sizes       nodes in each layer, from the inputs to the single output: (D, 1) is a plain sum, (D, 2, 1) has two
                hidden nodes
    counts      elements on a connection, for each layer of connections
    slope       at a hidden node, activity = sigmoid(slope z), z the sum with mean 0 and standard deviation 1
    how         "usual" or "common": the start (see the top of the file)

    The weights are one long vector: for each layer an array [from, to, element, 3] (peaks: [from, to, element], the
    heights), then the bias of the output. Filters: raw gain, raw centre, raw sharpness, as in the repository.
    Sigmoid units: slope, offset, height.
    """

    def __init__(self, element, sizes, counts, slope=NARROW, how="usual"):
        self.element, self.sizes, self.counts, self.slope, self.how = element, tuple(sizes), tuple(counts), slope, how
        numbers = () if element == "peak" else (3,)
        self.shapes = [(a, b, k, *numbers) for a, b, k in zip(sizes[:-1], sizes[1:], counts)]
        self.parameters = int(sum(np.prod(shape) for shape in self.shapes)) + 1
        low, high = torch.sigmoid(torch.tensor([-REACH * slope, REACH * slope])).tolist()
        self.ranges = [(0.0, 1.0)] + [(low, high)] * (len(counts) - 1)        # what arrives at each layer of connections
        self.places = [torch.linspace(low, high, k) for (low, high), k in zip(self.ranges, counts)]         # peaks only
        self.spacing = [(high - low) / (k - 1) for (low, high), k in zip(self.ranges, counts)]              # peaks only
        if element == "filter":
            self.repository = Network("phykan", sizes[0], tuple(sizes[1:-1]), filters=tuple(counts), filter="q",
                                      normalisation="fixed" if len(sizes) > 2 else "none", output_gain=OUTPUT_GAIN,
                                      output_bias=True)

    # ---- The formula

    def split(self, weights):
        arrays, at = [], 0
        for shape in self.shapes:
            size = int(np.prod(shape))
            arrays.append(weights[at:at + size].reshape(shape))
            at += size
        return arrays

    def sums(self, activity, array, layer):
        """The sum arriving at each node of the next layer, [point, to]. activity: [point, from]."""
        last = layer == len(self.shapes) - 1
        if self.element == "filter":            # gains within +-1.5 before a hidden node, +-30 into the output
            if last:
                return OUTPUT_GAIN * filter_layer(activity, array, "q")
            return filter_layer(activity, array, "q", GAIN_LIMIT)
        if self.element == "sigmoid":
            units = torch.sigmoid(array[..., 0] * activity[:, :, None, None] + array[..., 1])       # [point, from, to, unit]
            return (array[..., 2] * units).sum(dim=(1, 3))
        places = self.places[layer].to(activity.device)
        peaks = torch.exp(-0.5 * ((activity[..., None] - places) / self.spacing[layer]) ** 2)      # [point, from, peak]
        return torch.einsum("pfk,ftk->pt", peaks, array)

    def predict(self, weights, x, training=None):
        """Output for each row of x. The means and standard deviations at the hidden nodes come from the training
        points: x itself when `training` is not given; otherwise the training points go through below x."""
        count = len(x)
        activity = x if training is None else torch.cat((x, training))
        for layer, array in enumerate(self.split(weights[:-1])):
            total = self.sums(activity, array, layer)
            if layer < len(self.shapes) - 1:
                z = standardise(total, total[count:] if training is not None else total)
                activity = torch.sigmoid(self.slope * z)
        return (total[:, 0] + weights[-1])[:count]

    # ---- The starts

    def start(self, seed):
        torch.manual_seed(seed)
        if self.how == "common":
            return self.common_start()
        if self.element == "filter":
            return self.repository.start(seed)
        if self.element == "peak":
            return torch.cat((0.1 * torch.randn(self.parameters - 1), torch.zeros(1)))
        parts = []                               # as the repository starts an additive block: PyTorch's usual start for
        for a, b, k, _ in self.shapes:           # one input, k units and one output
            for _ in range(a * b):
                inner, outer = torch.nn.Linear(1, k), torch.nn.Linear(k, 1, bias=False)
                parts.append(torch.stack((inner.weight[:, 0], inner.bias, outer.weight[0]), dim=1).detach().reshape(-1))
        return torch.cat(parts + [torch.zeros(1)])

    def common_start(self):
        parts, bias = [], torch.zeros(1)
        for layer, shape in enumerate(self.shapes):
            a, b, k = shape[:3]
            last = layer == len(self.shapes) - 1
            low, high = self.ranges[layer]
            part = (high - low) / k
            centre = low + part * (torch.arange(k) + 0.5 + 0.5 * (torch.rand(a, b, k) - 0.5))   # near the middle of each part
            width = part * torch.empty(a, b, k).uniform_(0.8, 1.25)
            sign = (torch.randint(0, 2, (a, b, k)) * 2 - 1).float()                             # sigmoid units: rising or falling
            if layer == 0:
                height = (2 * torch.rand(a, b, k) - 1) * (1 / np.sqrt(k * a) if last else 0.5)
            else:
                height, constant = self.line(layer, centre, width, sign)
                if last:
                    bias = bias + constant
                elif self.element == "filter":                  # before a node only the shape counts: keep the gains
                    height = height / height.abs().max().clamp(min=1)                           # inside their limit
            parts.append(self.numbers(layer, centre, width, sign, height).reshape(-1))
        return torch.cat(parts + [bias])

    def responses(self, layer, grid, centre, width, sign):
        """What each element gives with height 1 at the activities `grid`: [grid, from, to, element]."""
        activity = grid[:, None, None, None]
        if self.element == "sigmoid":
            return torch.sigmoid(sign * 4 / width * (activity - centre))
        if self.element == "peak":
            peaks = torch.exp(-0.5 * ((activity - self.places[layer]) / self.spacing[layer]) ** 2)
            return peaks.expand(len(grid), *centre.shape)
        return filter_response(activity, *filter_settings(centre, width))

    def line(self, layer, centre, width, sign):
        """Heights that make the curve of every connection a straight line from -1 to 1 over the range of what
        arrives, rising or falling at random (least squares, with a constant that goes into the bias of the output)."""
        low, high = self.ranges[layer]
        grid = torch.linspace(low, high, 101)
        basis = self.responses(layer, grid, centre, width, sign)
        basis = torch.cat((basis, torch.ones_like(basis[..., :1])), dim=-1).permute(1, 2, 0, 3)     # [from, to, grid, element + 1]
        direction = (torch.randint(0, 2, centre.shape[:2]) * 2 - 1).float()
        target = direction[..., None, None] * torch.linspace(-1, 1, 101)[:, None]                   # [from, to, grid, 1]
        normal = basis.transpose(-1, -2) @ basis / len(grid) + RIDGE * torch.eye(basis.shape[-1])
        solution = torch.linalg.solve(normal, basis.transpose(-1, -2) @ target / len(grid))[..., 0]
        return solution[..., :-1], solution[..., -1].sum().reshape(1)

    def numbers(self, layer, centre, width, sign, height):
        """The trained numbers of elements with these centres, widths and heights."""
        if self.element == "peak":
            return height
        if self.element == "sigmoid":
            slope = sign * 4 / width                        # a sigmoid rises over about 4 / slope
            return torch.stack((slope, -slope * centre, height), dim=-1)
        limit = OUTPUT_GAIN if layer == len(self.shapes) - 1 else GAIN_LIMIT
        raw_gain = WIDTH * torch.logit(((height / limit).clamp(-0.95, 0.95) + 1) / 2)       # gain = limit (2 sigmoid(r / WIDTH) - 1)
        return torch.stack((raw_gain, *filter_settings(centre, width)), dim=-1)


def standard(D, unit, budget, second, normalisation):
    """The standard network with one hidden layer (or two, the second of `second` units) nearest to the budget and
    never more than 5% smaller. One unit costs D + 2 parameters."""
    best = None
    for h in range(1, 400):
        hidden = (h, second) if second else (h,)
        network = Network("dense", D, hidden, unit=unit, normalisation=normalisation, output_bias=True)
        if network.parameters < 0.95 * budget:
            continue
        if best is None or abs(network.parameters - budget) < abs(best.parameters - budget):
            best = network
    return best


def shape_of(kind, D):
    """Sizes of the layers and elements on a connection."""
    if kind in SMOOTHNESS:
        return (D, 1), (4,)
    if kind == "two stages":
        return (D, 2, 1, 1), (3, 5, 5)
    return (D, 2 if kind == "product" else 1, 1), (3, 5)


def versions(kind, D):
    """The versions of each of the four networks: {network: {version: network object}}."""
    sizes, counts = shape_of(kind, D)
    nodes = {"": NARROW} if len(sizes) == 2 else {", narrow node": NARROW, ", wide node": WIDE}
    found = {}
    for name, element in ELEMENTS.items():
        k = [PEAKS_FOR_A_FILTER * count for count in counts] if element == "peak" else counts
        found[name] = {}
        for how in ("usual", "common"):
            if element == "peak" and len(sizes) == 2 and how == "common":
                continue                                    # no node and fixed places: the two starts are the same
            for word, slope in nodes.items():
                found[name][f"{how} start{word}"] = Wired(element, sizes, k, slope, how)
    budget = found["PhyKAN"][repository_version(kind)].parameters
    found["Standard"] = {}
    for unit in ("sigmoid", "silu"):
        for layers, second in (("1 layer", 0), ("2 layers", 4)):
            for word, normalisation in (("", "none"), (", sums standardised", "fixed")):
                found["Standard"][f"{unit}, {layers}{word}"] = standard(D, unit, budget, second, normalisation)
    return found


def repository_version(kind):
    return "usual start" if kind in SMOOTHNESS else "usual start, narrow node"


# ---- Training: every rate and start of one network at once

def train(network, data, rates, seeds):
    """One training for every rate and seed. Returns, each [rate, seed]: the lowest validation error, the test error
    of the weights that had it, and the validation error at every check. A training that diverged has infinity."""
    (x, y), (x_val, y_val), (x_test, y_test) = data
    rows = [(rate, seed) for rate in rates for seed in seeds]
    weights = torch.stack([network.start(seed) for _, seed in rows])           # the same starts at every rate
    rate = torch.tensor([r for r, _ in rows])[:, None]
    forward = torch.func.vmap(lambda w: network.predict(w, x))
    on_validation = torch.func.vmap(lambda w: network.predict(w, x_val, x))
    on_test = torch.func.vmap(lambda w: network.predict(w, x_test, x))
    mean, square = torch.zeros_like(weights), torch.zeros_like(weights)
    best, kept, curve = torch.full((len(rows),), float("inf")), weights.clone(), []
    for step in range(1, ITERATIONS + 1):
        weights.requires_grad_(True)
        error = ((forward(weights) - y) ** 2).mean(dim=1)
        gradient, = torch.autograd.grad(error.sum(), weights)
        weights = weights.detach()
        mean = 0.9 * mean + 0.1 * gradient
        square = 0.999 * square + 0.001 * gradient ** 2
        weights = weights - rate * (mean / (1 - 0.9 ** step)) / ((square / (1 - 0.999 ** step)).sqrt() + 1e-8)
        if step % CHECK_EVERY == 0:
            with torch.no_grad():
                validation = ((on_validation(weights) - y_val) ** 2).mean(dim=1)
            curve.append(torch.where(torch.isfinite(validation), validation, torch.full_like(validation, float("inf"))))
            better = validation < best                                          # False for a training that diverged
            best = torch.where(better, validation, best)
            kept[better] = weights[better]
    with torch.no_grad():
        test = ((on_test(kept) - y_test) ** 2).mean(dim=1)
    test = torch.where(torch.isfinite(best) & torch.isfinite(test), test, torch.full_like(test, float("inf")))
    shape = (len(rates), len(seeds))
    return best.view(shape).tolist(), test.view(shape).tolist(), torch.stack(curve, dim=1).view(*shape, -1).tolist()


def tune(network, data, seed):
    """The rate with the lowest median validation error over the tuning starts. While it is the lowest or highest rate
    tried, two more rates on that side are tried."""
    seeds = range(seed, seed + TUNING_STARTS)
    rates = list(RATES)
    validation, _, _ = train(network, data, rates, seeds)
    while True:
        medians = np.median(validation, axis=1)
        chosen = int(np.argmin(medians))
        at_edge = chosen in (0, len(rates) - 1) and rates[chosen] not in (LADDER[0], LADDER[-1])
        if not at_edge:
            return {"parameters": network.parameters, "rates": rates, "validation": validation, "rate": rates[chosen],
                    "median_validation": float(medians[chosen])}
        place = LADDER.index(rates[chosen])
        more = list(LADDER[max(place - 2, 0):place] if chosen == 0 else LADDER[place + 1:place + 3])
        more_validation, _, _ = train(network, data, more, seeds)
        if chosen == 0:
            rates, validation = more + rates, more_validation + validation
        else:
            rates, validation = rates + more, validation + more_validation


def measure(network, data, rate, seed):
    """New starts at the chosen rate, each scored once on the test points."""
    validation, test, curve = train(network, data, [rate], range(seed + 500, seed + 500 + STARTS))
    return {"rate": rate, "test": test[0], "validation": validation[0],
            "curves": [[float(f"{value:.4g}") for value in one] for one in curve[0]]}


# ---- One cell: one function, every network

def file_of(kind, D, member):
    return RESULTS / f"{kind.replace(',', '').replace(' ', '_')}_{D}_{member}.json"


def cell(kind, D, member):
    """Tunes every version, chooses, measures, and stores the cell. A cell that was interrupted continues from the
    versions already stored."""
    file = file_of(kind, D, member)
    result = json.loads(file.read_text()) if file.exists() else {"kind": kind, "inputs": D, "member": member, "tuning": {},
                                                                 "measured": {}, "seconds": 0, "finished": False}
    if result["finished"]:
        return result
    began = time.time()
    scale = scale_of(kind, D, member)
    data = [points(kind, D, member, part, count, scale) for part, count in enumerate((POINTS_PER_INPUT * D, VALIDATION, TEST))]
    if "table_share" not in result:
        result["table_share"] = table_share(kind, D, member, scale)
    seed = 10_000_000 * KINDS.index(kind) + 100_000 * D + 1000 * member
    found = versions(kind, D)

    def store():
        result["seconds"] += time.time() - store.since
        store.since = time.time()
        file.write_text(json.dumps(result))
    store.since = began

    for name, group in found.items():                               # 1. tuning
        for version, network in group.items():
            if version not in result["tuning"].setdefault(name, {}):
                result["tuning"][name][version] = tune(network, data, seed)
                store()
    rows = {}                                                       # 2. choice
    for name, group in found.items():
        tuned = result["tuning"][name]
        rows[name] = (name, min(tuned, key=lambda version: tuned[version]["median_validation"]))
    for name in ("PhyKAN", "Additive"):
        rows[f"{name}, as in the repository"] = (name, repository_version(kind))
    for row, (name, version) in rows.items():                       # 3. measuring
        if row in result["measured"]:
            continue
        same = [r for r in result["measured"].values() if (r["network"], r["version"]) == (name, version)]
        measured = dict(same[0]) if same else measure(found[name][version], data, result["tuning"][name][version]["rate"], seed)
        measured.update(network=name, version=version, parameters=found[name][version].parameters)
        result["measured"][row] = measured
        store()
    result["finished"] = True
    store()
    return result


def worker(sizes, kinds=KINDS, members=MEMBERS):
    """Works through the cells, smallest networks first. A cell is claimed by creating its claim file, which only one
    worker can do, so several workers share the list without doing a cell twice."""
    torch.set_num_threads(1)
    RESULTS.mkdir(exist_ok=True)
    CLAIMS.mkdir(exist_ok=True)
    for D in sizes:
        for kind in kinds:
            for member in members:
                claim = CLAIMS / file_of(kind, D, member).name
                try:
                    os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                except FileExistsError:
                    continue
                result = cell(kind, D, member)
                errors = "   ".join(f"{row} {np.median(r['test']):.4f}" for row, r in result["measured"].items())
                print(f"{kind:17} D={D:<3} {member}  {result['seconds'] / 60:5.1f} min   {errors}", flush=True)
    print("finished", sizes, flush=True)


# ---- Checks

def check():
    """Our formulas against the repository's on random weights, and what the starts look like."""
    torch.manual_seed(0)
    x, training = torch.rand(50, 6), torch.rand(200, 6)
    for sizes, counts in (((6, 1), (4,)), ((6, 2, 1), (3, 5)), ((6, 2, 1, 1), (3, 5, 5))):
        ours = Wired("filter", sizes, counts)
        weights = ours.start(1) + 0.3 * torch.randn(ours.parameters)
        difference = (ours.predict(weights, x, training) - ours.repository.predict(weights, x, training)).abs().max()
        print(f"filter   {str(sizes):13} against the repository's PhyKAN: largest difference {float(difference):.1e}")
    for sizes, counts, after in (((6, 1), (4,), ()), ((6, 1, 1), (3, 5), (5,))):
        ours = Wired("sigmoid", sizes, counts)
        theirs = Network("additive", 6, (counts[0],), unit="sigmoid", after=after, output_bias=True)
        w = theirs.start(2) + 0.3 * torch.randn(theirs.parameters)
        arrays = theirs.split(w)                # for each block: slopes [units, 1], offsets [units], heights [1, units]
        blocks = [torch.stack((arrays[i][:, 0], arrays[i + 1], arrays[i + 2][0]), dim=1).reshape(-1)
                  for i in range(0, len(arrays) - 1, 3)]
        difference = (ours.predict(torch.cat(blocks + [w[-1:]]), x, training) - theirs.predict(w, x, training)).abs().max()
        print(f"sigmoid  {str(sizes):13} against the repository's additive network: largest difference {float(difference):.1e}")
    grid = torch.linspace(0, 1, 11)
    centre, width = torch.tensor([[[0.3]]]), torch.tensor([[[0.1]]])
    raw_centre, raw_q = filter_settings(centre, width)
    one = torch.stack((WIDTH * torch.logit(torch.tensor([[[0.75]]])), raw_centre, raw_q), dim=-1)      # gain 0.5 of limit 1
    difference = (0.5 * filter_response(grid[:, None, None, None], raw_centre, raw_q)[:, 0, 0, 0]
                  - filter_layer(grid[:, None], one, "q")[:, 0]).abs().max()
    at = filter_response(torch.tensor([0.3, 0.4]), raw_centre[0, 0, 0], raw_q[0, 0, 0])
    print(f"filter response against filter_layer: {float(difference):.1e};  at the centre {float(at[0]):.3f}, one width away "
          f"{float(at[1]):.3f} (half power is 0.707)")
    print("\nThe common start. The curve after the first hidden node at the two ends and the middle of the range (a line "
          "from -1 to 1, or 1 to -1), and the output of the whole network on random inputs:")
    for element in ELEMENTS.values():
        for slope in (NARROW, WIDE):
            network = Wired(element, (8, 2, 1), (9, 15) if element == "peak" else (3, 5), slope, "common")
            weights = network.start(3)
            low, high = network.ranges[1]
            ends = torch.tensor([[low, 0.5], [0.5, 0.5], [high, 0.5]])                       # node 1 moves, node 2 stays
            curve = network.sums(ends, network.split(weights[:-1])[1], 1)[:, 0]
            output = network.predict(weights, torch.rand(2000, 8))
            usual = Wired(element, (8, 2, 1), network.counts, slope, "usual")
            usual_output = usual.predict(usual.start(3), torch.rand(2000, 8))
            print(f"  {element:8} slope {slope:.3f}  range {low:.2f} to {high:.2f}   curve {curve[0] - curve[1]:+.2f} {0:+.2f} "
                  f"{curve[2] - curve[1]:+.2f}   output: standard deviation {float(output.std()):.2f} (usual start "
                  f"{float(usual_output.std()):.2f})   parameters {network.parameters}")
    print("\nParameters of every version, 16 inputs:")
    for kind in ("sum, smooth", "wave", "product", "two stages"):
        counts = {name: sorted({network.parameters for network in group.values()}) for name, group in versions(kind, 16).items()}
        print(f"  {kind:12} {counts}")


def time_one(D, kind):
    """Seconds for the tuning of one version of each network and for one measurement."""
    torch.set_num_threads(1)
    scale = scale_of(kind, D, 101)
    data = [points(kind, D, 101, part, count, scale) for part, count in enumerate((POINTS_PER_INPUT * D, VALIDATION, TEST))]
    total = 0
    for name, group in versions(kind, D).items():
        version, network = list(group.items())[-1]
        began = time.time()
        tuned = tune(network, data, 7)
        seconds = time.time() - began
        total += seconds * len(group)
        print(f"{name:12} {version:32} {network.parameters:5} parameters   tuning {seconds:6.1f} s   rate {tuned['rate']}  "
              f"validation {tuned['median_validation']:.4f}   rates tried {len(tuned['rates'])}", flush=True)
    print(f"about {total * 1.2 / 60:.1f} minutes for the whole cell")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "time":
        time_one(int(sys.argv[2]), sys.argv[3])
    else:
        worker([int(word) for word in sys.argv[2].split(",")],
               sys.argv[3].split(";") if len(sys.argv) > 3 else KINDS,
               [int(word) for word in sys.argv[4].split(",")] if len(sys.argv) > 4 else MEMBERS)
