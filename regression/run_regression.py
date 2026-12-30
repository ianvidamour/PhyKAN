"""Does a PhyKAN with many layers learn? Trains PhyKANs with 1 to 12 hidden layers on six functions, without
normalisation, with only the mean subtracted, and with the fixed rule. Press Run, or: python regression/run_regression.py

For every function, number of layers and version:
  1. at every learning rate, CHOOSE_NETWORKS networks are trained and tested on validation examples; the rate with the
     lowest median error is chosen. While it is the lowest or the highest rate tried, the next rate beyond is tried;
  2. TEST_NETWORKS new networks are trained at the chosen rate and tested on new examples.
Network k draws its own training examples, test examples, starting parameters and batches. They are the same for the
three versions, so the versions are compared network by network.

A run can stop at any time; running it again continues (finished files are skipped).

Results: results/networks/filters_<K>/<function>/layers_<n>/<version>/choose_rate<rate>.npz, test_rate<rate>.npz and
choice.json. Each .npz file holds all the networks of one rate, one row per network.
"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))         # the repository, for common/

from common.constants import GAMMA           # noqa: E402
from common.network import Network           # noqa: E402
from common.seeds import single_seed         # noqa: E402
from common.selection import RATES, neighbour          # noqa: E402
from regression.functions import INPUTS, draw          # noqa: E402

# ---- Settings ----
WORKERS = 4                                  # networks trained at the same time, one per processor core
FUNCTIONS = ["cosine", "arm", "friedman", "wave", "bump", "feedback"]      # add new ones at the end: the place gives the seeds
LAYERS = [1, 2, 3, 4, 6, 12]                 # hidden layers
VERSIONS = {"none": ("none", None),          # name: normalisation and its scale (common/normalisation.py)
            "mean_only": ("centre", None),   # the mean is subtracted, nothing is rescaled
            "fixed": ("fixed", GAMMA)}       # the fixed rule: mean subtracted, scale 0.197
FILTERS = [2, 6]                             # filters per connection; all runs with 2 come first
WIDTH = 5                                    # nodes per hidden layer
CHOOSE_NETWORKS = 10                         # networks per rate, for choosing the rate
TEST_NETWORKS = 32                           # new networks at the chosen rate, for measuring
TRAIN_EXAMPLES = 128
TEST_EXAMPLES = 2048                         # the same number for validation
UPDATES = 1000                               # Adam updates
BATCH = 32
TEST_EVERY = 100                             # updates between two measurements of the error during training
RESULTS = HERE / "results" / "networks"
# ------------------

SEEDS = 3                                    # first number of this study's seed addresses (common/seeds.py uses 0 to 2)
STAGES = ["choose", "test"]
STREAMS = ["train examples", "test examples", "start", "batches"]


def seed_of(function, stage, k, stream):
    """The seed of one random stream of network k. The version, layers, filters and rate are not part of it."""
    return single_seed((SEEDS, FUNCTIONS.index(function), STAGES.index(stage), k, STREAMS.index(stream)))


def signal(network, x):
    """How much each hidden node still says about the input: the standard deviation of its activity over the
    examples x. Array [hidden layer, node]."""
    with torch.no_grad():
        _, sums = network(x, return_u=True)
        spread = [network.unit.activation(u).std(dim=0, correction=0) for u in sums]
    return torch.stack(spread).numpy()


def test_error(network, train_x, test_x, test_y):
    """Mean squared error on the test examples. The stored means and variances come from the training examples."""
    network.calibrate(train_x)
    with torch.no_grad():
        return float(((network(test_x) - test_y) ** 2).mean())


def train_network(function, layers, version, filters, rate, stage, k):
    """Train and test one network. Returns what is stored about it."""
    train_x, train_y = draw(function, TRAIN_EXAMPLES, seed_of(function, stage, k, "train examples"))
    test_x, test_y = draw(function, TEST_EXAMPLES, seed_of(function, stage, k, "test examples"))
    shape = [INPUTS[function]] + [WIDTH] * layers + [1]
    normalisation, scale = VERSIONS[version]
    network = Network("phykan", shape, normalisation, scale, seed=seed_of(function, stage, k, "start"),
                      filters=filters, output_bias=False)
    adam = torch.optim.Adam(network.parameters(), lr=rate)
    batches = torch.Generator().manual_seed(seed_of(function, stage, k, "batches"))

    errors = [test_error(network, train_x, test_x, test_y)]          # before training, then every TEST_EVERY updates
    signal_before = signal(network, test_x)
    for update in range(1, UPDATES + 1):
        chosen = torch.randperm(TRAIN_EXAMPLES, generator=batches)[:BATCH]
        loss = ((network(train_x[chosen], batch=True) - train_y[chosen]) ** 2).mean()
        adam.zero_grad()
        loss.backward()
        adam.step()
        if update % TEST_EVERY == 0:
            errors.append(test_error(network, train_x, test_x, test_y))
    return dict(errors=errors,
                constant_error=float(((train_y.mean() - test_y) ** 2).mean()),       # of always answering the mean
                signal_before=signal_before, signal_after=signal(network, test_x),
                weights=torch.cat([p.detach().flatten() for p in network.parameters()]).numpy(),
                statistics=network.statistics())


def train_group(function, layers, version, filters, rate, stage, networks, folder):
    """Train the networks of one rate, unless their file exists; returns their errors at the end of training."""
    path = folder / f"{stage}_rate{rate:g}.npz"
    if not path.exists():
        records = [train_network(function, layers, version, filters, rate, stage, k) for k in range(1, networks + 1)]
        arrays = {key: np.array([record[key] for record in records]) for key in records[0]}
        folder.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part.npz")                   # a half-written file never has the final name
        np.savez_compressed(unfinished, rate=rate, updates=UPDATES, test_every=TEST_EVERY, **arrays)
        os.replace(unfinished, path)
    with np.load(path) as stored:
        errors = stored["errors"][:, -1]
    assert len(errors) == networks, f"{path} was made with other settings: move it away first"
    return errors


def run_setting(setting):
    """One function, number of layers, version and number of filters: choose the rate, then train the new networks."""
    torch.set_num_threads(1)
    start = time.monotonic()
    filters, function, layers, version = setting
    folder = RESULTS / f"filters_{filters}" / function / f"layers_{layers}" / version

    # 1. The learning rate. A network that diverged (error not a number) counts as an infinite error.
    medians = {}
    to_try = list(RATES)
    while to_try:
        for rate in to_try:
            errors = train_group(function, layers, version, filters, rate, "choose", CHOOSE_NETWORKS, folder)
            medians[rate] = float(np.median(np.where(np.isnan(errors), np.inf, errors)))
        best = min(sorted(medians), key=medians.get)
        if best == max(medians):
            to_try = [neighbour(best, 1)]
        elif best == min(medians):
            to_try = [neighbour(best, -1)]
        else:
            to_try = []

    # 2. New networks at that rate.
    errors = train_group(function, layers, version, filters, best, "test", TEST_NETWORKS, folder)
    choice = dict(chosen=best, validation_median_error={f"{r:g}": medians[r] for r in sorted(medians)},
                  choose_networks=CHOOSE_NETWORKS, test_networks=TEST_NETWORKS)
    (folder / "choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    return (f"{filters} filters  {function:8s} {layers:2d} layers  {version:9s}  rate {best:<6g}  "
            f"median error {np.median(errors):.3g}  ({time.monotonic() - start:.0f} s)")


def main():
    settings = []
    for filters in FILTERS:
        for function in FUNCTIONS:
            for layers in LAYERS:
                for version in VERSIONS:
                    settings.append((filters, function, layers, version))
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for done, line in enumerate(pool.imap_unordered(run_setting, settings), start=1):
            print(f"{done:3d}/{len(settings)}  {line}", flush=True)


if __name__ == "__main__":
    main()
