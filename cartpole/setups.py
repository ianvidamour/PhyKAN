"""What every CartPole script shares: the named setups, results folders, building a network, saving a record.

A setup is a dict: network ('phykan' or 'mlp'), normalisation ('fixed', 'batchnorm' or 'none'), value (the
scale, or None), shape (e.g. '4-1-1-1'), activation ('silu', 'relu' or 'sigmoid'; ignored by PhyKAN), angle_limit
(degrees), start_range, critic_width (of the PPO critic's two hidden layers, 64 unless given). Runners add
their own keys (backend, test lengths).
"""
import math
import os
from pathlib import Path

import numpy as np

from cartpole.cartpole import STANDARD_ANGLE, STANDARD_START
from common.constants import GAMMA
from common.network import Network
from common.ppo import SETTINGS as PPO

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
# The results, made by cartpole/run_budget.py: repeat_<n>/...: each rate choice (choice.json) and every network (.npz).
NETWORKS_DIR = RESULTS / "networks"
# The outputs of the checks (cartpole/checks/start_policy.py).
ANALYSIS_DIR = RESULTS / "analysis"
# Earlier results, on disk only and read by no script: cartpole/obsolete/budget (protocol 1) and
# cartpole/obsolete/budget_protocol2 (the validation and test sets that every repeat shared before 26 December 2026).

# label -> (network, normalisation, value, shape, activation)
SETUPS = {
    "PhyKAN fixed": ("phykan", "fixed", GAMMA, "4-1-1-1", "silu"),
    "PhyKAN Q fixed": ("phykan", "fixed", GAMMA, "4-1-1-1", "silu"),
    "PhyKAN BN 0.197": ("phykan", "batchnorm", GAMMA, "4-1-1-1", "silu"),
    "PhyKAN BN 1": ("phykan", "batchnorm", 1.0, "4-1-1-1", "silu"),
    "SiLU fixed 0.394": ("mlp", "fixed", 2 * GAMMA, "4-2-2-1", "silu"),
    "SiLU fixed 1": ("mlp", "fixed", 1.0, "4-2-2-1", "silu"),
    "SiLU BN": ("mlp", "batchnorm", 1.0, "4-2-2-1", "silu"),
    "SiLU none": ("mlp", "none", None, "4-2-2-1", "silu"),
    "ReLU fixed 1": ("mlp", "fixed", 1.0, "4-2-2-1", "relu"),
    "ReLU BN": ("mlp", "batchnorm", 1.0, "4-2-2-1", "relu"),
    "ReLU none": ("mlp", "none", None, "4-2-2-1", "relu"),
    "Sigmoid fixed 0.394": ("mlp", "fixed", 2 * GAMMA, "4-2-2-1", "sigmoid"),
    "Sigmoid none": ("mlp", "none", None, "4-2-2-1", "sigmoid"),
    # Smaller networks (size study): PhyKAN with one hidden unit, MLPs with one hidden layer of two units.
    "PhyKAN fixed 4-1-1": ("phykan", "fixed", GAMMA, "4-1-1", "silu"),
    "SiLU none 4-2-1": ("mlp", "none", None, "4-2-1", "silu"),
    "SiLU fixed 1 4-2-1": ("mlp", "fixed", 1.0, "4-2-1", "silu"),
    "SiLU BN 4-2-1": ("mlp", "batchnorm", 1.0, "4-2-1", "silu"),
    "PhyKAN fixed 4-1-1 gain 4": ("phykan", "fixed", GAMMA, "4-1-1", "silu"),
    "PhyKAN fixed 4-1-1 gain 8": ("phykan", "fixed", GAMMA, "4-1-1", "silu"),
    "PhyKAN Q fixed 4-1-1 gain 8": ("phykan", "fixed", GAMMA, "4-1-1", "silu"),
    # The smallest PhyKAN, 13 parameters as SiLU 4-2-1: no hidden layer. With the fixed rule and no hidden node,
    # the mean of the output sum is subtracted during training (common/network.py, common/CENTRING.md); the
    # scale is not used. Without the subtraction this network does not learn the task (29 December 2026).
    "PhyKAN fixed 4-1 gain 32": ("phykan", "fixed", GAMMA, "4-1", "silu"),
    "PhyKAN Q fixed 4-1 gain 8": ("phykan", "fixed", GAMMA, "4-1", "silu"),
}
# Setups whose PhyKAN output edges have a wider gain range than the usual +-1.5 (26 December 2026: with +-1.5 the
# 4-1-1 network's output gain stops at the limit and the network does not learn; +-4 lets it). The small-network
# study uses +-8, the limit of the companion study, so that both use one value.
OUTPUT_GAIN_LIMIT = {"PhyKAN fixed 4-1-1 gain 4": 4.0, "PhyKAN fixed 4-1-1 gain 8": 8.0,
                     "PhyKAN Q fixed 4-1-1 gain 8": 8.0,
                     "PhyKAN fixed 4-1 gain 32": 32.0, "PhyKAN Q fixed 4-1 gain 8": 8.0}
# The 4-1 network has one stage, so each output edge alone must give the slope the task needs at the upright
# state. Trained controllers of every kind use slopes up to about 20 (angular speed); one edge gives at most
# 0.66 per unit gain with the corner filter and 13 with the Q filter (Q = 10): limits of 32 and 8.
# Setups with the Q filter (centre and sharpness Q, common/phykan.py) instead of the corner filter of the paper.
Q_FILTER = {"PhyKAN Q fixed", "PhyKAN Q fixed 4-1-1 gain 8", "PhyKAN Q fixed 4-1 gain 8"}

# The seven setups of the main comparison (protocol 2 runs these by default).
MAIN = ["PhyKAN fixed", "SiLU none", "SiLU fixed 1", "SiLU BN", "ReLU none", "ReLU fixed 1", "ReLU BN"]
# The smaller networks of the size study (run with --setups small).
SMALL = ["PhyKAN fixed 4-1-1 gain 8", "SiLU none 4-2-1", "SiLU fixed 1 4-2-1", "SiLU BN 4-2-1"]
# The PhyKAN with the Q filter (run with --setups q); it shares its seeds with "PhyKAN fixed", so the two are paired.
Q = ["PhyKAN Q fixed", "PhyKAN Q fixed 4-1-1 gain 8"]
# The MLP 4-2-2-1 with the logistic sigmoid as activation (run with --setups sigmoid).
SIGMOID = ["Sigmoid fixed 0.394", "Sigmoid none"]
# The smallest PhyKANs, 4-1 with 13 parameters, both filters (run with --setups smallest).
SMALLEST = ["PhyKAN fixed 4-1 gain 32", "PhyKAN Q fixed 4-1 gain 8"]


def make_setup(label, angle_limit=12.0, start_range=STANDARD_START, **extra):
    extra.setdefault("critic_width", PPO["critic_width"])
    network, normalisation, value, shape, activation = SETUPS[label]
    if label in OUTPUT_GAIN_LIMIT:
        extra = dict(extra, output_gain_limit=OUTPUT_GAIN_LIMIT[label])
    if label in Q_FILTER:
        extra = dict(extra, filter="q")
    return dict(network=network, normalisation=normalisation, value=value, shape=shape, angle_limit=angle_limit,
                start_range=start_range, activation=activation, **extra)


def radians(degrees):
    """12 degrees is the paper code's 0.2095 rad."""
    return STANDARD_ANGLE if degrees == 12 else math.radians(degrees)


def task_folder(degrees, start_range=STANDARD_START):
    name = "standard_12deg" if degrees == 12 else f"swing_{degrees:g}deg"
    return name if start_range == STANDARD_START else f"{name}_starts{start_range:g}"


def setup_path(setup):
    """<network>/<normalisation>_<value>/<shape>, e.g. phykan/fixed_0.197/4-1-1-1 or silu/no_normalisation/4-2-2-1."""
    if setup["network"] == "phykan":
        net = "phykan_q" if setup.get("filter") == "q" else "phykan"
    else:
        net = setup["activation"]
    value, kind = setup["value"], setup["normalisation"]
    if kind == "none":
        norm = "no_normalisation"
    elif kind == "fixed":
        norm = f"fixed_{value:.3g}"
    else:
        norm = f"batchnorm_from_{value:.3g}"
    if setup.get("output_gain_limit", 1.5) != 1.5:
        norm += f"_output_gain{setup['output_gain_limit']:g}"
    return Path(net) / norm / setup["shape"]


def run_file(folder, stage, rate, k):
    """File of network number k (1, 2, ...) of one stage and rate."""
    return folder / stage / f"lr{rate:.12g}" / f"net{k:04d}.npz"


def build(setup, seed):
    """The actor, started from its own seed (the network's "actor" seed, common/seeds.py)."""
    return Network(setup["network"], setup["shape"], setup["normalisation"], setup["value"],
                   seed=seed, activation=setup["activation"], output_scale=setup.get("output_scale", 1.0),
                   output_gain_limit=setup.get("output_gain_limit", 1.5), filter=setup.get("filter", ""))


def save_record(path, **arrays):
    """Write one network's file atomically (a half-written file never has the final name)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)
