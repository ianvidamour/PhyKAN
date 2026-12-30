"""The networks of the CartPole study: one table, the folder of each network's results, and building a network.

A name says the unit, the normalisation and the number of parameters. The number of parameters is what makes two
networks comparable; the results are arranged by it.
"""
import math
import os
from pathlib import Path

import numpy as np

from cartpole.cartpole import STANDARD_ANGLE, STANDARD_START
from common.constants import GAMMA
from common.network import Network
from common.ppo import SETTINGS as PPO
from common.selection import FINAL_TEST_STEPS, OUTPUT_SCALE, PICK_TEST_STEPS

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
NETWORKS_DIR = RESULTS / "networks"          # every rate choice (choice.json) and every trained network (.npz)
ANALYSIS_DIR = RESULTS / "analysis"          # the outputs of the checks (cartpole/checks/start_policy.py)

# name: (unit, normalisation, scale, shape, output gain limit)
#   unit           phykan (corner filter), phykan_q (Q filter), or an MLP with the activation silu, relu or sigmoid
#   normalisation  none, fixed (mean subtracted, scale fixed), batchnorm (scale learned), centre (mean only)
#   scale          of the normalisation; None where there is none
#   gain limit     of a PhyKAN's output edges; its other edges have 1.5. None for an MLP
NETWORKS = {
    # 13 parameters. A PhyKAN with no hidden layer: the mean of its output sum is subtracted, the scale is not used
    # (common/CENTRING.md). Each output edge alone must give the slope the task needs at the upright state, up to
    # about 20; one edge gives at most 0.66 per unit gain with the corner filter and 13 with the Q filter.
    "PhyKAN fixed 13": ("phykan", "fixed", GAMMA, "4-1", 32.0),
    "PhyKAN Q fixed 13": ("phykan_q", "fixed", GAMMA, "4-1", 8.0),
    "SiLU none 13": ("silu", "none", None, "4-2-1", None),
    "SiLU fixed 13": ("silu", "fixed", 1.0, "4-2-1", None),
    "SiLU mean only 13": ("silu", "centre", None, "4-2-1", None),
    "Sigmoid none 13": ("sigmoid", "none", None, "4-2-1", None),
    "Sigmoid mean only 13": ("sigmoid", "centre", None, "4-2-1", None),
    # 15 and 16 parameters. With a limit of 1.5 the PhyKAN's output gain stops at the limit and it does not learn.
    "SiLU BN 15": ("silu", "batchnorm", 1.0, "4-2-1", None),
    "PhyKAN fixed 16": ("phykan", "fixed", GAMMA, "4-1-1", 8.0),
    "PhyKAN Q fixed 16": ("phykan_q", "fixed", GAMMA, "4-1-1", 8.0),
    "PhyKAN mean only 16": ("phykan", "centre", None, "4-1-1", 8.0),
    "PhyKAN Q mean only 16": ("phykan_q", "centre", None, "4-1-1", 8.0),
    # 19 parameters
    "PhyKAN fixed 19": ("phykan", "fixed", GAMMA, "4-1-1-1", 1.5),
    "PhyKAN Q fixed 19": ("phykan_q", "fixed", GAMMA, "4-1-1-1", 1.5),
    "PhyKAN mean only 19": ("phykan", "centre", None, "4-1-1-1", 1.5),
    "PhyKAN Q mean only 19": ("phykan_q", "centre", None, "4-1-1-1", 1.5),
    "SiLU none 19": ("silu", "none", None, "4-2-2-1", None),
    "SiLU fixed 19": ("silu", "fixed", 1.0, "4-2-2-1", None),
    "SiLU mean only 19": ("silu", "centre", None, "4-2-2-1", None),
    "ReLU none 19": ("relu", "none", None, "4-2-2-1", None),
    "ReLU fixed 19": ("relu", "fixed", 1.0, "4-2-2-1", None),
    "ReLU mean only 19": ("relu", "centre", None, "4-2-2-1", None),
    "Sigmoid none 19": ("sigmoid", "none", None, "4-2-2-1", None),
    "Sigmoid fixed 19": ("sigmoid", "fixed", 2 * GAMMA, "4-2-2-1", None),
    "Sigmoid mean only 19": ("sigmoid", "centre", None, "4-2-2-1", None),
    # 23 parameters
    "SiLU BN 23": ("silu", "batchnorm", 1.0, "4-2-2-1", None),
    "ReLU BN 23": ("relu", "batchnorm", 1.0, "4-2-2-1", None),
}
FOLDER_WORD = {"none": "none", "fixed": "fixed", "batchnorm": "batchnorm", "centre": "mean_only"}


def find(texts):
    """The names of the table that contain one of the texts, e.g. ["mean only"] or ["Sigmoid none 13"]."""
    return [name for name in NETWORKS if any(text in name for text in texts)]


def make_setup(name, critic_width=PPO["critic_width"], output_scale=OUTPUT_SCALE):
    """Everything that defines how a network is built, trained and tested; stored with every result.
    critic_width: of the PPO critic's two hidden layers."""
    unit, normalisation, scale, shape, gain_limit = NETWORKS[name]
    phykan = unit in ("phykan", "phykan_q")
    setup = dict(network="phykan" if phykan else "mlp", normalisation=normalisation, value=scale, shape=shape,
                 angle_limit=12.0, start_range=STANDARD_START, activation="silu" if phykan else unit,
                 critic_width=critic_width, pick_test_steps=PICK_TEST_STEPS, final_test_steps=FINAL_TEST_STEPS,
                 backend="fast", output_scale=output_scale)
    if phykan and gain_limit != 1.5:
        setup["output_gain_limit"] = gain_limit
    if unit == "phykan_q":
        setup["filter"] = "q"
    return setup


def radians(degrees):
    """12 degrees is the paper code's 0.2095 rad."""
    return STANDARD_ANGLE if degrees == 12 else math.radians(degrees)


def network_folder(name):
    """parameters_<count>/<unit>_<normalisation>_<shape>, e.g. parameters_19/phykan_fixed_4-1-1-1."""
    unit, normalisation, _, shape, _ = NETWORKS[name]
    count = name.split()[-1]                 # checks/agreement.py checks it against the network itself
    return Path(f"parameters_{count}") / f"{unit}_{FOLDER_WORD[normalisation]}_{shape}"


def folder(name, critic_width, repeat, budget):
    """The results of one network, critic, repeat and training budget."""
    return NETWORKS_DIR / network_folder(name) / f"critic_{critic_width}" / f"repeat_{repeat}" / f"budget_{budget}"


def run_file(where, stage, rate, k):
    """File of network number k (1, 2, ...) of one stage and rate."""
    return where / stage / f"lr{rate:.12g}" / f"net{k:04d}.npz"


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
