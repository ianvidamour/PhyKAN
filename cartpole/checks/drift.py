"""Drift: how far rounding differences grow over a long training. Choose the network below and press Run, or

    python cartpole/checks/drift.py

One network is trained three times from the same start and with the same random numbers:
  Python     the plain PyTorch trainer (common/ppo.py);
  compiled   the C++ trainer (common/fast_trainer);
  nudged     the plain PyTorch trainer again, with one starting weight changed by about 1e-14, the size of a rounding
             error.
Two trainings that differ only by rounding move apart slowly. The compiled trainer is right if it moves away from
Python about as much as the nudged training does.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cartpole import setups as su             # noqa: E402
from cartpole.cartpole import Task            # noqa: E402
from common import ppo, seeds                 # noqa: E402
from common.fast_trainer import bridge        # noqa: E402

NETWORK = "PhyKAN fixed 19"                   # a name of the table in cartpole/setups.py
RATE = 0.003
STEPS = [1024, 10_240, 50_000]                # the lengths of training compared
NUDGE = 1e-14


def train_python(setup, task, network_seeds, steps, nudge=0.0):
    """All trained parameters (actor, log sigma, critic) and the episode lengths, with the plain PyTorch trainer."""
    actor = su.build(setup, network_seeds["actor"])
    with torch.no_grad():
        weights = next(actor.parameters()).view(-1)
        weights[0] += nudge * max(1.0, abs(float(weights[0])))
    record = ppo.train(actor, task, RATE, network_seeds, steps, critic_width=setup["critic_width"])
    return bridge.pack(actor, record["log_std"], record["critic"]), record["episode_length"]


def train_compiled(setup, task, network_seeds, steps):
    """The same with the compiled trainer."""
    actor = su.build(setup, network_seeds["actor"])
    record = bridge.train(actor, task, RATE, network_seeds, steps, critic_width=setup["critic_width"])
    return record["full"], record["episodes"]


def first_different(episodes, others):
    """The number of the first episode with another length, or "none"."""
    for number, (length, other) in enumerate(zip(episodes, others), start=1):
        if length != other:
            return number
    return "none"


def main():
    torch.set_num_threads(1)
    setup = su.make_setup(NETWORK)
    task = Task(su.radians(setup["angle_limit"]), setup["start_range"])
    network_seeds = seeds.network_seeds((seeds.NETWORK, 0, 0, 0, 0, 77))      # repeat 0: no experiment uses it
    print(f"{NETWORK}, rate {RATE}: largest difference of any parameter from Python")
    for steps in STEPS:
        python, python_episodes = train_python(setup, task, network_seeds, steps)
        compiled, compiled_episodes = train_compiled(setup, task, network_seeds, steps)
        nudged, nudged_episodes = train_python(setup, task, network_seeds, steps, nudge=NUDGE)
        for name, parameters, episodes in [("compiled", compiled, compiled_episodes),
                                           ("nudged", nudged, nudged_episodes)]:
            difference = np.abs(parameters - python).max()
            print(f"{steps:6d} steps  {name:9s} {difference:.1e}   first different episode: "
                  f"{first_different(python_episodes, episodes)}", flush=True)


if __name__ == "__main__":
    main()
