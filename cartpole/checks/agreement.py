"""Check that the compiled trainer does exactly what the plain PyTorch code does.

For each critic width (64, 16, 8) and setup: one training of 1024 steps (one rollout, ten PPO passes) and
one of 848 steps (a rollout shorter than the minibatch grid), once with common/ppo.py and once with the C++
trainer, from the same start. Pass: every parameter (actor, log sigma, critic) and stored statistic agree
to 1e-10, and the episodes are identical. (Rounding differences of up to 2e-11 occur in the larger shapes after
one rollout; the tolerance was 1e-12 until 29 December 2026.)

    python cartpole/checks/agreement.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import ppo, seeds                 # noqa: E402
from common.constants import GAMMA            # noqa: E402
from common.fast_trainer import bridge        # noqa: E402
from common.network import Network            # noqa: E402
from cartpole import setups as su             # noqa: E402
from cartpole.cartpole import Task            # noqa: E402

SETUPS = [("phykan", "fixed", GAMMA, "4-1-1-1"), ("mlp", "fixed", 2 * GAMMA, "4-2-2-1"),
          ("mlp", "fixed", 1.0, "4-2-2-1"), ("phykan", "batchnorm", GAMMA, "4-1-1-1"),
          ("phykan", "batchnorm", 1.0, "4-1-1-1"), ("mlp", "batchnorm", 1.0, "4-2-2-1"),
          ("phykan", "none", None, "4-1-1-1"), ("mlp", "none", None, "4-2-2-1"),
          # other shapes, to check the general code
          ("phykan", "fixed", GAMMA, "4-3-3-3-1"), ("mlp", "batchnorm", 1.0, "4-5-4-1"),
          ("phykan", "none", None, "4-2-1"),
          # the Q filter (fifth entry "q")
          ("phykan", "fixed", GAMMA, "4-1-1-1", "q"), ("phykan", "batchnorm", GAMMA, "4-1-1-1", "q"),
          ("phykan", "none", None, "4-1-1-1", "q"), ("phykan", "fixed", GAMMA, "4-3-3-3-1", "q"),
          # a wider output gain limit (sixth entry): the small networks
          ("phykan", "fixed", GAMMA, "4-1-1", "", 8.0), ("phykan", "fixed", GAMMA, "4-1-1", "q", 8.0),
          # no hidden layer: with the fixed rule the output sum is centred; without, the plain network
          ("phykan", "fixed", GAMMA, "4-1", "", 32.0), ("phykan", "fixed", GAMMA, "4-1", "q", 8.0),
          ("phykan", "none", None, "4-1", "", 32.0),
          # another activation (seventh entry, "silu" if not given): the sigmoid MLP
          ("mlp", "fixed", 2 * GAMMA, "4-2-2-1", "", 1.5, "sigmoid"),
          ("mlp", "none", None, "4-2-2-1", "", 1.5, "sigmoid"), ("mlp", "none", None, "4-2-1", "", 1.5, "sigmoid"),
          # only the mean subtracted
          ("phykan", "centre", None, "4-1-1-1"), ("phykan", "centre", None, "4-1-1-1", "q"),
          ("phykan", "centre", None, "4-1-1", "", 8.0), ("phykan", "centre", None, "4-1-1", "q", 8.0),
          ("mlp", "centre", None, "4-2-2-1"), ("mlp", "centre", None, "4-2-2-1", "", 1.5, "relu"),
          ("mlp", "centre", None, "4-2-2-1", "", 1.5, "sigmoid"), ("mlp", "centre", None, "4-2-1"),
          ("mlp", "centre", None, "4-2-1", "", 1.5, "sigmoid"), ("phykan", "centre", None, "4-3-3-3-1")]


def main(rate=0.003):
    torch.set_num_threads(1)
    s = seeds.network_seeds((seeds.NETWORK, 0, 0, 0, 0, 42))   # repeat 0: no experiment uses it
    task, ok = Task(), True
    for label in su.NETWORKS:                                  # the number in each name is its number of parameters
        assert label.endswith(f" {su.build(su.make_setup(label), 0).parameter_count()}"), label
    for width, (net, norm, value, shape, *extra) in ((w, x) for w in (64, 16, 8) for x in SETUPS):
        kind = extra[0] if extra else ""
        limit = extra[1] if len(extra) > 1 else 1.5
        activation = extra[2] if len(extra) > 2 else "silu"
        name = net + ("_q" if kind else "") + ("" if activation == "silu" else "_" + activation)
        for steps in (1024, 848):
            a = Network(net, shape, norm, value, seed=s["actor"], filter=kind, output_gain_limit=limit,
                        activation=activation)
            r = ppo.train(a, task, rate, s, steps, critic_width=width)
            b = Network(net, shape, norm, value, seed=s["actor"], filter=kind, output_gain_limit=limit,
                        activation=activation)
            f = bridge.train(b, task, rate, s, steps, critic_width=width)
            err = abs(f["full"] - bridge.pack(a, r["log_std"], r["critic"])).max()
            serr = abs(f["stats"][-1] - a.statistics()).max() if a.normalised else 0.0
            same = np.array_equal(r["episode_length"], f["episodes"])
            good = err < 1e-10 and serr < 1e-10 and same
            ok &= good
            print(f"critic {width:2d}  {name:12}{norm:10}{shape:10}{steps:5} steps  parameters {err:.0e}  "
                  f"statistics {serr:.0e}  episodes {'identical' if same else 'DIFFER'}  {'pass' if good else 'FAIL'}",
                  flush=True)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
