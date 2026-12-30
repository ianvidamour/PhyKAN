"""The untrained controller of the PhyKAN with 19 parameters and the SiLU and ReLU MLPs, with the usual start and with
protocol 2's smaller start (output layer at OUTPUT_SCALE = 0.01 times its usual start).

    python cartpole/checks/start_policy.py

Each actor is rebuilt as training starts it: from its seed, normalised actors calibrated on their own
random-action warm-up states (common/ppo.py, start()); the seeds are those of the final networks of six
repeats at 100k (6 x 450 per setup). On its warm-up states we measure the action mean mu(s):
  mean    the average of mu(s) over the states: the controller's preferred direction;
  spread  the standard deviation of mu(s) over the states: how much the action depends on the state.
Reported over the actors: the medians; the preferred direction as the probability that the first action
has the sign of the mean, Phi(|mean| / sigma) with sigma = 0.6 (the starting sigma; 50% = no preference);
and the share of the action's variance that comes from the state, spread^2 / (spread^2 + sigma^2).
Andrychowicz et al. (ICLR 2021) recommend a start with mean near zero and little dependence on the state.
Writes results/analysis/start_policy.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cartpole import setups as su                       # noqa: E402
from cartpole import method                             # noqa: E402
from cartpole.cartpole import Task, STANDARD_START      # noqa: E402
from common import ppo, seeds                           # noqa: E402
from common.selection import OUTPUT_SCALE               # noqa: E402

BUDGET, REPEATS, NETWORKS = 100_000, range(1, 7), range(1, 451)
SETUPS = ["PhyKAN fixed 19", "SiLU none 19", "SiLU fixed 19", "SiLU BN 23",
          "ReLU none 19", "ReLU fixed 19", "ReLU BN 23"]


def measure(label, scale):
    setup = su.make_setup(label, output_scale=scale)
    task = Task(su.radians(12.0), STANDARD_START)
    rows = []
    for repeat in REPEATS:
        for k in NETWORKS:
            s = seeds.network_seeds(method.address(repeat, BUDGET, "test", None, k))
            actor = su.build(setup, s["actor"])
            x = ppo.warmup_states(task, s["warmup"], ppo.SETTINGS["warmup"])
            if actor.normalised:
                actor.calibrate(x)
            with torch.no_grad():
                y = actor(x).numpy()
            rows.append((float(y.mean()), float(y.std())))
    return np.array(rows)


def main():
    torch.set_num_threads(1)
    sigma = ppo.SETTINGS["initial_std"]
    out = {}
    print(f"{'setup':14s} {'start':>7s}  median |mean|  median spread  preferred direction  state share of variance")
    for label in SETUPS:
        out[label] = {}
        for scale in (1.0, OUTPUT_SCALE):
            a = measure(label, scale)
            m, sp = float(np.median(abs(a[:, 0]))), float(np.median(a[:, 1]))
            pref = 0.5 * (1 + math.erf(m / sigma / math.sqrt(2)))
            share = sp ** 2 / (sp ** 2 + sigma ** 2)
            out[label][str(scale)] = dict(median_abs_mean=m, median_spread=sp, preferred_direction=pref,
                                          state_share=share, actors=len(a))
            print(f"{label:14s} {'usual' if scale == 1.0 else 'x' + format(scale, 'g'):>7s}  {m:13.4f}  {sp:13.4f}"
                  f"  {100 * pref:18.1f}%  {100 * share:22.2f}%", flush=True)
    su.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (su.ANALYSIS_DIR / "start_policy.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
