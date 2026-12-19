"""Drift: over long training, where do the compiled and the plain PyTorch trainer part? Parameter difference
after n steps, same start. Compare with control.py (plain PyTorch against itself, one weight nudged by 1e-14).

    python cartpole/checks/drift/growth.py phykan fixed 0.19708112541485245 4-1-1-1 0.003 1024,10240,50000
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from cartpole import setups as su
from common import seeds
from common.fast_trainer import bridge
from common import ppo
from cartpole.cartpole import Task
torch.set_num_threads(1)
net, norm, value, shape, rate, s = sys.argv[1], sys.argv[2], (None if sys.argv[3] == "-" else float(sys.argv[3])), sys.argv[4], float(sys.argv[5]), seeds.network_seeds((seeds.NETWORK, 0, 0, 0, 0, 77))
setup = dict(network=net, normalisation=norm, value=value, shape=shape, angle_limit=12.0, activation="silu", backend="fast")
task = Task(su.radians(12.0))
for n in [int(x) for x in sys.argv[6].split(",")]:
    f = bridge.train(su.build(setup, s["actor"]), task, rate, s, n)
    a = su.build(setup, s["actor"]); r = ppo.train(a, task, rate, s, n)
    err = abs(f["full"] - bridge.pack(a, r["log_std"], r["critic"])).max()
    e1, e2 = np.array(r["episode_length"]), np.array(f["episodes"]); m = min(len(e1), len(e2))
    first = next((i for i in range(m) if e1[i] != e2[i]), None)
    print(f"{n:6d} steps: parameter difference {err:.1e}; episodes {len(e1)} vs {len(e2)}, first different episode {first}", flush=True)
