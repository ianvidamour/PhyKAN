"""Drift control: plain PyTorch trainer against itself, one start weight nudged by 1e-14. Same arguments as growth.py.

    python cartpole/checks/drift/control.py phykan fixed 0.19708112541485245 4-1-1-1 0.003 1024,10240,50000
"""
import sys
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
    a = su.build(setup, s["actor"]); ra = ppo.train(a, task, rate, s, n)
    b = su.build(setup, s["actor"])
    with torch.no_grad():
        p = next(b.parameters()); p.view(-1)[0] += 1e-14 * max(1.0, abs(float(p.view(-1)[0])))
    rb_ = ppo.train(b, task, rate, s, n)
    err = abs(bridge.pack(a, ra["log_std"], ra["critic"]) - bridge.pack(b, rb_["log_std"], rb_["critic"])).max()
    print(f"{n:6d} steps: Python vs nudged Python, parameter difference {err:.1e}", flush=True)
