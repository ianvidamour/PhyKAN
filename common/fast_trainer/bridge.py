"""Runs a training run with the compiled trainer (trainer.cpp).

Python builds the actor and critic (common/network.py, so the start is identical to plain
PyTorch), calibrates the actor on random-action states, draws all random numbers, and hands the
parameters to C++ rollout by rollout. Same random streams as common/ppo.py.
"""
import ctypes as ct
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from common.ppo import SETTINGS, make_critic, warmup_states
from common.seeds import words

NORM = {"none": 0, "fixed": 1, "batchnorm": 2}
ACTIVATION = {"silu": 0, "relu": 1}


@lru_cache(None)
def library(experiment):
    """The trainer compiled with this experiment's task (build.sh writes trainer_<experiment>.so)."""
    k = ct.CDLL(str(Path(__file__).with_name(f"trainer_{experiment}.so")))
    if sys.platform == "darwin":       # matrix products: Apple's Accelerate, or PyTorch's library on Linux
        blas = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    else:
        blas = ct.CDLL(str(Path(torch.__file__).parent / "lib" / "libtorch_cpu.so"))
    k.blas.argtypes = [ct.c_void_p]
    k.blas.restype = None
    k.blas(blas.dgemm_)
    k.parameter_count.argtypes = [ct.c_void_p]
    k.cycle.argtypes = [ct.c_void_p, ct.c_double, ct.c_void_p] + [ct.c_void_p] * 9 + [ct.c_int] * 2 + [ct.c_double] * 3 + [ct.c_void_p] * 2
    k.evaluate.argtypes = [ct.c_void_p, ct.c_double, ct.c_void_p] + [ct.c_void_p] * 3 + [ct.c_int, ct.c_int, ct.c_void_p]
    k.evaluate.restype = None
    return k


def spec(actor):
    """Integer description of the actor for the C++ trainer, and its fixed scale."""
    s = actor.spec
    sizes = [int(v) for v in s["shape"].split("-")]
    norm = NORM[s["normalisation"]]
    unit_bias = s["network"] == "mlp"
    learn_shift = int(norm == 2 or (norm == 1 and unit_bias))
    ints = [0 if s["network"] == "phykan" else 1, len(sizes) - 2, s["filters"], norm, learn_shift,
            int(unit_bias and norm == 0), int(s["network"] == "phykan" and s["output_bias"]),
            ACTIVATION[s["activation"]], *sizes]
    scale = float(s["value"]) if norm == 1 else 0.0
    return np.array(ints, dtype=np.int32), scale


def pack(actor, log_std, critic):
    params = [*actor.parameters(), log_std, *critic.parameters()]
    return torch.cat([p.detach().flatten() for p in params]).numpy().copy()


def evaluate(actor, task, weights, stats, tests, max_steps, experiment="cartpole"):
    """Test episode lengths of a stored controller (actor parameters `weights`, stored statistics `stats`)
    from the starting states `tests`, each at most max_steps long. `actor` gives only the shape."""
    k = library(experiment)
    ints, scale = spec(actor)
    w = np.ascontiguousarray(weights, dtype="d")
    st = np.ascontiguousarray(stats, dtype="d")
    tests = np.ascontiguousarray(tests, dtype="d")
    params = np.array(task.params, dtype="d")
    out = np.empty(len(tests), dtype=np.int32)
    k.evaluate(ints.ctypes.data, scale, params.ctypes.data, w.ctypes.data, st.ctypes.data if actor.normalised else None,
               tests.ctypes.data, len(tests), int(max_steps), out.ctypes.data)
    return out


def train(actor, task, lr, seeds, steps, tests=None, test_steps=None, experiment="cartpole"):
    """Train `actor` on `task` with the compiled trainer for `steps` steps, then test the controller once.
    seeds: {stream: seed} of this network (common/seeds.py).
    tests: starting states of the test (default: none).
    test_steps: length cap of a test episode (default: the task's, as in training).
    Returns the run's record; each array has one entry per test point (here one, at the end)."""
    test_steps = task.max_steps if test_steps is None else test_steps
    cfg = SETTINGS
    checkpoints = [steps]
    k = library(experiment)
    ints, scale = spec(actor)
    P = actor.parameter_count()
    assert k.parameter_count(ints.ctypes.data) == P
    critic = make_critic(seeds["critic"], task.inputs)
    if actor.normalised:
        actor.calibrate(warmup_states(task, seeds["warmup"], cfg["warmup"]))
    w = pack(actor, torch.tensor(math.log(cfg["initial_std"]), dtype=torch.float64), critic)
    m, v = np.zeros_like(w), np.zeros_like(w)
    stats = actor.statistics().copy()
    params = np.array(task.params, dtype="d")
    noise_rng = torch.Generator().manual_seed(seeds["noise"])
    shuffle = torch.Generator().manual_seed(seeds["minibatch"])
    r = getattr(task, "start_range", .05)     # training episode starts, uniform in [-r, r]
    starts = np.random.RandomState(words(seeds["starts"])).uniform(-r, r, (checkpoints[-1] + 1, 4))
    tests = np.zeros((0, 4)) if tests is None else np.ascontiguousarray(tests, dtype="d")
    state = starts[0].copy()
    counters = np.zeros(3, dtype=np.int32)
    count = np.zeros(1)
    lengths = np.empty(cfg["rollout"], dtype=np.int32)
    stats_ptr = stats.ctypes.data if actor.normalised else None
    done = 0
    record = dict(steps=np.array(checkpoints), lengths=[], weights=[], stats=[], episodes=[], log_sigma=[])
    for goal in checkpoints:
        while done < goal:
            n = min(cfg["rollout"], goal - done)
            noise = torch.randn(n, generator=noise_rng, dtype=torch.float64).numpy()
            order = torch.stack([torch.randperm(n, generator=shuffle) for _ in range(cfg["epochs"])]).numpy().astype(np.int32)
            status = k.cycle(ints.ctypes.data, scale, params.ctypes.data, w.ctypes.data, m.ctypes.data,
                             v.ctypes.data, stats_ptr, state.ctypes.data, counters.ctypes.data,
                             starts.ctypes.data, noise.ctypes.data, order.ctypes.data, n, cfg["epochs"],
                             lr, cfg["critic_lr"], cfg["min_log_std"], count.ctypes.data, lengths.ctypes.data)
            if status:
                raise RuntimeError(f"trainer stopped with code {status} at step {done}")
            done += n
            record["episodes"].extend(lengths[:int(count[0])].tolist())
            record["log_sigma"].append(w[P])
        scores = np.empty(len(tests), dtype=np.int32)
        k.evaluate(ints.ctypes.data, scale, params.ctypes.data, w.ctypes.data, stats_ptr,
                   tests.ctypes.data, len(tests), int(test_steps), scores.ctypes.data)
        record["lengths"].append(scores)
        record["weights"].append(w[:P].copy())
        record["stats"].append(stats.copy())
    record = {key: np.asarray(val) for key, val in record.items()}
    record["full"] = w           # actor, log sigma and critic at the end (used by the checks)
    return record
