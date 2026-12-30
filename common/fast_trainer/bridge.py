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

from common.ppo import SETTINGS, start
from common.seeds import words

NORM = {"none": 0, "fixed": 1, "batchnorm": 2, "centre": 3}
ACTIVATION = {"silu": 0, "relu": 1, "sigmoid": 2}
POINTER, INT, DOUBLE = ct.c_void_p, ct.c_int, ct.c_double


@lru_cache(None)
def library(experiment, critic_width=SETTINGS["critic_width"]):
    """The trainer compiled with this experiment's task and critic width (build.sh writes
    trainer_<experiment>_critic<width>.so)."""
    k = ct.CDLL(str(Path(__file__).with_name(f"trainer_{experiment}_critic{critic_width}.so")))
    if sys.platform == "darwin":       # matrix products: Apple's Accelerate, or PyTorch's library on Linux
        blas = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    else:
        blas = ct.CDLL(str(Path(torch.__file__).parent / "lib" / "libtorch_cpu.so"))
    # The argument types of each C++ function, in the order of trainer.cpp.
    k.blas.argtypes = [POINTER]
    k.blas.restype = None
    k.blas(blas.dgemm_)
    k.parameter_count.argtypes = [POINTER]
    k.critic_parameters.argtypes = []
    k.cycle.argtypes = [POINTER, DOUBLE, POINTER,           # spec, scale, task_params
                        POINTER, POINTER, POINTER,          # w, m, v
                        POINTER, POINTER, POINTER,          # stats, state, counters
                        POINTER, POINTER, POINTER,          # starts, noise, order
                        INT, INT,                           # n, epochs
                        DOUBLE, DOUBLE, DOUBLE,             # actor rate, critic rate, min log sigma
                        POINTER, POINTER]                   # episodes_done, lengths
    k.evaluate.argtypes = [POINTER, DOUBLE, POINTER,        # spec, scale, task_params
                           POINTER, POINTER, POINTER,       # weights, stats, starts
                           INT, INT, POINTER]               # n, max_steps, lengths
    k.evaluate.restype = None
    return k


def spec(actor):
    """Integer description of the actor for the C++ trainer, and its fixed scale."""
    s = actor.spec
    phykan = s["network"] == "phykan"
    sizes = [int(v) for v in s["shape"].split("-")]
    norm = NORM[s["normalisation"]]
    # The shift beta is learned with batch norm, and with the fixed scale or the mean only when the hidden units
    # have a bias (an MLP), because subtracting mu cancels that bias (common/normalisation.py).
    learn_shift = norm == 2 or (norm in (1, 3) and not phykan)
    hidden_bias = not phykan and norm == 0
    output_bias = phykan and s["output_bias"]
    ints = [0 if phykan else 1,                 # spec[0] network
            len(sizes) - 2,                     # spec[1] number of hidden layers
            s["filters"],                       # spec[2] PhyKAN filters per edge
            norm,                               # spec[3] normalisation
            int(learn_shift),                   # spec[4]
            int(hidden_bias),                   # spec[5]
            int(output_bias),                   # spec[6]
            ACTIVATION[s["activation"]],        # spec[7]
            round(1000 * s.get("output_gain_limit", 1.5)),   # spec[8] output edges' gain limit, thousandths
            int(s.get("filter", "") == "q")]    # spec[9] PhyKAN filter: 0 corner, 1 Q
    ints += sizes                               # spec[10 ...] layer sizes
    if norm == 1:
        scale = float(s["value"])
    elif norm == 3:
        scale = 1.0                             # the mean only: no scale
    else:
        scale = 0.0
    return np.array(ints, dtype=np.int32), scale


def pack(actor, log_std, critic):
    """Actor parameters, log sigma and critic parameters, one after the other in one flat array."""
    pieces = []
    for p in [*actor.parameters(), log_std, *critic.parameters()]:
        pieces.append(p.detach().flatten())
    return torch.cat(pieces).numpy().copy()


def evaluate(actor, task, weights, stats, tests, max_steps, experiment="cartpole"):
    """Test episodes of a stored controller (actor parameters `weights`, stored statistics `stats`) from the
    starting states `tests`, each at most max_steps long: max_steps where the pole stayed up, minus the action
    on which it fell otherwise. `actor` gives only the shape."""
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


def train(actor, task, lr, seeds, steps, tests=None, test_steps=None, experiment="cartpole",
          critic_width=SETTINGS["critic_width"]):
    """Train `actor` on `task` with the compiled trainer for `steps` steps, then test the controller once.
    seeds: {stream: seed} of this network (common/seeds.py).
    tests: starting states of the test (default: none).
    test_steps: length cap of a test episode (default: the task's, as in training).
    critic_width: width of the critic's two hidden layers (the trainer compiled for it is used).
    Returns the run's record. The test arrays (steps, lengths, weights, stats) have one row, for the
    single test at the end; the stored files keep that layout."""
    if test_steps is None:
        test_steps = task.max_steps
    if tests is None:
        tests = np.zeros((0, 4))
    tests = np.ascontiguousarray(tests, dtype="d")
    cfg = SETTINGS
    k = library(experiment, critic_width)
    ints, scale = spec(actor)
    P = actor.parameter_count()
    assert k.parameter_count(ints.ctypes.data) == P
    critic, noise_rng, batch_rng = start(actor, task, seeds, critic_width)
    w = pack(actor, torch.tensor(math.log(cfg["initial_std"]), dtype=torch.float64), critic)
    assert len(w) == P + 1 + k.critic_parameters()      # actor, log sigma, critic
    m, v = np.zeros_like(w), np.zeros_like(w)           # Adam's moments
    stats = actor.statistics().copy()
    if actor.normalised:
        stats_ptr = stats.ctypes.data
    else:
        stats_ptr = None
    params = np.array(task.params, dtype="d")
    # Starting states of the training episodes, uniform in [-r, r]. There can be no more episodes than
    # steps, so steps + 1 starts are always enough.
    r = task.start_range
    starts = np.random.RandomState(words(seeds["starts"])).uniform(-r, r, (steps + 1, 4))
    state = starts[0].copy()
    counters = np.zeros(3, dtype=np.int32)     # steps in the current episode, starts used, Adam step
    count = np.zeros(1)                        # episodes finished in the last rollout
    lengths = np.empty(cfg["rollout"], dtype=np.int32)
    episodes, log_sigma = [], []
    done = 0
    while done < steps:
        n = min(cfg["rollout"], steps - done)
        noise = torch.randn(n, generator=noise_rng, dtype=torch.float64).numpy()
        # one random order of the rollout for each of the passes, as common/ppo.py draws them
        order = np.empty((cfg["epochs"], n), dtype=np.int32)
        for e in range(cfg["epochs"]):
            order[e] = torch.randperm(n, generator=batch_rng).numpy()
        status = k.cycle(ints.ctypes.data, scale, params.ctypes.data, w.ctypes.data, m.ctypes.data,
                         v.ctypes.data, stats_ptr, state.ctypes.data, counters.ctypes.data,
                         starts.ctypes.data, noise.ctypes.data, order.ctypes.data, n, cfg["epochs"],
                         lr, cfg["critic_lr"], cfg["min_log_std"], count.ctypes.data, lengths.ctypes.data)
        if status:
            raise RuntimeError(f"trainer stopped with code {status} at step {done}")
        done += n
        episodes.extend(lengths[:int(count[0])].tolist())
        log_sigma.append(w[P])
    scores = np.empty(len(tests), dtype=np.int32)
    k.evaluate(ints.ctypes.data, scale, params.ctypes.data, w.ctypes.data, stats_ptr,
               tests.ctypes.data, len(tests), int(test_steps), scores.ctypes.data)
    return dict(steps=np.array([steps]), lengths=np.array([scores]), weights=np.array([w[:P]]),
                stats=np.array([stats]), episodes=np.array(episodes), log_sigma=np.array(log_sigma),
                full=w)        # full: actor, log sigma and critic at the end (used by the checks)
