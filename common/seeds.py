"""Every seed of the experiment, from one root number, with numpy's SeedSequence (the method numpy recommends).

ROOT was drawn once at random with np.random.SeedSequence().entropy and is never changed.

Each thing that needs randomness has an address, a short tuple of whole numbers saying where it sits:
    a network:        (NETWORK, repeat, budget index, stage, rate index, network number)
                      stage 0 = picking the rate, stage 1 = final networks (rate index 0: the final networks
                      do not depend on the chosen rate, so every setup's network k shares its seeds)
    the test starts:  (TEST_STARTS, repeat)
SeedSequence(ROOT, spawn_key=address) mixes the root and the address (multiplications and bit folds,
designed so that any change in either gives unrelated output) and hands out the seeds. The same address
always gives the same seeds; a different address, or another repeat, gives unrelated ones.

Seeds have 64 bits: with tens of thousands of seeds, 32-bit seeds would repeat by chance (about even odds
for 70,000), 64-bit ones practically never. PyTorch takes a 64-bit seed directly; numpy's RandomState takes
it as two 32-bit words (words()).

A network needs six seeds, one per random stream (STREAMS). Setups share addresses: PhyKAN and SiLU
network k of the same repeat, budget and stage train from the same starts and noise (paired comparisons).
"""
import numpy as np

ROOT = 48850747171690900142348779888597910173

NETWORK, TEST_STARTS, NEW_TEST_STARTS = 0, 1, 2      # first entry of an address: what it belongs to

# Protocol 2: the validation set and the test set come from their own master number, independent of ROOT,
# drawn once at random like ROOT; changing it gives other sets with the same training. Label 3 is the validation
# set, 4 the test set (0-2 were trial sets while the protocol was designed).
# Each repeat has its own two sets (26 December 2026), address (label, repeat, attempt); before, all repeats
# shared one validation and one test set, address (label, attempt), kept to reproduce those results. Attempt
# 0, 1, ... until the set shares no start with any other set (cartpole/run_budget.py, evaluation_sets()).
TEST_MASTER = 9214699303945020706432653282207653980
SET_LABELS = {"validation": 3, "test": 4}
STREAMS = ("starts", "actor", "critic", "noise", "minibatch", "warmup")


def network_seeds(address, root=ROOT):
    """{stream: seed} of the network at this address."""
    assert address[0] == NETWORK and len(address) == 6
    values = np.random.SeedSequence(root, spawn_key=address).generate_state(len(STREAMS), dtype=np.uint64)
    return dict(zip(STREAMS, map(int, values)))


def single_seed(address, root=ROOT):
    """One seed, for something that is not a network (the test starts)."""
    assert address[0] != NETWORK
    return int(np.random.SeedSequence(root, spawn_key=address).generate_state(1, dtype=np.uint64)[0])


def set_seed(kind, repeat, attempt, master=TEST_MASTER):
    """Seed of repeat `repeat`'s validation or test set (protocol 2), at the given attempt."""
    key = (SET_LABELS[kind], repeat, attempt)
    return int(np.random.SeedSequence(master, spawn_key=key).generate_state(1, dtype=np.uint64)[0])


def shared_set_seed(kind, attempt, master=TEST_MASTER):
    """Seed of the validation or test set shared by every repeat (protocol 2 before 26 December 2026)."""
    return int(np.random.SeedSequence(master, spawn_key=(SET_LABELS[kind], attempt)).generate_state(1, dtype=np.uint64)[0])


def words(seed):
    """A 64-bit seed as the two 32-bit words numpy's RandomState takes."""
    return np.array([seed & 0xFFFFFFFF, seed >> 32], dtype=np.uint32)
