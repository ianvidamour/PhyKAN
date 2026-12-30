"""Every seed of the study, from one master number.

MASTER was drawn once at random and never changes. Everything that needs randomness has an address: a few whole numbers
that say what it is and where it belongs. The same address always gives the same seed, and a different address gives an
unrelated one (numpy's SeedSequence).

    the function, its points, its split     (inputs, smoothness, number of the function): the same for all networks
    the starting weights                    the same, and the network and the number of the start
"""
import numpy as np

MASTER = 35335550460751601875188862684579573158

# First number of every address: what the seed is for. Networks that choose ("tuning") and networks that are tested
# ("final") never share one.
STREAMS = {"function": 1, "points": 2, "test points": 3, "split": 4, "tuning": 5, "final": 6}


def seed(stream, *address):
    return int(np.random.SeedSequence((MASTER, STREAMS[stream], *address)).generate_state(1)[0])
