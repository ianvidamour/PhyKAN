"""The architectures: 18, of six kinds, and their widths at each size.

Every kind is built with 1, 2 and 3 hidden layers. The hidden layers of a network have the same width, or widths that
differ by one, chosen so that the number of parameters is as near as possible to the size asked for. It is always within
5% of it.
"""
from itertools import product

from robot_arm.networks import WORDS, Model, parameters_of

LAYERS = (1, 2, 3)                              # hidden layers
CHOOSING_SIZE = 2_000                           # parameters: the architectures are chosen at this size
SIZES = (500, 2_000, 5_000, 10_000)             # the kept ones are measured at these
TOLERANCE = 0.05


def widths(family, layers, size):
    """The nodes of each hidden layer. Among equally near choices, the wider layers come first."""
    best = None
    narrow = 1
    while parameters_of(family, (narrow,) * layers) <= size * (1 + TOLERANCE):
        for hidden in product((narrow + 1, narrow), repeat=layers):
            distance = abs(parameters_of(family, hidden) - size)
            if best is None or distance < best[0]:
                best = distance, hidden
        narrow += 1
    distance, hidden = best
    assert distance <= TOLERANCE * size, f"{family}, {layers} layers: no network of {size} parameters"
    return hidden


def models(size):
    """All architectures at one size."""
    found = []
    for family, version in WORDS:
        for layers in LAYERS:
            found.append(Model(family, version, widths(family, layers, size)))
    return found


if __name__ == "__main__":                      # prints the table
    for size in SIZES:
        for model in models(size):
            print(size, model.name, model.parameters, f"{100 * (model.parameters / size - 1):+.1f}%")
