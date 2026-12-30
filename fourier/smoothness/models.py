"""The 51 architectures, of three kinds. 60 to 65 trained parameters, and every one has a trained bias at the output.

    PhyKAN       6    4 filters for each input; or 1 hidden layer: 3 filters for each input and 5 after the sum; or
                      2 hidden layers: 3 filters for each input, 2 after the first node and 3 after the second. Its own
                      normalisation (the fixed rule) at every hidden node. Each with the corner filter (low and high
                      corner) or the Q filter (centre and sharpness Q)
    Additive    27    the same three structures with units instead of filters (batch normalisation: 3; 2 then 5; 2, 2
                      then 3 units)
    Network     18    the standard neural network: 1 hidden layer with 9 units (batch normalisation: 8), or 2 hidden
                      layers with 6 and 3 units (batch normalisation: 6 and 2)

The first 29 (without the second hidden layer) are those of the first version of the study.

Additive and standard networks: sigmoid, SiLU or ReLU units; no, fixed or batch normalisation. All of this belongs to
the architecture, and all architectures of one kind compete with each other. Batch normalisation trains one more
number for each unit, so those networks have fewer units.
"""
from dataclasses import replace

from smoothness.networks import Network

INPUTS = 5
GAIN_LIMIT = 30                 # largest gain of the filters into the output
KINDS = ("PhyKAN", "Additive", "Network")
KIND_OF_FAMILY = {"phykan": "PhyKAN", "additive": "Additive", "dense": "Network"}
UNIT_WORD = {"sigmoid": "sigmoid", "silu": "SiLU", "relu": "ReLU"}
LAYERS_WORD = {0: "", 1: ", 1 hidden layer", 2: ", 2 hidden layers"}


def kind(network):
    return KIND_OF_FAMILY[network.family]


def category(network):
    """The kind, the unit and the hidden layers in words, for the tables and the figure."""
    if network.family == "phykan":
        name = "PhyKAN Q" if network.filter == "q" else "PhyKAN"
        return name + LAYERS_WORD[len(network.hidden)]
    if network.family == "additive":
        return f"Additive, {UNIT_WORD[network.unit]}" + LAYERS_WORD[len(network.after)]
    # A standard network always has a hidden layer, so only the second one is named.
    name = f"Network, {UNIT_WORD[network.unit]}"
    return name + LAYERS_WORD[2] if len(network.hidden) == 2 else name


def phykan(hidden, filters):
    """The fixed rule at every hidden node; without a hidden node there is nothing to normalise."""
    return Network("phykan", INPUTS, hidden, filters, normalisation="fixed" if hidden else "none",
                   output_gain=GAIN_LIMIT, output_bias=True)


def additive(unit, normalisation, units, after=()):
    """units: for each input. after: units after the sum of all inputs, for each hidden layer."""
    return Network("additive", INPUTS, (units,), unit=unit, normalisation=normalisation, after=after, output_bias=True)


def standard(unit, normalisation, hidden):
    return Network("dense", INPUTS, hidden, unit=unit, normalisation=normalisation, output_bias=True)


def models():
    """All 51 architectures, in the order in which they were added to the study."""
    found = [phykan((), (4,)), phykan((1,), (3, 5))]
    for normalisation in ("none", "fixed", "batchnorm"):
        fewer = normalisation == "batchnorm"
        for unit in ("sigmoid", "silu", "relu"):
            found.append(additive(unit, normalisation, units=3 if fewer else 4))
            found.append(additive(unit, normalisation, units=2 if fewer else 3, after=(5,)))
            found.append(standard(unit, normalisation, hidden=(8,) if fewer else (9,)))
    found.append(phykan((1, 1), (3, 2, 3)))
    for normalisation in ("none", "fixed", "batchnorm"):
        fewer = normalisation == "batchnorm"
        for unit in ("sigmoid", "silu", "relu"):
            found.append(additive(unit, normalisation, units=2 if fewer else 3, after=(2, 3)))
            found.append(standard(unit, normalisation, hidden=(6, 2) if fewer else (6, 3)))
    corner_filter = [network for network in found if network.family == "phykan"]
    for network in corner_filter:                                # the same three PhyKANs with the Q filter
        found.append(replace(network, filter="q"))

    assert len({network.name for network in found}) == 51
    assert all(60 <= network.parameters <= 65 for network in found)
    return found


def model(name):
    """The architecture with this name."""
    for network in models():
        if network.name == name:
            return network
    raise ValueError(f"no architecture is called {name}")
