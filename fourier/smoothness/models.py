"""The 51 architectures, of three kinds. 60 to 65 trained parameters, and every one has a trained bias at the output.

    PhyKAN       6    4 filters for each input; or 1 hidden layer: 3 filters for each input and 5 after the sum; or 2 hidden layers: 3 filters
                      for each input, 2 after the first node and 3 after the second. Its own normalisation at every hidden node. Each with
                      the corner filter (low and high corner) or the Q filter (centre and sharpness Q)
    Additive    27    the same three structures with units instead of filters (batch: 3; 2 then 5; 2, 2 then 3 units)
    Network     18    the standard neural network: 1 hidden layer with 9 units (batch: 8), or 2 hidden layers with 6 and 3 units (batch: 6 and 2)

The first 29 (without the second hidden layer) are those of the first version of the study.

Additive and standard networks: sigmoid, SiLU or ReLU units; no, fixed or batch normalisation. All of this belongs to the architecture, and all
architectures of one kind compete with each other. Batch normalisation trains one more number for each unit, so those networks have fewer units.
"""
from dataclasses import replace

from smoothness.networks import Network

INPUTS = 5
GAIN_LIMIT = 30                 # largest gain of the filters into the output
DEEPER = ', 1 hidden layer'
DEEPEST = ', 2 hidden layers'
KINDS = ('PhyKAN', 'Additive', 'Network')


def kind(network):
    return {'phykan': 'PhyKAN', 'additive': 'Additive', 'dense': 'Network'}[network.family]


def category(network):
    """The kind, the unit and the hidden layer in words, for the tables and the figure."""
    unit = {'sigmoid': 'sigmoid', 'silu': 'SiLU', 'relu': 'ReLU'}.get(network.unit)
    if network.family == 'dense':
        return f'Network, {unit}' + DEEPEST * (len(network.hidden) == 2)
    name = ('PhyKAN Q' if network.filter == 'q' else 'PhyKAN') if network.family == 'phykan' else f'Additive, {unit}'
    layers = len(network.hidden) if network.family == 'phykan' else len(network.stages)
    return name + {0: '', 1: DEEPER, 2: DEEPEST}[layers]


def models():
    found = [Network('phykan', INPUTS, (), (4,), output_gain=GAIN_LIMIT, output_bias=True),
             Network('phykan', INPUTS, (1,), (3, 5), normalised='rule', output_gain=GAIN_LIMIT, output_bias=True)]
    for normalised in ('', 'unit', 'batch'):
        fewer = normalised == 'batch'
        for unit in ('sigmoid', 'silu', 'relu'):
            found.append(Network('additive', INPUTS, (3 if fewer else 4,), unit=unit, normalised=normalised, output_bias=True))
            found.append(Network('additive', INPUTS, (2 if fewer else 3,), unit=unit, normalised=normalised, after=5, output_bias=True))
            found.append(Network('dense', INPUTS, (8 if fewer else 9,), unit=unit, normalised=normalised, output_bias=True))
    found.append(Network('phykan', INPUTS, (1, 1), (3, 2, 3), normalised='rule', output_gain=GAIN_LIMIT, output_bias=True))
    for normalised in ('', 'unit', 'batch'):
        fewer = normalised == 'batch'
        for unit in ('sigmoid', 'silu', 'relu'):
            found.append(Network('additive', INPUTS, (2 if fewer else 3,), unit=unit, normalised=normalised, after=(2, 3),
                                 output_bias=True))
            found.append(Network('dense', INPUTS, (6, 2) if fewer else (6, 3), unit=unit, normalised=normalised, output_bias=True))
    found += [replace(n, filter='q') for n in found if n.family == 'phykan']           # the same three PhyKANs with the Q filter
    assert len({n.name for n in found}) == 51 and all(60 <= n.parameters <= 65 for n in found), [(n.name, n.parameters) for n in found]
    assert {kind(n) for n in found} == set(KINDS)
    return found


def model(name):
    return next(n for n in models() if n.name == name)
