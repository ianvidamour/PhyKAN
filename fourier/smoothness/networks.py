"""The networks: PhyKAN, dense and additive.

A Network object only describes a network (its kind and its sizes). The weights are kept apart, as one long vector, in
a fixed order. `predict(weights, x)` is the formula of the network, written for reading. It is
the reference: the generic engine trains with it, and the laptop's own program must give the same numbers (checks/engines.py).

    phykan      x -> filters on every connection -> sum -> sigmoid -> filters -> sum
                without hidden nodes: x -> filters -> sum, the same structure as the additive network
    dense       x -> weights and biases -> units -> ... -> weighted sum
    additive    each input has its own units; the weighted sums of all inputs are added
"""
import math
from dataclasses import dataclass, replace

import torch

from common.constants import EPS as VARIANCE_FLOOR, GAMMA as SCALE, S as WIDTH      # the normalisation rule: SCALE = 0.197081
from smoothness.seeds import seed

# ---- PhyKAN constants: the values of the paper, shared by the repository (common/phykan.py)
from common.phykan import CORNER_LOG_F0 as LOG_F0, CORNER_LOG_SPAN as LOG_SPAN       # corners and centres: 10^(3.65 + 1.9 s)  # noqa: E402
from common.phykan import ENCODE_LOG_F0, ENCODE_LOG_SPAN, GAIN_LIMIT  # an activity s becomes 10^(3.65 + 1.5 s); gains +-1.5  # noqa: E402
from common.phykan import Q_LOG_F0 as LOG_Q0, Q_LOG_SPAN as LOG_QSPAN, Q_START   # Q filter: Q = 10^(-1 + 2 s), starts at 0.5  # noqa: E402
CLOCK = 4e6                         # sampling frequency of the hardware; it bends high frequencies slightly

UNITS = {'sigmoid': torch.sigmoid,
         'silu': torch.nn.functional.silu,
         'relu': torch.relu}


@dataclass(frozen=True)
class Network:
    """family      'phykan', 'dense' or 'additive'
    inputs      number of inputs
    hidden      nodes in each hidden layer; for 'additive', units for each input
    filters     PhyKAN only: filters on each connection, for each layer of connections
    filter      PhyKAN only: ''  a low and a high corner, response g f l / sqrt((h^2 + f^2) (l^2 + f^2))
                             'q' a centre f_c and a sharpness Q, response g / sqrt(1 + Q^2 (f / f_c - f_c / f)^2)
                Both have 3 trained parameters (gain and two more). The Q filter starts as the same function as the corner filter.
    unit        dense and additive only: 'sigmoid', 'silu' or 'relu'
    normalised  what is done to the sum entering each hidden unit, with its mean and variance over the training points:
                ''       nothing
                'rule'   PhyKAN: the fixed rule, mean 0 and standard deviation SCALE. No further trained parameter.
                'unit'   dense and additive: mean 0 and variance 1, then the bias is added ("fixed 1").
                         No further trained parameter.
                'batch'  as 'unit', times a trained scale for each unit that starts at 1 (batch normalisation).
    output_gain PhyKAN only: the largest gain of the filters into the output. The gains start equally small whatever this limit is.
    after       additive only: units after the sum. The sum is normalised by the rule of the PhyKAN and goes through the same sigmoid node, and
                then through these units to the output: the structure of a PhyKAN with one hidden node. A tuple, for example (2, 3), repeats
                this: units, sum, node, units, ... to the output, the structure of a PhyKAN with two hidden nodes.
    output_bias every family: one trained number added to the output. It starts at 0. It is the last weight.
    """
    family: str
    inputs: int
    hidden: tuple
    filters: tuple = ()
    filter: str = ''
    unit: str = ''
    normalised: str = ''
    output_gain: float = 1
    after: int | tuple = 0
    output_bias: bool = False

    @property
    def stages(self):
        """additive: units after each node, in order (empty without a node)."""
        return tuple(self.after) if isinstance(self.after, tuple) else (self.after,) * (self.after > 0)

    # ---- Description

    @property
    def without_bias(self):
        return replace(self, output_bias=False)

    @property
    def name(self):
        """Name used for the files, for example phykan_5d_0_f4_gain30_bias or additive_sigmoid_batch_5d_3_bias."""
        if self.output_bias:
            return self.without_bias.name + '_bias'
        widths = '-'.join(str(width) for width in self.hidden) or '0'
        if self.family == 'phykan':
            kind = ('phykan_normalised' if self.normalised else 'phykan') + ('_q' if self.filter == 'q' else '')
            filters = '-'.join(str(k) for k in self.filters)
            limit = '' if self.output_gain == 1 else f'_gain{self.output_gain:g}'
            return f'{kind}_{self.inputs}d_{widths}_f{filters}{limit}'
        kind = f'{self.unit}_{self.normalised}' if self.normalised else self.unit
        return f'{self.family}_{kind}_{self.inputs}d_{widths}' + (f'_neuron_{"-".join(map(str, self.stages))}' if self.after else '')

    @property
    def sizes(self):
        """Nodes in each layer, from the inputs to the single output."""
        return (self.inputs, *self.hidden, 1)

    @property
    def shapes(self):
        """Shape of every array of weights, in the order they are stored in the long vector."""
        found = []
        if self.family == 'phykan':                 # one array per layer: [from, to, filter, (gain, low, high)]
            for a, b, k in zip(self.sizes[:-1], self.sizes[1:], self.filters):
                found.append((a, b, k, 3))
        elif self.family == 'additive':             # for each input: weights, biases, (scales,) output weights
            for units in [self.hidden[0]] * self.inputs + list(self.stages):                     # the units after the sums come last
                found += [(units, 1), (units,)]
                if self.normalised == 'batch':
                    found.append((units,))
                found.append((1, units))
        else:                                       # for each hidden layer: weights, biases, (scales); then the output
            for a, b in zip(self.sizes[:-2], self.sizes[1:-1]):
                found += [(b, a), (b,)]
                if self.normalised == 'batch':
                    found.append((b,))
            found.append((1, self.sizes[-2]))       # the output is a weighted sum
        if self.output_bias:
            found.append((1,))
        return found

    @property
    def parameters(self):
        """Number of trained parameters."""
        return sum(math.prod(shape) for shape in self.shapes)

    def split(self, weights):
        """The long vector of weights as a list of arrays, with the shapes above."""
        parts = weights.split([math.prod(shape) for shape in self.shapes])
        return [part.view(shape) for part, shape in zip(parts, self.shapes)]

    # ---- Starting weights

    def start(self, start_seed):
        if self.output_bias:                        # the same start as without the bias, and the bias at 0
            return torch.cat((self.without_bias.start(start_seed), torch.zeros(1)))
        torch.manual_seed(start_seed)
        if self.family == 'phykan':
            parts = self.start_filters()
        elif self.family == 'additive':             # one small network for each input
            parts = []
            for units in [self.hidden[0]] * self.inputs + list(self.stages):
                parts += self.start_layers((1, units, 1))
        else:
            parts = self.start_layers(self.sizes)
        return torch.cat([part.reshape(-1) for part in parts])

    def start_filters(self):
        """The corners of the k filters of a connection are spread evenly over [-1, 1]; the gains are small and random."""
        parts = []
        for a, b, k, _ in self.shapes:
            corners = torch.linspace(-1, 1, k).view(1, 1, k, 1).repeat(a, b, 1, 2)
            corners = corners + (torch.rand(corners.shape) - 0.5) * 0.01
            gains = (2 * torch.rand((a, b, k, 1)) - 1) * math.sqrt(6 / (k * (a + b)))
            parts.append(torch.cat((gains, corners), dim=3))
        parts[-1][..., 0] /= self.output_gain       # so that the gains start equally small whatever their limit
        if self.filter == 'q':                      # the same function: centre = the corners, Q = Q_START, half the gain
            for part, (_, _, _, _) in zip(parts, self.shapes):
                limit = 1 if part is not parts[-1] else self.output_gain
                gain = limit * torch.tanh(part[..., 0] / (2 * WIDTH)) / 2         # 2 sigmoid(x / WIDTH) - 1 = tanh(x / (2 WIDTH))
                part[..., 0] = 2 * WIDTH * torch.atanh(gain / limit)
                s = (math.log10(Q_START) - LOG_Q0) / LOG_QSPAN
                part[..., 2] = WIDTH * math.log(s / (1 - s))
        return parts

    def start_layers(self, sizes):
        """PyTorch's usual starting weights. Trained scales start at 1."""
        parts = []
        last = len(sizes) - 2
        for i in range(last + 1):
            layer = torch.nn.Linear(sizes[i], sizes[i + 1], bias=i < last)
            parts += [p.detach() for p in layer.parameters()]
            if self.normalised == 'batch' and i < last:
                parts.append(torch.ones(sizes[i + 1]))
        return parts

    # ---- The formula

    def predict(self, weights, x, training=None):
        """Output for each row of x, [point, input], for one vector of weights.

        A normalised network takes its means and variances from the training points. They are x itself when `training`
        is not given. Otherwise the training points are placed below x and go through the network with it: the rows from
        `first` on are the training points."""
        arrays = self.split(weights)
        bias = arrays.pop() if self.output_bias else 0
        points, first = len(x), 0
        if (self.normalised or self.after) and training is not None:
            x, first = torch.cat((x, training)), points
        if self.family == 'phykan':
            output = self.phykan_output(arrays, x, first)
        elif self.family == 'additive':
            output = self.additive_output(arrays, x, first)
        else:
            output = self.dense_output(arrays, x, first)
        return output[:points] + bias

    def phykan_output(self, arrays, x, first):
        limit = lambda i: GAIN_LIMIT if i < len(arrays) - 1 else 1         # filters before a hidden node: +-1.5; into the output: see below
        z = filter_layer(x, arrays[0], self.filter, limit(0))
        for i, filters in enumerate(arrays[1:], 1):
            if self.normalised:
                z = SCALE * standardise(z, z[first:])
            z = filter_layer(torch.sigmoid(z / WIDTH), filters, self.filter, limit(i))
        return self.output_gain * z[:, 0]           # the filters are linear in their gains, so the limit can come last

    def additive_output(self, arrays, x, first):
        each = len(arrays) // (self.inputs + len(self.stages))      # arrays that belong to one input, or to the units after one node
        total = 0
        for i in range(self.inputs):
            *hidden, output_weights = arrays[i * each:(i + 1) * each]
            total = total + self.hidden_layer(x[:, i:i+1], hidden, first) @ output_weights[0]
        for stage in range(len(self.stages)):                       # sum -> node -> units -> sum ...
            node = torch.sigmoid(SCALE * standardise(total, total[first:]) / WIDTH)
            at = (self.inputs + stage) * each
            *hidden, output_weights = arrays[at:at + each]
            total = self.hidden_layer(node[:, None], hidden, first) @ output_weights[0]
        return total

    def dense_output(self, arrays, x, first):
        each = 3 if self.normalised == 'batch' else 2       # arrays that belong to one hidden layer
        for i in range(0, len(arrays) - 1, each):
            x = self.hidden_layer(x, arrays[i:i + each], first)
        return (x @ arrays[-1].T)[:, 0]

    def hidden_layer(self, x, arrays, first):
        """One layer of units. arrays: weights, biases and, for 'batch', scales."""
        weights, biases = arrays[0], arrays[1]
        scales = arrays[2] if self.normalised == 'batch' else 1
        z = x @ weights.T
        if self.normalised:
            z = scales * standardise(z, z[first:])
        return UNITS[self.unit](z + biases)


def standardise(z, training):
    """Give the sum arriving at each node mean 0 and variance 1 over the training points."""
    return (z - training.mean(dim=0)) / torch.sqrt(training.var(dim=0, correction=0) + VARIANCE_FLOOR)


def encode(s):
    """Activity in [0, 1] to frequency, including the slight bend of the hardware clock."""
    frequency = 10 ** (ENCODE_LOG_F0 + ENCODE_LOG_SPAN * s)
    return CLOCK / math.pi * torch.atan(math.pi / CLOCK * frequency)


def filter_layer(activity, filters, kind='', limit=1):
    """Sum of the filter responses arriving at each node of the next layer.

    activity    [point, from], each value in [0, 1]
    filters     [from, to, filter, 3]: the raw gain, low corner and high corner of each filter (kind 'q': gain, centre and sharpness)
    limit       the largest gain
    returns     [point, to]
    """
    s = torch.sigmoid(filters / WIDTH)                       # raw values to [0, 1]
    gain = limit * (2 * s[..., 0] - 1)                       # between -limit and limit
    f = encode(activity)[:, :, None, None]                   # [point, from, 1, 1]: the same for every `to` and filter
    if kind == 'q':
        centre = 10 ** (LOG_F0 + LOG_SPAN * s[..., 1])
        q = 10 ** (LOG_Q0 + LOG_QSPAN * s[..., 2])
        x = f / centre
        response = 1 / torch.sqrt(1 + (q * (x - 1 / x)) ** 2)
        return (gain * response).sum(dim=(1, 3))
    low = 10 ** (LOG_F0 + LOG_SPAN * s[..., 1])
    high = 10 ** (LOG_F0 + LOG_SPAN * s[..., 2])
    up, down = f / high, f / low
    response = up / torch.sqrt(1 + up ** 2) / torch.sqrt(1 + down ** 2)
    return (gain * response).sum(dim=(1, 3))


def start_seed(stream, function, network, number):
    """Seed of the starting weights. It does not depend on the learning rate, so every rate is tried from the same
    starts. A normalised network has the same starts as the plain one, and so has one with an output bias."""
    plain = replace(network, normalised='', output_bias=False)
    family = {'phykan': 0, 'dense': 1, 'additive': 2}[network.family]
    unit = {'': 0, 'sigmoid': 1, 'silu': 2, 'relu': 3}[network.unit]
    return seed(stream, *function.address, plain.parameters, family, unit, len(network.hidden), number)
