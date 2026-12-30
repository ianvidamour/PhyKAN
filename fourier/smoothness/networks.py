"""The networks: PhyKAN, dense and additive.

A Network object only describes a network (its kind and its sizes). The weights are kept apart, as one long vector, in a
fixed order. `predict(weights, x)` is the formula of the network, written for reading. It is the reference: the generic
engine trains with it, and the laptop's own program must give the same numbers (checks/engines.py).

    phykan      x -> filters on every connection -> sum -> sigmoid -> filters -> sum
                without hidden nodes: x -> filters -> sum, the same structure as the additive network
    dense       x -> weights and biases -> units -> ... -> weighted sum
    additive    each input has its own units; the weighted sums of all inputs are added
"""
import math
from dataclasses import dataclass, replace

import torch

# The normalisation rule: SCALE = 0.197081
from common.constants import EPS as VARIANCE_FLOOR, GAMMA as SCALE, S as WIDTH
# The values of the paper, shared by the repository. An activity s becomes the frequency 10^(3.65 + 1.5 s); corners and
# centres are 10^(3.65 + 1.9 s); gains are within +-1.5; the Q filter has Q = 10^(-1 + 2 s) and starts at 0.5.
from common.phykan import CORNER_LOG_F0 as LOG_F0, CORNER_LOG_SPAN as LOG_SPAN
from common.phykan import ENCODE_LOG_F0, ENCODE_LOG_SPAN, GAIN_LIMIT
from common.phykan import Q_LOG_F0 as LOG_Q0, Q_LOG_SPAN as LOG_QSPAN, Q_START
from smoothness.seeds import seed

CLOCK = 4e6                         # sampling frequency of the hardware; it bends high frequencies slightly

UNITS = {"sigmoid": torch.sigmoid,
         "silu": torch.nn.functional.silu,
         "relu": torch.relu}

# The words in the names of the stored files, from the first version of the study
FILE_WORD = {"none": "", "fixed": "_unit", "batchnorm": "_batch"}


@dataclass(frozen=True)
class Network:
    """family         "phykan", "dense" or "additive"
    inputs         number of inputs
    hidden         nodes in each hidden layer; for "additive", units for each input
    filters        PhyKAN only: filters on each connection, for each layer of connections
    filter         PhyKAN only: ""  a low and a high corner, response g f l / sqrt((h^2 + f^2) (l^2 + f^2))
                                "q" a centre f_c and a sharpness Q, response g / sqrt(1 + Q^2 (f / f_c - f_c / f)^2)
                   Both have 3 trained parameters (gain and two more). The Q filter starts as the same function as the
                   corner filter.
    unit           dense and additive only: "sigmoid", "silu" or "relu"
    normalisation  what is done to the sum entering each hidden unit, with its mean and variance over the training
                   points:
                   "none"       nothing
                   "fixed"      PhyKAN: the fixed rule, mean 0 and standard deviation SCALE.
                                Dense and additive: mean 0 and variance 1, then the bias is added.
                                No further trained parameter.
                   "batchnorm"  dense and additive: as "fixed", times a trained scale for each unit that starts at 1.
    output_gain    PhyKAN only: the largest gain of the filters into the output. The gains start equally small whatever
                   this limit is.
    after          additive only: the units after the sum, for each hidden layer. The sum is normalised by the rule of
                   the PhyKAN and goes through the same sigmoid node, and then through these units to the output: the
                   structure of a PhyKAN with a hidden node. With two numbers, for example (2, 3), this is repeated:
                   units, sum, node, units, ... to the output, the structure of a PhyKAN with two hidden layers.
    output_bias    every family: one trained number added to the output. It starts at 0. It is the last weight.
    """
    family: str
    inputs: int
    hidden: tuple
    filters: tuple = ()
    filter: str = ""
    unit: str = ""
    normalisation: str = "none"
    output_gain: float = 1
    after: tuple = ()
    output_bias: bool = False

    # ---- Description

    @property
    def normalised(self):
        return self.normalisation != "none"

    @property
    def trained_scale(self):
        """Does every unit have a trained scale?"""
        return self.normalisation == "batchnorm"

    @property
    def without_bias(self):
        return replace(self, output_bias=False)

    @property
    def name(self):
        """Name used for the files, for example phykan_5d_0_f4_gain30_bias or additive_sigmoid_batch_5d_3_bias."""
        widths = joined(self.hidden) if self.hidden else "0"
        if self.family == "phykan":
            name = "phykan"
            if self.normalised:
                name += "_normalised"
            if self.filter == "q":
                name += "_q"
            name += f"_{self.inputs}d_{widths}_f{joined(self.filters)}"
            if self.output_gain != 1:
                name += f"_gain{self.output_gain:g}"
        else:
            name = f"{self.family}_{self.unit}{FILE_WORD[self.normalisation]}_{self.inputs}d_{widths}"
            if self.after:
                name += f"_neuron_{joined(self.after)}"
        return name + "_bias" if self.output_bias else name

    @property
    def sizes(self):
        """Nodes in each layer, from the inputs to the single output."""
        return (self.inputs, *self.hidden, 1)

    @property
    def blocks(self):
        """additive: the number of units of each block, in the order of the weights: one block for each input, and then
        one after each hidden node."""
        return [self.hidden[0]] * self.inputs + list(self.after)

    @property
    def shapes(self):
        """Shape of every array of weights, in the order they are stored in the long vector."""
        found = []
        if self.family == "phykan":                 # one array per layer: [from, to, filter, (gain, low, high)]
            for a, b, k in zip(self.sizes[:-1], self.sizes[1:], self.filters):
                found.append((a, b, k, 3))
        elif self.family == "additive":             # for each block: weights, biases, (scales,) output weights
            for units in self.blocks:
                found += self.shapes_of_layer(1, units)
                found.append((1, units))
        else:                                       # for each hidden layer: weights, biases, (scales); then the output
            for a, b in zip(self.sizes[:-2], self.sizes[1:-1]):
                found += self.shapes_of_layer(a, b)
            found.append((1, self.sizes[-2]))       # the output is a weighted sum
        if self.output_bias:
            found.append((1,))
        return found

    def shapes_of_layer(self, inputs, units):
        """Weights, biases and, with batch normalisation, scales of one layer of units."""
        found = [(units, inputs), (units,)]
        if self.trained_scale:
            found.append((units,))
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
        if self.family == "phykan":
            parts = self.start_filters()
        elif self.family == "additive":             # one small network for each block of units
            parts = []
            for units in self.blocks:
                parts += self.start_layers((1, units, 1))
        else:
            parts = self.start_layers(self.sizes)
        return torch.cat([part.reshape(-1) for part in parts])

    def start_filters(self):
        """The corners of the k filters of a connection are spread evenly over [-1, 1]. The gains are small and
        random."""
        parts = []
        for a, b, k, _ in self.shapes:
            corners = torch.linspace(-1, 1, k).view(1, 1, k, 1).repeat(a, b, 1, 2)
            corners = corners + (torch.rand(corners.shape) - 0.5) * 0.01
            gains = (2 * torch.rand((a, b, k, 1)) - 1) * math.sqrt(6 / (k * (a + b)))
            parts.append(torch.cat((gains, corners), dim=3))
        parts[-1][..., 0] /= self.output_gain       # so that the gains start equally small whatever their limit
        if self.filter == "q":
            for part in parts[:-1]:
                start_as_q_filter(part, 1)
            start_as_q_filter(parts[-1], self.output_gain)
        return parts

    def start_layers(self, sizes):
        """PyTorch's usual starting weights. Trained scales start at 1."""
        parts = []
        last = len(sizes) - 2
        for i in range(last + 1):
            layer = torch.nn.Linear(sizes[i], sizes[i + 1], bias=i < last)
            for array in layer.parameters():
                parts.append(array.detach())
            if self.trained_scale and i < last:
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
        if self.family == "phykan":
            output = self.phykan_output(arrays, x, first)
        elif self.family == "additive":
            output = self.additive_output(arrays, x, first)
        else:
            output = self.dense_output(arrays, x, first)
        return output[:points] + bias

    def phykan_output(self, arrays, x, first):
        """The filters before a hidden node have gains within +-GAIN_LIMIT. Those into the output reach +-output_gain:
        a filter is linear in its gain, so this limit can come last."""
        activity = x
        for filters in arrays[:-1]:
            z = filter_layer(activity, filters, self.filter, GAIN_LIMIT)
            if self.normalised:
                z = SCALE * standardise(z, z[first:])
            activity = torch.sigmoid(z / WIDTH)
        z = filter_layer(activity, arrays[-1], self.filter)
        return self.output_gain * z[:, 0]

    def additive_output(self, arrays, x, first):
        each = len(arrays) // len(self.blocks)                      # arrays that belong to one block of units
        total = 0
        for i in range(self.inputs):
            block = arrays[i * each:(i + 1) * each]
            total = total + self.block_output(x[:, i:i + 1], block, first)
        for i in range(self.inputs, len(self.blocks)):              # sum -> node -> units -> sum ...
            block = arrays[i * each:(i + 1) * each]
            node = torch.sigmoid(SCALE * standardise(total, total[first:]) / WIDTH)
            total = self.block_output(node[:, None], block, first)
        return total

    def block_output(self, x, block, first):
        """additive: the weighted sum of one block of units. block: the arrays of one layer, then the output weights."""
        output_weights = block[-1]
        return self.hidden_layer(x, block[:-1], first) @ output_weights[0]

    def dense_output(self, arrays, x, first):
        each = 3 if self.trained_scale else 2                       # arrays that belong to one hidden layer
        for i in range(0, len(arrays) - 1, each):
            x = self.hidden_layer(x, arrays[i:i + each], first)
        return (x @ arrays[-1].T)[:, 0]

    def hidden_layer(self, x, arrays, first):
        """One layer of units. arrays: weights, biases and, with batch normalisation, scales."""
        weights, biases = arrays[0], arrays[1]
        z = x @ weights.T
        if self.normalised:
            z = standardise(z, z[first:])
        if self.trained_scale:
            z = arrays[2] * z
        return UNITS[self.unit](z + biases)


def joined(numbers):
    """(3, 2, 3) becomes 3-2-3."""
    return "-".join(str(number) for number in numbers)


def start_as_q_filter(part, limit):
    """Turns corner filters that have just been started into Q filters with the same response: the centre is at the
    corners, Q = Q_START and the gain is half. part: [from, to, filter, 3], changed in place; limit: the largest
    gain."""
    gain = limit * torch.tanh(part[..., 0] / (2 * WIDTH)) / 2       # 2 sigmoid(x / WIDTH) - 1 = tanh(x / (2 WIDTH))
    part[..., 0] = 2 * WIDTH * torch.atanh(gain / limit)
    s = (math.log10(Q_START) - LOG_Q0) / LOG_QSPAN
    part[..., 2] = WIDTH * math.log(s / (1 - s))


def standardise(z, training):
    """Give the sum arriving at each node mean 0 and variance 1 over the training points."""
    return (z - training.mean(dim=0)) / torch.sqrt(training.var(dim=0, correction=0) + VARIANCE_FLOOR)


def encode(s):
    """Activity in [0, 1] to frequency, including the slight bend of the hardware clock."""
    frequency = 10 ** (ENCODE_LOG_F0 + ENCODE_LOG_SPAN * s)
    return CLOCK / math.pi * torch.atan(math.pi / CLOCK * frequency)


def filter_layer(activity, filters, kind="", limit=1):
    """Sum of the filter responses arriving at each node of the next layer.

    activity    [point, from], each value in [0, 1]
    filters     [from, to, filter, 3]: the raw gain, low corner and high corner of each filter (kind "q": gain, centre
                and sharpness)
    limit       the largest gain
    returns     [point, to]
    """
    s = torch.sigmoid(filters / WIDTH)                       # raw values to [0, 1]
    gain = limit * (2 * s[..., 0] - 1)                       # between -limit and limit
    f = encode(activity)[:, :, None, None]                   # [point, from, 1, 1]: the same for every `to` and filter
    if kind == "q":
        centre = 10 ** (LOG_F0 + LOG_SPAN * s[..., 1])
        q = 10 ** (LOG_Q0 + LOG_QSPAN * s[..., 2])
        x = f / centre
        response = 1 / torch.sqrt(1 + (q * (x - 1 / x)) ** 2)
    else:
        low = 10 ** (LOG_F0 + LOG_SPAN * s[..., 1])
        high = 10 ** (LOG_F0 + LOG_SPAN * s[..., 2])
        up, down = f / high, f / low
        response = up / torch.sqrt(1 + up ** 2) / torch.sqrt(1 + down ** 2)
    return (gain * response).sum(dim=(1, 3))


def start_seed(stream, function, network, number):
    """Seed of the starting weights. It does not depend on the learning rate, so every rate is tried from the same
    starts. A normalised network has the same starts as the plain one, and so has one with an output bias."""
    plain = replace(network, normalisation="none", output_bias=False)
    family = {"phykan": 0, "dense": 1, "additive": 2}[network.family]
    unit = {"": 0, "sigmoid": 1, "silu": 2, "relu": 3}[network.unit]
    return seed(stream, *function.address, plain.parameters, family, unit, len(network.hidden), number)
