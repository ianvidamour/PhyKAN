"""Writes the program that trains one network on the graphics card (GPU).

train.metal is the frame, the same for every network. The parts that depend on the network come from phykan.py and
dense.py. They are pieces of text with places to fill in, written $name, because a program with all sizes known in
advance runs much faster than a general one.

A part function returns a dictionary with these pieces:

    constants   fixed numbers of this network
    shared      arrays shared by the threads of one copy
    setup       done once, after loading the data (only with normalisation)
    prepare     done at every step, before the points: what depends only on the weights
    forward     in[input][n] to out[n], for the N points of this thread
    backward    error[n] = d(error)/d(out[n]) to the gradient of every weight
    measure     before validation: means and variances over the training points (only with normalisation)
    validate    as forward, for a validation point (the same as forward without normalisation)
"""
import math
from pathlib import Path
from string import Template

FRAME = (Path(__file__).parent / 'train.metal').read_text()

# Computes the normalisation at the final weights, by sending the training points through the network once more
MEASURE = '''{
        #define N ROWS
        float out[N];
        $forward
        #undef N
        }'''


def fill(text, **values):
    """Replaces every $name (or ${name}) in the text by its value."""
    return Template(text).substitute(values)


def lines(pieces):
    """Pieces of program, one below the other."""
    return '\n        '.join(pieces)


def positions(network):
    """Position of each array of weights in the long vector of weights."""
    found, at = [], 0
    for shape in network.shapes:
        found.append(at)
        at += math.prod(shape)
    return found


def write_program(network, threads, train, validation):
    """The complete program, as text. threads: per copy; train, validation: number of points."""
    from smoothness.training.gpu import dense, phykan
    from smoothness.training import BETA1, BETA2, EPSILON
    complete, network = network, network.without_bias
    if network.family == 'phykan':
        pieces = phykan.parts(network)
    elif network.family == 'dense' and len(network.hidden) == 2:
        pieces = dense.two_hidden_layers(network)
    else:                                               # dense or additive
        pieces = dense.one_hidden_layer(network)
    pieces = {'setup': '', 'measure': '', 'validate': pieces['forward'], **pieces}
    if complete.output_bias:                            # the last weight; its gradient is the sum of the errors
        add = f'FOR(n, N) out[n] += w[{network.parameters}];'
        collect = f'{{ float g = 0; FOR(n, ROWS) g += error[n]; GRADIENT({network.parameters}, g) }}'
        pieces.update(forward=lines([pieces['forward'], add]), validate=lines([pieces['validate'], add]),
                      backward=lines([collect, pieces['backward']]))
    frame = FRAME[FRAME.index('#include'):]             # without the explanation at the top
    return fill(frame, parameters=complete.parameters, threads=threads, train=train, validation=validation,
                one_minus_beta1=1 - BETA1, one_minus_beta2=1 - BETA2, epsilon=EPSILON, **pieces)


# To read the complete program of one model, for example:
#     python -m smoothness.training.gpu.program phykan_5d_0_f4_gain30_bias
if __name__ == '__main__':
    import sys
    from smoothness.functions import TRAIN, VALIDATION
    from smoothness.models import model
    from smoothness.training.laptop import THREADS
    network = model(sys.argv[1])
    print(write_program(network, THREADS, TRAIN, VALIDATION))
