"""The parts of the GPU program for dense and additive networks. program.py explains what each part does.

NORMALISATION. The weighted sum z of a unit becomes v = (z - m) q, with m its mean over the training points and
q = 1 / sqrt(variance + floor). The unit receives u = scale v + bias; the scale is 1 unless it is trained. An error e = dE/du
goes back as

    dE/dbias = sum(e),   dE/dscale = sum(e v),   dE/dz = scale q (e - mean(e) - v mean(e v))

THE FIRST LAYER is simpler, because its inputs x never change. If they are centred, the mean of z = w'x is 0 and its
variance is w' C w, with C the covariance of the inputs. No sums over the points are needed, and

    dE/dw = scale q (sum(e x) - q sum(e v) C w)

NAMES in the program. Layers of units are numbered from 1:

    z1[j][n]            weighted sum of unit j for point n, later its normalised value v
    a1[j][n], d1[j][n]  activity of the unit and its slope; on the way back, d becomes the error
    m1[j], q1[j]        mean and 1 / sqrt(variance + floor) of the weighted sum
"""
import re

from smoothness.training.gpu.program import MEASURE, fill, lines
from smoothness.networks import SCALE, VARIANCE_FLOOR, WIDTH

# Activity a and slope d of a unit that receives z
UNIT = {
    'sigmoid': 'const float s = 1 / (1 + exp(-z)); a = s; d = s * (1 - s);',
    'silu': 'const float s = 1 / (1 + exp(-z)); a = z * s; d = s * (1 + z * (1 - s));',
    'relu': 'a = max(z, 0.0f); d = z > 0 ? 1.0f : 0.0f;'}

INPUTS = 'constant uint INPUTS = $inputs;'

# ---- Normalisation of the first layer

SHARED = 'threadgroup float centre[INPUTS], covariance[INPUTS][INPUTS];'

# Once at the beginning: subtract the mean of each input, and work out the covariance
CENTRE = '''FOR(i, INPUTS) {
        float mean = 0;
        FOR(n, ROWS) mean += in[i][n];
        SUM(mean)
        mean /= TRAIN;
        if (thread_index == 0) centre[i] = mean;
        FOR(n, ROWS) in[i][n] -= mean;
    }
    FOR(i, INPUTS) FOR(j, INPUTS) {
        float product = 0;
        FOR(n, ROWS) product += in[i][n] * in[j][n];
        SUM(product)
        if (thread_index == 0) covariance[i][j] = product / TRAIN;
    }
    SYNC;'''

# The validation points are moved by the same amount
MOVE = 'FOR(i, INPUTS) FOR(n, N) in[i][n] -= centre[i];'


# ==== The units

UNITS_FORWARD = 'FOR(j, $units) FOR(n, N) { $evaluate out[n] += w[$out + j] * a; }'

UNITS_BACKWARD = '''FOR(j, $units) {
            float $sums, gbias = 0, gout = 0;
            FOR(n, ROWS) {
                $evaluate
                const float e = error[n] * w[$out + j] * d;
                $collect gbias += e; gout += error[n] * a;
            }
            $store GRADIENT($bias + j, gbias) GRADIENT($out + j, gout)
        }'''


# ---- The node after the sum of an additive network, and the units after it (Network.after)
#
#     u = SCALE (z - m) q,  s = sigmoid(u / WIDTH),  and then for each unit  v = w (s - ms) qk,  a = unit(scale v + bias),  out = sum of c a
#
# The means m and ms and the variances are over the training points. $moments is left out for the validation points.
# Without normalisation of the units, v = w s: the same formulas with ms = 0, its variance 0 and qk = 1. The sum z is always normalised.

NODE_FORWARD = '''float u[N], s[N];
        $moments_z
        FOR(n, N) { u[n] = ${scale}f * node[1] * (out[n] - node[0]); s[n] = 1 / (1 + exp(-${slope}f * u[n])); }
        $moments_s
        FOR(n, N) out[n] = 0;
        FOR(j, $units) { $constants FOR(n, N) { $evaluate out[n] += w[$out + j] * a; } }'''

MOMENTS_Z = '''{
            float mean = 0, square = 0;
            FOR(n, N) mean += out[n];
            SUM(mean)
            mean /= TRAIN;
            FOR(n, N) { const float d = out[n] - mean; square += d * d; }
            SUM(square)
            node[0] = mean; node[1] = rsqrt(square / TRAIN + ${floor}f);
        }'''

MOMENTS_S = '''{
            float mean = 0, square = 0;
            FOR(n, N) mean += s[n];
            SUM(mean)
            mean /= TRAIN;
            FOR(n, N) { const float d = s[n] - mean; square += d * d; }
            SUM(square)
            node[2] = mean; node[3] = square / TRAIN;
        }'''

# From the error of the output to the gradients of these units, and to the error of the sum z
NODE_BACKWARD = '''{
            float back[ROWS], mean = 0, along = 0;
            FOR(n, ROWS) back[n] = 0;
            FOR(j, $units) {
                $constants
                float gw = 0, gscale = 0, gbias = 0, gout = 0;
                FOR(n, ROWS) {
                    $evaluate
                    const float e = error[n] * w[$out + j] * d;
                    gw += e * (s[n] - node[2]); gscale += e * v; gbias += e; gout += error[n] * a;
                    back[n] += e * factor;
                }
                along += gscale * factor * qk * w[$at + j];
                GRADIENT($at + j, times * qk * (gw - qk * gscale * node[3] * w[$at + j]))
                GRADIENT($bias + j, gbias) $gradient_scale GRADIENT($out + j, gout)
            }
            FOR(n, ROWS) mean += back[n];
            SUM(mean)
            SUM(along)
            $spread
            float centre_e = 0, along_u = 0;
            FOR(n, ROWS) {
                error[n] = (back[n] - mean - along * (s[n] - node[2])) * ${slope}f * s[n] * (1 - s[n]);
                centre_e += error[n]; along_u += error[n] * u[n];
            }
            SUM(centre_e)
            SUM(along_u)
            centre_e /= TRAIN; along_u /= TRAIN * ${scale2}f;
            FOR(n, ROWS) error[n] = ${scale}f * node[1] * (error[n] - centre_e - along_u * u[n]);
        }'''


def node_parts(network, at, units, mark=''):
    """Forward for the training points, forward for the validation points, and backward. at: position of the weights of these units.
    mark: added to the names u, s and node, so that a second node after the first has its own (Network.stages)."""
    trained = network.normalised == 'batch'
    bias, scale = at + units, at + 2 * units
    out = scale + units if trained else scale
    root = f'rsqrt(w[{at} + j] * w[{at} + j] * node[3] + {VARIANCE_FLOOR}f)' if network.normalised else '1.0f'
    constants = (f'const float qk = {root}, '
                 f'times = {f"w[{scale} + j]" if trained else "1.0f"}, factor = times * qk * w[{at} + j];')
    evaluate = f'const float v = qk * w[{at} + j] * (s[n] - node[2]), z = times * v + w[{bias} + j]; float a, d; {UNIT[network.unit].replace("float s ", "float r ").replace("a = s; d = s * (1 - s)", "a = r; d = r * (1 - r)").replace("a = z * s; d = s * (1 + z * (1 - s))", "a = z * r; d = r * (1 + z * (1 - r))")}'
    names = dict(units=units, at=at, bias=bias, out=out, constants=constants, evaluate=evaluate, scale=SCALE, scale2=SCALE ** 2, slope=1 / WIDTH,
                 gradient_scale=f'GRADIENT({scale} + j, gscale)' if trained else '',
                 spread='mean /= TRAIN; along /= TRAIN;' if network.normalised else 'mean = 0; along = 0;')
    moments = dict(moments_z=fill(MOMENTS_Z, floor=VARIANCE_FLOOR), moments_s=MOMENTS_S if network.normalised else 'node[2] = 0; node[3] = 0;')
    found = (fill(NODE_FORWARD, **names, **moments), fill(NODE_FORWARD, **names, moments_z='', moments_s=''), fill(NODE_BACKWARD, **names))
    rename = lambda text: re.sub(r'\b(node|s|u)\[', lambda m: f'{m.group(1)}{mark}[', text)
    return tuple(rename(text) for text in found)


def one_hidden_layer(network):
    """An additive network has one block of units for each input. A dense network is a single block that receives all inputs.

    The units are evaluated twice, once forward and once backward: this is faster than storing them. The inputs of a block
    are written out one by one (g0, g1, ... are their sums), so that they stay in the fastest memory."""
    units, inputs = network.hidden[0], network.inputs
    trained = network.normalised == 'batch'                     # is there a trained scale?
    if network.family == 'additive':
        blocks = [[i] for i in range(inputs)]
    else:
        blocks = [list(range(inputs))]
    prepare, forward, backward = [], ['FOR(n, N) out[n] = 0;'], []

    at = 0                                                      # where the weights of the block start
    for number, block in enumerate(blocks):                     # block: the inputs that its units receive
        k = len(block)
        bias, scale = at + units * k, at + units * (k + 1)
        out = scale + units if trained else scale
        weight = {i: f'w[{at + place} + j * {k}]' for place, i in enumerate(block)}
        total = ' + '.join(f'{weight[i]} * in[{i}][n]' for i in block)                              # w'x
        activity = f'float a, d; {UNIT[network.unit]}'

        sums = [f'g{i} = 0' for i in block]
        collect = [f'g{i} += e * in[{i}][n];' for i in block]
        if network.normalised:
            q = f'q[{number * units} + j]'
            times = f'w[{scale} + j] * ' if trained else ''
            evaluate = f'const float v = {q} * ({total}), z = {times}v + w[{bias} + j]; {activity}'
            along = {}                                                                              # C w
            for i in block:
                along[i] = '(' + ' + '.join(f'covariance[{i}][{l}] * {weight[l]}' for l in block) + ')'
            variance = ' + '.join(f'{weight[i]} * {along[i]}' for i in block)                       # w' C w
            prepare.append(f'SHARE(j, {units}) {q} = rsqrt({variance} + {VARIANCE_FLOOR}f);')
            sums.append('gscale = 0')
            collect.append('gscale += e * v;')
            gradient = {i: f'{times}{q} * (g{i} - {q} * gscale * {along[i]})' for i in block}
        else:
            evaluate = f'const float z = w[{bias} + j] + {total}; {activity}'
            gradient = {i: f'g{i}' for i in block}
        store = [f'GRADIENT({at + place} + j * {k}, {gradient[i]})' for place, i in enumerate(block)]
        if trained:
            store.append(f'GRADIENT({scale} + j, gscale)')

        names = dict(units=units, bias=bias, out=out, evaluate=evaluate, sums=', '.join(sums),
                     collect=' '.join(collect), store=' '.join(store))
        forward.append(fill(UNITS_FORWARD, **names))
        backward.append(fill(UNITS_BACKWARD, **names))
        at = out + units

    validate = forward
    marks = [''] + [str(k + 1) for k in range(1, len(network.stages))]     # node, node2, ...
    for units_after, mark in zip(network.stages, marks):                    # sum -> node -> units -> sum ...
        node, node_validate, node_backward = node_parts(network, at, units_after, mark)
        forward, validate, backward = forward + [node], validate + [node_validate], [node_backward] + backward
        at += units_after * (4 if trained else 3)
    found = dict(constants=fill(INPUTS, inputs=inputs), shared='', prepare='', forward=lines(forward),
                 backward=lines(backward))
    if network.normalised:
        found.update(shared=f'{SHARED} threadgroup float q[{units * len(blocks)}];', setup=CENTRE,
                     prepare=lines(prepare + ['SYNC;']), validate=lines([MOVE] + validate))
    if network.after:
        found['shared'] += ''.join(f' threadgroup float node{mark}[4];' for mark in marks[:len(network.stages)])
        found['measure'] = fill(MEASURE, forward=found['forward'])
        if not network.normalised:
            found['validate'] = lines(validate)
    return found


# ==== A dense network with 2 hidden layers
#
# Layer 1 has J1 units that receive the inputs, layer 2 has J2 units that receive layer 1, and the output is a weighted sum of layer 2.
# Layer 1 is normalised as above (centred inputs and their covariance). Layer 2 receives activities that change at every step, so its means
# and variances are summed over the training points, as for the hidden nodes of a PhyKAN, and its error goes back with the formula at the top.
# The activities of both layers are kept for the backward part.
#
#     h1v, h2v    weighted sums, after normalisation: v      h1a, h2a    activities      h1d, h2d    slopes
#     q1          1 / sqrt(w' C w + floor) of layer 1       m2, q2      mean and 1 / sqrt(variance + floor) of layer 2

DEEP_FORWARD = '''float h1v[$j1][N], h1a[$j1][N], h1d[$j1][N];
        FOR(j, $j1) FOR(n, N) {
            float t = 0;
            FOR(i, INPUTS) t += w[$w1 + j * INPUTS + i] * in[i][n];
            $norm1
            h1v[j][n] = t;
            const float z = ${scale1}t + w[$b1 + j]; float a, d; $unit
            h1a[j][n] = a; h1d[j][n] = d;
        }
        float h2v[$j2][N], h2a[$j2][N], h2d[$j2][N];
        FOR(k, $j2) FOR(n, N) {
            float t = 0;
            FOR(j, $j1) t += w[$w2 + k * $j1 + j] * h1a[j][n];
            h2v[k][n] = t;
        }
        $moments2
        $norm2
        FOR(k, $j2) FOR(n, N) {
            const float z = ${scale2}h2v[k][n] + w[$b2 + k]; float a, d; $unit
            h2a[k][n] = a; h2d[k][n] = d;
        }
        FOR(n, N) { float t = 0; FOR(k, $j2) t += w[$c + k] * h2a[k][n]; out[n] = t; }'''

DEEP_MOMENTS = '''FOR(k, $j2) {
            float mean = 0, square = 0;
            FOR(n, N) mean += h2v[k][n];
            SUM(mean)
            mean /= TRAIN;
            FOR(n, N) { const float d = h2v[k][n] - mean; square += d * d; }
            SUM(square)
            m2[k] = mean;
            q2[k] = rsqrt(square / TRAIN + ${floor}f);
        }'''

DEEP_NORMALISE = 'FOR(k, $j2) FOR(n, N) h2v[k][n] = q2[k] * (h2v[k][n] - m2[k]);'

DEEP_BACKWARD = '''float e2[$j2][ROWS];
        FOR(k, $j2) {
            float gc = 0, gb = 0, gs = 0;
            FOR(n, ROWS) {
                const float e = error[n] * w[$c + k] * h2d[k][n];
                e2[k][n] = e; gc += error[n] * h2a[k][n]; gb += e; gs += e * h2v[k][n];
            }
            GRADIENT($c + k, gc) GRADIENT($b2 + k, gb) $gradient_scale2
            $through2
        }
        FOR(k, $j2) FOR(j, $j1) { float g = 0; FOR(n, ROWS) g += e2[k][n] * h1a[j][n]; GRADIENT($w2 + k * $j1 + j, g) }
        FOR(j, $j1) {
            float gb = 0, gs = 0, g[INPUTS];
            FOR(i, INPUTS) g[i] = 0;
            FOR(n, ROWS) {
                float e = 0;
                FOR(k, $j2) e += e2[k][n] * w[$w2 + k * $j1 + j];
                e *= h1d[j][n];
                gb += e; gs += e * h1v[j][n];
                FOR(i, INPUTS) g[i] += e * in[i][n];
            }
            GRADIENT($b1 + j, gb) $gradient_scale1
            FOR(i, INPUTS) { $first_gradient }
        }'''

# From the error of u = scale v + bias to the error of the sum z of layer 2 (formula at the top)
DEEP_THROUGH = '''{
                float mean = gb, along = gs;
                SUM(mean)
                SUM(along)
                mean /= TRAIN; along /= TRAIN;
                const float factor = $times2 q2[k];
                FOR(n, ROWS) e2[k][n] = factor * (e2[k][n] - mean - along * h2v[k][n]);
            }'''

# The first layer with normalisation: dE/dw = scale q (sum(e x) - q sum(e v) C w), as at the top
DEEP_FIRST = '''float along = 0;
                FOR(l, INPUTS) along += covariance[i][l] * w[$w1 + j * INPUTS + l];
                GRADIENT($w1 + j * INPUTS + i, $times1 q1[j] * (g[i] - q1[j] * gs * along))'''

DEEP_Q1 = '''SHARE(j, $j1) {
            float v = 0;
            FOR(i, INPUTS) FOR(l, INPUTS) v += w[$w1 + j * INPUTS + i] * covariance[i][l] * w[$w1 + j * INPUTS + l];
            q1[j] = rsqrt(v + ${floor}f);
        }
        SYNC;'''


def two_hidden_layers(network):
    """A dense network with 2 hidden layers. The positions of the weights follow Network.shapes."""
    (j1, j2), inputs = network.hidden, network.inputs
    normalised, trained = bool(network.normalised), network.normalised == 'batch'
    w1, b1 = 0, j1 * inputs
    s1 = b1 + j1
    w2 = s1 + j1 * trained
    b2 = w2 + j2 * j1
    s2 = b2 + j2
    c = s2 + j2 * trained
    assert c + j2 == network.parameters
    times1, times2 = (f'w[{s1} + j] *', f'w[{s2} + k] *') if trained else ('', '')
    names = dict(j1=j1, j2=j2, w1=w1, b1=b1, w2=w2, b2=b2, c=c, floor=VARIANCE_FLOOR, unit=UNIT[network.unit],
                 scale1=f'w[{s1} + j] * ' if trained else '', scale2=f'w[{s2} + k] * ' if trained else '',
                 norm1='t *= q1[j];' if normalised else '', norm2=fill(DEEP_NORMALISE, j2=j2) if normalised else '',
                 times1=times1, times2=times2,
                 gradient_scale1=f'GRADIENT({s1} + j, gs)' if trained else '', gradient_scale2=f'GRADIENT({s2} + k, gs)' if trained else '')
    moments = fill(DEEP_MOMENTS, **names) if normalised else ''
    forward = fill(DEEP_FORWARD, **names, moments2=moments)
    validate = fill(DEEP_FORWARD, **names, moments2='')
    first = fill(DEEP_FIRST, **names) if normalised else f'GRADIENT({w1} + j * INPUTS + i, g[i])'
    backward = fill(DEEP_BACKWARD, **names, through2=fill(DEEP_THROUGH, **names) if normalised else '', first_gradient=first)
    found = dict(constants=fill(INPUTS, inputs=inputs), shared='', prepare='', forward=forward, backward=backward, validate=validate)
    if normalised:
        found.update(shared=f'{SHARED} threadgroup float q1[{j1}], m2[{j2}], q2[{j2}];', setup=CENTRE, prepare=fill(DEEP_Q1, **names),
                     validate=lines([MOVE, validate]), measure=fill(MEASURE, forward=forward))
    return found
