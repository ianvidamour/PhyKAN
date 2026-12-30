"""The parts of the GPU program for dense and additive networks. program.py explains what each part does.

NORMALISATION. The weighted sum z of a unit becomes v = (z - m) q, with m its mean over the training points and
q = 1 / sqrt(variance + floor). The unit receives u = scale v + bias; the scale is 1 unless it is trained. An error
e = dE/du goes back as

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

# Activity a and slope d of a unit that receives z. $s is the name of the sigmoid in the program.
UNIT = {
    "sigmoid": "const float $s = 1 / (1 + exp(-z)); a = $s; d = $s * (1 - $s);",
    "silu": "const float $s = 1 / (1 + exp(-z)); a = z * $s; d = $s * (1 + z * (1 - $s));",
    "relu": "a = max(z, 0.0f); d = z > 0 ? 1.0f : 0.0f;"}

INPUTS = "constant uint INPUTS = $inputs;"

# ---- Normalisation of the first layer

SHARED = "threadgroup float centre[INPUTS], covariance[INPUTS][INPUTS];"

# Once at the beginning: subtract the mean of each input, and work out the covariance
CENTRE = """FOR(i, INPUTS) {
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
    SYNC;"""

# The validation points are moved by the same amount
MOVE = "FOR(i, INPUTS) FOR(n, N) in[i][n] -= centre[i];"


# ==== The units

UNITS_FORWARD = "FOR(j, $units) FOR(n, N) { $evaluate out[n] += w[$out + j] * a; }"

UNITS_BACKWARD = """FOR(j, $units) {
            float $sums, gbias = 0, gout = 0;
            FOR(n, ROWS) {
                $evaluate
                const float e = error[n] * w[$out + j] * d;
                $collect gbias += e; gout += error[n] * a;
            }
            $store GRADIENT($bias + j, gbias) GRADIENT($out + j, gout)
        }"""


# ---- The node after the sum of an additive network, and the units after it (Network.after)
#
#     u = SCALE (z - m) q,  s = sigmoid(u / WIDTH),  and then for each unit
#     v = w (s - ms) qk,    a = unit(scale v + bias),    out = sum of c a
#
# The means m and ms and the variances are over the training points. $moments is left out for the validation points.
# Without normalisation of the units, v = w s: the same formulas with ms = 0, its variance 0 and qk = 1. The sum z is
# always normalised.

NODE_FORWARD = """float u[N], s[N];
        $moments_z
        FOR(n, N) { u[n] = ${scale}f * node[1] * (out[n] - node[0]); s[n] = 1 / (1 + exp(-${slope}f * u[n])); }
        $moments_s
        FOR(n, N) out[n] = 0;
        FOR(j, $units) { $constants FOR(n, N) { $evaluate out[n] += w[$out + j] * a; } }"""

MOMENTS_Z = """{
            float mean = 0, square = 0;
            FOR(n, N) mean += out[n];
            SUM(mean)
            mean /= TRAIN;
            FOR(n, N) { const float d = out[n] - mean; square += d * d; }
            SUM(square)
            node[0] = mean; node[1] = rsqrt(square / TRAIN + ${floor}f);
        }"""

MOMENTS_S = """{
            float mean = 0, square = 0;
            FOR(n, N) mean += s[n];
            SUM(mean)
            mean /= TRAIN;
            FOR(n, N) { const float d = s[n] - mean; square += d * d; }
            SUM(square)
            node[2] = mean; node[3] = square / TRAIN;
        }"""

# From the error of the output to the gradients of these units, and to the error of the sum z
NODE_BACKWARD = """{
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
        }"""


def activity_of(unit, sigmoid="s"):
    """The activity and slope of a unit, as program text. sigmoid: the name of the sigmoid in the program."""
    return fill(UNIT[unit], s=sigmoid)


def node_parts(network, at, units, mark=""):
    """Forward for the training points, forward for the validation points, and backward.

    at      position of the weights of these units
    mark    added to the names u, s and node, so that a second node after the first has its own (Network.after)
    """
    # Positions: weights, biases, (scales,) output weights
    bias = at + units
    if network.trained_scale:
        scale = bias + units
        out = scale + units
        times = f"w[{scale} + j]"
        gradient_scale = f"GRADIENT({scale} + j, gscale)"
    else:
        out = bias + units
        times = "1.0f"
        gradient_scale = ""
    if network.normalised:
        root = f"rsqrt(w[{at} + j] * w[{at} + j] * node[3] + {VARIANCE_FLOOR}f)"
        moments_s = MOMENTS_S
        spread = "mean /= TRAIN; along /= TRAIN;"
    else:
        root = "1.0f"
        moments_s = "node[2] = 0; node[3] = 0;"
        spread = "mean = 0; along = 0;"
    constants = f"const float qk = {root}, times = {times}, factor = times * qk * w[{at} + j];"
    evaluate = (f"const float v = qk * w[{at} + j] * (s[n] - node[2]), z = times * v + w[{bias} + j]; "
                f"float a, d; {activity_of(network.unit, sigmoid='r')}")            # s is already the name of the node

    names = dict(units=units, at=at, bias=bias, out=out, constants=constants, evaluate=evaluate, scale=SCALE,
                 scale2=SCALE ** 2, slope=1 / WIDTH, gradient_scale=gradient_scale, spread=spread)
    moments_z = fill(MOMENTS_Z, floor=VARIANCE_FLOOR)
    forward = fill(NODE_FORWARD, **names, moments_z=moments_z, moments_s=moments_s)
    validate = fill(NODE_FORWARD, **names, moments_z="", moments_s="")
    backward = fill(NODE_BACKWARD, **names)
    return add_mark(forward, mark), add_mark(validate, mark), add_mark(backward, mark)


def add_mark(text, mark):
    """node[ becomes node2[ and so on, for the arrays node, s and u."""
    return re.sub(r"\b(node|s|u)\[", rf"\g<1>{mark}[", text)


def block_parts(network, number, inputs, at):
    """The units that receive the same inputs: the text for `prepare`, `forward` and `backward`, and the position after
    their last weight.

    number  of the block: 0, 1, ...
    inputs  the inputs that the units receive
    at      position of the first weight of the block

    The units are evaluated twice, once forward and once backward: this is faster than storing them. The inputs of a
    block are written out one by one (g0, g1, ... are their sums), so that they stay in the fastest memory."""
    units, k = network.hidden[0], len(inputs)
    # Positions: weights, biases, (scales,) output weights
    bias = at + units * k
    scale = bias + units
    out = scale + units if network.trained_scale else scale

    weight, terms, sums, collect = {}, [], [], []
    for place, i in enumerate(inputs):
        weight[i] = f"w[{at + place} + j * {k}]"
        terms.append(f"{weight[i]} * in[{i}][n]")
        sums.append(f"g{i} = 0")
        collect.append(f"g{i} += e * in[{i}][n];")
    total = " + ".join(terms)                                                   # w'x
    activity = f"float a, d; {activity_of(network.unit)}"

    prepare, gradient = [], {}
    if network.normalised:
        q = f"q[{number * units} + j]"
        times = f"w[{scale} + j] * " if network.trained_scale else ""
        evaluate = f"const float v = {q} * ({total}), z = {times}v + w[{bias} + j]; {activity}"
        variance = []                                                           # w' C w
        for i in inputs:
            along = " + ".join(f"covariance[{i}][{l}] * {weight[l]}" for l in inputs)               # C w
            variance.append(f"{weight[i]} * ({along})")
            gradient[i] = f"{times}{q} * (g{i} - {q} * gscale * ({along}))"
        prepare.append(f"SHARE(j, {units}) {q} = rsqrt({' + '.join(variance)} + {VARIANCE_FLOOR}f);")
        sums.append("gscale = 0")
        collect.append("gscale += e * v;")
    else:
        evaluate = f"const float z = w[{bias} + j] + {total}; {activity}"
        for i in inputs:
            gradient[i] = f"g{i}"

    store = []
    for place, i in enumerate(inputs):
        store.append(f"GRADIENT({at + place} + j * {k}, {gradient[i]})")
    if network.trained_scale:
        store.append(f"GRADIENT({scale} + j, gscale)")
    names = dict(units=units, bias=bias, out=out, evaluate=evaluate, sums=", ".join(sums), collect=" ".join(collect),
                 store=" ".join(store))
    return prepare, fill(UNITS_FORWARD, **names), fill(UNITS_BACKWARD, **names), out + units


def one_hidden_layer(network):
    """An additive network has one block of units for each input. A dense network is a single block that receives all
    inputs."""
    if network.family == "additive":
        blocks = [[i] for i in range(network.inputs)]
    else:
        blocks = [list(range(network.inputs))]
    prepare, forward, backward = [], ["FOR(n, N) out[n] = 0;"], []
    at = 0                                                      # where the weights of the next block start
    for number, inputs in enumerate(blocks):
        block_prepare, block_forward, block_backward, at = block_parts(network, number, inputs, at)
        prepare += block_prepare
        forward.append(block_forward)
        backward.append(block_backward)

    validate = list(forward)
    node_arrays = ""
    for stage, units in enumerate(network.after):               # sum -> node -> units -> sum ...
        mark = "" if stage == 0 else str(stage + 1)             # node, node2, ...
        node_forward, node_validate, node_backward = node_parts(network, at, units, mark)
        forward.append(node_forward)
        validate.append(node_validate)
        backward.insert(0, node_backward)                       # the way back starts at the last units
        node_arrays += f" threadgroup float node{mark}[4];"
        at += units * (4 if network.trained_scale else 3)

    found = dict(constants=fill(INPUTS, inputs=network.inputs), shared=node_arrays, prepare="", forward=lines(forward),
                 validate=lines(validate), backward=lines(backward))
    if network.normalised:
        found["shared"] = f"{SHARED} threadgroup float q[{network.hidden[0] * len(blocks)}];" + node_arrays
        found["setup"] = CENTRE
        found["prepare"] = lines(prepare + ["SYNC;"])
        found["validate"] = lines([MOVE] + validate)
    if network.after:
        found["measure"] = fill(MEASURE, forward=found["forward"])
    return found


# ==== A dense network with 2 hidden layers
#
# Layer 1 has J1 units that receive the inputs, layer 2 has J2 units that receive layer 1, and the output is a
# weighted sum of layer 2. Layer 1 is normalised as above (centred inputs and their covariance). Layer 2 receives
# activities that change at every step, so its means and variances are summed over the training points, as for the
# hidden nodes of a PhyKAN, and its error goes back with the formula at the top. The activities of both layers are
# kept for the backward part.
#
#     h1v, h2v    weighted sums, after normalisation: v      h1a, h2a    activities      h1d, h2d    slopes
#     q1          1 / sqrt(w' C w + floor) of layer 1       m2, q2      mean and 1 / sqrt(variance + floor) of layer 2

DEEP_FORWARD = """float h1v[$j1][N], h1a[$j1][N], h1d[$j1][N];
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
        FOR(n, N) { float t = 0; FOR(k, $j2) t += w[$c + k] * h2a[k][n]; out[n] = t; }"""

DEEP_MOMENTS = """FOR(k, $j2) {
            float mean = 0, square = 0;
            FOR(n, N) mean += h2v[k][n];
            SUM(mean)
            mean /= TRAIN;
            FOR(n, N) { const float d = h2v[k][n] - mean; square += d * d; }
            SUM(square)
            m2[k] = mean;
            q2[k] = rsqrt(square / TRAIN + ${floor}f);
        }"""

DEEP_NORMALISE = "FOR(k, $j2) FOR(n, N) h2v[k][n] = q2[k] * (h2v[k][n] - m2[k]);"

DEEP_BACKWARD = """float e2[$j2][ROWS];
        FOR(k, $j2) {
            float gc = 0, gb = 0, gs = 0;
            FOR(n, ROWS) {
                const float e = error[n] * w[$c + k] * h2d[k][n];
                e2[k][n] = e; gc += error[n] * h2a[k][n]; gb += e; gs += e * h2v[k][n];
            }
            GRADIENT($c + k, gc) GRADIENT($b2 + k, gb) $gradient_scale2
            $through2
        }
        FOR(k, $j2) FOR(j, $j1) {
            float g = 0;
            FOR(n, ROWS) g += e2[k][n] * h1a[j][n];
            GRADIENT($w2 + k * $j1 + j, g)
        }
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
        }"""

# From the error of u = scale v + bias to the error of the sum z of layer 2 (formula at the top)
DEEP_THROUGH = """{
                float mean = gb, along = gs;
                SUM(mean)
                SUM(along)
                mean /= TRAIN; along /= TRAIN;
                const float factor = ${scale2}q2[k];
                FOR(n, ROWS) e2[k][n] = factor * (e2[k][n] - mean - along * h2v[k][n]);
            }"""

# The first layer with normalisation: dE/dw = scale q (sum(e x) - q sum(e v) C w), as at the top
DEEP_FIRST = """float along = 0;
                FOR(l, INPUTS) along += covariance[i][l] * w[$w1 + j * INPUTS + l];
                GRADIENT($w1 + j * INPUTS + i, ${scale1}q1[j] * (g[i] - q1[j] * gs * along))"""

DEEP_Q1 = """SHARE(j, $j1) {
            float v = 0;
            FOR(i, INPUTS) FOR(l, INPUTS) v += w[$w1 + j * INPUTS + i] * covariance[i][l] * w[$w1 + j * INPUTS + l];
            q1[j] = rsqrt(v + ${floor}f);
        }
        SYNC;"""


def two_hidden_layers(network):
    """A dense network with 2 hidden layers. The positions of the weights follow Network.shapes."""
    (j1, j2), inputs = network.hidden, network.inputs
    # Positions, layer by layer: weights w, biases b, (scales s); then the output weights c
    w1 = 0
    b1 = w1 + j1 * inputs
    s1 = b1 + j1
    w2 = s1 + j1 if network.trained_scale else s1
    b2 = w2 + j2 * j1
    s2 = b2 + j2
    c = s2 + j2 if network.trained_scale else s2
    assert c + j2 == network.parameters

    names = dict(j1=j1, j2=j2, w1=w1, b1=b1, w2=w2, b2=b2, c=c, floor=VARIANCE_FLOOR, unit=activity_of(network.unit))
    if network.trained_scale:
        names.update(scale1=f"w[{s1} + j] * ", scale2=f"w[{s2} + k] * ",
                     gradient_scale1=f"GRADIENT({s1} + j, gs)", gradient_scale2=f"GRADIENT({s2} + k, gs)")
    else:
        names.update(scale1="", scale2="", gradient_scale1="", gradient_scale2="")
    if network.normalised:
        names.update(norm1="t *= q1[j];", norm2=fill(DEEP_NORMALISE, j2=j2))
        moments = fill(DEEP_MOMENTS, **names)
        through = fill(DEEP_THROUGH, **names)
        first_gradient = fill(DEEP_FIRST, **names)
    else:
        names.update(norm1="", norm2="")
        moments, through = "", ""
        first_gradient = f"GRADIENT({w1} + j * INPUTS + i, g[i])"

    forward = fill(DEEP_FORWARD, **names, moments2=moments)
    validate = fill(DEEP_FORWARD, **names, moments2="")
    backward = fill(DEEP_BACKWARD, **names, through2=through, first_gradient=first_gradient)
    found = dict(constants=fill(INPUTS, inputs=inputs), shared="", prepare="", forward=forward, backward=backward,
                 validate=validate)
    if network.normalised:
        found["shared"] = f"{SHARED} threadgroup float q1[{j1}], m2[{j2}], q2[{j2}];"
        found["setup"] = CENTRE
        found["prepare"] = fill(DEEP_Q1, **names)
        found["validate"] = lines([MOVE, validate])
        found["measure"] = fill(MEASURE, forward=forward)
    return found
