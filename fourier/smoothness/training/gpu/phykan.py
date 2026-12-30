"""The parts of the GPU program for a PhyKAN. program.py explains what each part does.

ONE FILTER with gain g, low corner l and high corner h, receiving frequency f, responds with

    r = g f l / sqrt((h^2 + f^2) (l^2 + f^2))

and its derivatives are

    dr/dlog(l) =  r f^2 / (l^2 + f^2)
    dr/dlog(h) = -r h^2 / (h^2 + f^2)
    dr/dlog(f) =  r (h^2 / (h^2 + f^2) - f^2 / (l^2 + f^2))

NORMALISATION turns the sum z of a hidden node into u = SCALE (z - m) q, with m the mean of z over the training points
and q = 1 / sqrt(variance + floor). Both depend on every point, so an error e = dE/du goes back as

    dE/dz = SCALE q (e - mean(e) - u mean(e u) / SCALE^2)

The validation points use the m and q of the training points at the same weights.

NAMES in the program. Layers of connections are numbered from 0:

    z0[to][n]           sum arriving at a node, for point n (after normalisation: u)
    f1[to][n], df1      the frequency that this node sends on, and dlog(f1)/du
    e0[from][n]         error that has come back to a node
    m0[to], q0[to]      mean and 1 / sqrt(variance + floor) of the sum of a node
"""
import math

from smoothness.training.gpu.program import MEASURE, fill, lines, positions
from smoothness.networks import CLOCK, ENCODE_LOG_F0, ENCODE_LOG_SPAN, GAIN_LIMIT, LOG_F0, LOG_QSPAN, LOG_Q0, LOG_SPAN
from smoothness.networks import SCALE, VARIANCE_FLOOR, WIDTH

# Filters are numbered through all layers. Before OUTPUT they lead to a hidden node (gain up to HIDDEN); from OUTPUT
# on to the output, where the gain may reach MOST. A node sends on the frequency exp(ELOW + ESPAN s); corners are
# exp(LOW + SPAN s). low2 and high2 are the squares of the corners. dgain, dlow and dhigh are the derivatives of the
# gain, of log(low) and of -log(high) with respect to the raw weights.
CONSTANTS = """constant uint INPUTS = $inputs, FILTERS = $filters, OUTPUT = $output;
constant float MOST = ${most}f, HIDDEN = ${hidden}f;
constant float LOW = ${low}f, SPAN = ${span}f, ELOW = ${elow}f, ESPAN = ${espan}f, WARP = ${warp}f, SLOPE = ${slope}f;
struct Filter { float gain, low, low2, high2, dgain, dlow, dhigh; };"""

# From the raw weights to the gain and corners of every filter, once per step
PREPARE = """SHARE(j, FILTERS) {
            const float most = j < OUTPUT ? HIDDEN : MOST;                 // the largest gain
            const float3 s = 1 / (1 + exp(-SLOPE * float3(w[3*j], w[3*j+1], w[3*j+2]))),
                         ds = SLOPE * s * (1 - s);
            const float low = exp(LOW + SPAN * s.y), high = exp(LOW + SPAN * s.z);
            filters[j] = {most * (2 * s.x - 1), low, low * low, high * high,
                          most * 2 * ds.x, SPAN * ds.y, -SPAN * ds.z};
        }
        SYNC;"""

# ---- Forward

# The sum of the filter responses arriving at each node
SUM_FILTERS = """float z${layer}[$b][N];
        FOR(to, $b) FOR(n, N) z${layer}[to][n] = 0;
        FOR(from, $a) FOR(to, $b) FOR(k, $k) {
            const Filter c = filters[$first + (from * $b + to) * $k + k];
            const float scale = c.gain * c.low;
            FOR(n, N) {
                const float f = $incoming[from][n], f2 = f * f;
                z${layer}[to][n] += scale * f * rsqrt((c.high2 + f2) * (c.low2 + f2));
            }
        }"""

# Mean and variance of each sum over all training points
MOMENTS = """FOR(to, $b) {
            float mean = 0, square = 0;
            FOR(n, N) mean += z${layer}[to][n];
            SUM(mean)
            mean /= TRAIN;
            FOR(n, N) { const float d = z${layer}[to][n] - mean; square += d * d; }
            SUM(square)
            m${layer}[to] = mean;
            q${layer}[to] = rsqrt(square / TRAIN + ${floor}f);
        }"""

NORMALISE = """FOR(to, $b) FOR(n, N)
            z${layer}[to][n] = ${scale}f * q${layer}[to] * (z${layer}[to][n] - m${layer}[to]);"""

# The sigmoid of each node, straight to the frequency it sends on
NODES = """float f${next}[$b][N], df${next}[$b][N];
        FOR(to, $b) FOR(n, N) {
            const float s = 1 / (1 + exp(-SLOPE * z${layer}[to][n])),
                        u = WARP * exp(ELOW + ESPAN * s), warped = atan(u);
            f${next}[to][n] = warped / WARP;
            df${next}[to][n] = ESPAN * SLOPE * s * (1 - s) * u / (warped * (1 + u * u));
        }"""

# ---- Backward

START_ERRORS = """float e${previous}[$a][ROWS];
        FOR(from, $a) FOR(n, ROWS) e${previous}[from][n] = 0;"""

# The gradient of every filter. $collect passes the error on to the node before; the first layer has none.
FILTER_GRADIENTS = """FOR(from, $a) FOR(to, $b) FOR(k, $k) {
            const uint j = $first + (from * $b + to) * $k + k;
            const Filter c = filters[j];
            float3 g = 0;
            FOR(n, ROWS) {
                const float f = $incoming[from][n], f2 = f * f, h = c.high2 + f2, l = c.low2 + f2, q = rsqrt(h * l);
                // r: error times response, without the gain
                const float r = $outgoing * c.low * f * q, t = r * q * q;
                const float dl = t * h * f2, dh = t * l * c.high2;              // r f^2 / l and r h^2 / h, as above
                g += float3(r, dl, dh);
                $collect
            }
            g = simd_sum(g);
            if (lane == 0) {
                gradient[group][3*j] = g.x * c.dgain;
                gradient[group][3*j+1] = g.y * c.gain * c.dlow;
                gradient[group][3*j+2] = g.z * c.gain * c.dhigh;
            }
        }"""

COLLECT = "e${previous}[from][n] += c.gain * (dh - dl);"

# From the error of the frequency a node sends on to the error of its u
THROUGH_NODES = "FOR(from, $a) FOR(n, ROWS) e${previous}[from][n] *= df${layer}[from][n];"

# From the error of u to the error of the sum z (formula at the top)
THROUGH_NORMALISATION = """FOR(from, $a) {
            float mean = 0, along = 0;
            FOR(n, ROWS) { const float e = e${previous}[from][n]; mean += e; along += e * z${previous}[from][n]; }
            SUM(mean)
            SUM(along)
            mean /= TRAIN;
            along /= TRAIN * ${scale2}f;
            FOR(n, ROWS) e${previous}[from][n] = ${scale}f * q${previous}[from]
                                                 * (e${previous}[from][n] - mean - along * z${previous}[from][n]);
        }"""


# ---- The Q filter (Network.filter == 'q')
#
#     r = g / sqrt(1 + Q^2 D^2), with x = f / c, D = x - 1/x and P = x + 1/x, so that
#
#     dr/dlog(c) = r Q^2 D P / (1 + Q^2 D^2),   dr/dlog(Q) = -r Q^2 D^2 / (1 + Q^2 D^2),   dr/dlog(f) = -dr/dlog(c)
#
# dcentre and dq are the derivatives of log(c) and of -log(Q) with respect to the raw weights.

CONSTANTS_Q = """constant uint INPUTS = $inputs, FILTERS = $filters, OUTPUT = $output;
constant float MOST = ${most}f, HIDDEN = ${hidden}f;
constant float LOW = ${low}f, SPAN = ${span}f, ELOW = ${elow}f, ESPAN = ${espan}f, QLOW = ${qlow}f, QSPAN = ${qspan}f,
               WARP = ${warp}f, SLOPE = ${slope}f;
struct Filter { float gain, centre, q2, dgain, dcentre, dq; };"""

PREPARE_Q = """SHARE(j, FILTERS) {
            const float most = j < OUTPUT ? HIDDEN : MOST;                 // the largest gain
            const float3 s = 1 / (1 + exp(-SLOPE * float3(w[3*j], w[3*j+1], w[3*j+2]))),
                         ds = SLOPE * s * (1 - s);
            const float centre = exp(LOW + SPAN * s.y), q = exp(QLOW + QSPAN * s.z);
            filters[j] = {most * (2 * s.x - 1), centre, q * q, most * 2 * ds.x, SPAN * ds.y, -QSPAN * ds.z};
        }
        SYNC;"""

SUM_FILTERS_Q = """float z${layer}[$b][N];
        FOR(to, $b) FOR(n, N) z${layer}[to][n] = 0;
        FOR(from, $a) FOR(to, $b) FOR(k, $k) {
            const Filter c = filters[$first + (from * $b + to) * $k + k];
            FOR(n, N) {
                const float x = $incoming[from][n] / c.centre, D = x - 1 / x;
                z${layer}[to][n] += c.gain * rsqrt(1 + c.q2 * D * D);
            }
        }"""

FILTER_GRADIENTS_Q = """FOR(from, $a) FOR(to, $b) FOR(k, $k) {
            const uint j = $first + (from * $b + to) * $k + k;
            const Filter c = filters[j];
            float3 g = 0;
            FOR(n, ROWS) {
                const float x = $incoming[from][n] / c.centre, D = x - 1 / x, P = x + 1 / x,
                            S = 1 / (1 + c.q2 * D * D);
                // r: error times response, without the gain; t: r Q^2 D / (1 + Q^2 D^2)
                const float r = $outgoing * sqrt(S), t = r * c.q2 * D * S;
                const float dc = t * P, dq = t * D;                             // dr/dlog(c) and -dr/dlog(Q), as above
                g += float3(r, dc, dq);
                $collect
            }
            g = simd_sum(g);
            if (lane == 0) {
                gradient[group][3*j] = g.x * c.dgain;
                gradient[group][3*j+1] = g.y * c.gain * c.dcentre;
                gradient[group][3*j+2] = g.z * c.gain * c.dq;
            }
        }"""

COLLECT_Q = "e${previous}[from][n] -= c.gain * dc;"


def constants_of(network, first_filter):
    """The fixed numbers of the program. first_filter: number of the first filter of each layer."""
    ten = math.log(10)                                          # powers of 10 are written as powers of e
    return fill(CONSTANTS_Q if network.filter == "q" else CONSTANTS,
                inputs=network.inputs, filters=network.parameters // 3, output=first_filter[-1],
                most=float(network.output_gain), hidden=float(GAIN_LIMIT),
                low=ten * LOG_F0, span=ten * LOG_SPAN, elow=ten * ENCODE_LOG_F0, espan=ten * ENCODE_LOG_SPAN,
                qlow=ten * LOG_Q0, qspan=ten * LOG_QSPAN, warp=math.pi / CLOCK, slope=1 / WIDTH)


def parts(network):
    first_filter = [position // 3 for position in positions(network)]       # number of the first filter of each layer
    if network.filter == "q":
        prepare, sum_filters, filter_gradients, collect = PREPARE_Q, SUM_FILTERS_Q, FILTER_GRADIENTS_Q, COLLECT_Q
    else:
        prepare, sum_filters, filter_gradients, collect = PREPARE, SUM_FILTERS, FILTER_GRADIENTS, COLLECT
    shared = "threadgroup Filter filters[FILTERS];"
    forward, validate, backward = [], [], []
    last = len(network.filters) - 1

    for layer, (a, b, k, _) in enumerate(network.shapes):       # k filters from each of a nodes to each of b nodes
        names = dict(layer=layer, previous=layer - 1, next=layer + 1, a=a, b=b, k=k, first=first_filter[layer],
                     incoming="in" if layer == 0 else f"f{layer}",
                     outgoing="error[n]" if layer == last else f"e{layer}[to][n]",
                     scale=SCALE, scale2=SCALE ** 2, floor=VARIANCE_FLOOR)

        # Forward. The validation points do the same, except that they do not change the means and variances.
        sums = fill(sum_filters, **names)
        forward.append(sums)
        validate.append(sums)
        if layer == last:
            rest = [f"FOR(n, N) out[n] = z{layer}[0][n];"]
        elif network.normalised:
            shared += f" float m{layer}[{b}], q{layer}[{b}];"
            forward.append(fill(MOMENTS, **names))
            rest = [fill(NORMALISE, **names), fill(NODES, **names)]
        else:
            rest = [fill(NODES, **names)]
        forward += rest
        validate += rest

        # Backward: the last layer comes first, so each layer is placed before the ones already there
        if layer == 0:
            steps = [fill(filter_gradients, collect="", **names)]
        else:
            steps = [fill(START_ERRORS, **names),
                     fill(filter_gradients, collect=fill(collect, **names), **names),
                     fill(THROUGH_NODES, **names)]
            if network.normalised:
                steps.append(fill(THROUGH_NORMALISATION, **names))
        backward = steps + backward

    found = dict(constants=constants_of(network, first_filter), shared=shared, prepare=prepare, forward=lines(forward),
                 backward=lines(backward), validate=lines(validate))
    if network.normalised:
        found["measure"] = fill(MEASURE, forward=found["forward"])
    return found
