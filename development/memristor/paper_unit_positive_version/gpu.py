"""The program that trains the memristor networks on the graphics chip of an Apple computer.

It is the program of the Fourier study (fourier/smoothness/training/gpu/): the same frame, the same normalisation. Only
the pieces that contain the curve are new, and they are here. With the names of circuit.py, one curve with gain g, shift
b and state s, receiving x, responds with

    r = g (RISE (x - b) - height omega(z)),   z = start + steepness (x - b)

The slope of omega is o = omega / (1 + omega), so the derivatives of r / g are

    by x         RISE - height steepness o
    by b         the same with the opposite sign
    by s         -height' omega - height o (start' + steepness' (x - b))       ' : derivative by the state
"""
from common.phykan import GAIN_LIMIT
from development.memristor.paper_unit.circuit import CURRENT, LOWEST, RESISTANCE, RISE, SHARPNESS, R
from smoothness.networks import SCALE, VARIANCE_FLOOR, WIDTH
from smoothness.training import BETA1, BETA2, EPSILON
from smoothness.training.gpu.phykan import (MOMENTS, NORMALISE, START_ERRORS, THROUGH_NODES,
                                            THROUGH_NORMALISATION)
from smoothness.training.gpu.program import FRAME, MEASURE, fill, lines, positions

# Curves are numbered through all layers. From OUTPUT on they lead to the output, where the gain may reach MOST.
CONSTANTS = """constant uint INPUTS = $inputs, CURVES = $curves, OUTPUT = $output;
constant float MOST = ${most}f, HIDDEN = ${hidden}f, SLOPE = ${slope}f, RISE = ${rise}f;
struct Curve { float gain, shift, height, start, steep, dgain, dshift, dstate, dheight, dstart, dsteep; };
inline float omega(float z) {                       // as circuit.omega; two steps are enough in single precision
    z = max(z, ${lowest}f);
    float w = z > 1 ? z - log(z) : (z > -3 ? log(1 + exp(z)) : exp(z));
    for (int i = 0; i < 2; i++) {
        const float rest = z - w - log(w), a = 2 * (1 + w) * (1 + w + 2.0f / 3 * rest);
        w *= 1 + rest / (1 + w) * (a - rest) / (a - 2 * rest);
    }
    return w;
}"""

# From the raw weights to the numbers of every curve, once per step (circuit.corner)
PREPARE = """SHARE(j, CURVES) {
            const float most = j < OUTPUT ? HIDDEN : MOST;                 // the largest gain
            const float3 s = 1 / (1 + exp(-SLOPE * float3(w[3*j], w[3*j+1], w[3*j+2]))),
                         ds = SLOPE * s * (1 - s);
            const float current = ${current0}f + ${dcurrent}f * s.z, alpha = ${alpha0}f + ${dalpha}f * s.z,
                        series = ${rise_r}f + ${resistance0}f + ${dresistance}f * s.z, k = alpha * series,
                        dk = ${dalpha}f * series + alpha * ${dresistance}f, height = ${rise_r}f / k;
            curves[j] = {most * (2 * s.x - 1), ${shift0}f + ${dshift}f * s.y, height, log(k * current),
                         alpha * (1 + RISE), most * 2 * ds.x, ${dshift}f * ds.y, ds.z,
                         -height * dk / k, dk / k + ${dcurrent}f / current, ${dalpha}f * (1 + RISE)};
        }
        SYNC;"""

# What a curve receives. With positive voltages, every second curve of a layer receives 1 - x (networks.voltages); the
# derivative by x then changes sign.
RECEIVED = "$incoming[from][n]"
RECEIVED_POSITIVE = "(((from * $b + to) * $k + k) % 2 ? 1 - $incoming[from][n] : $incoming[from][n])"

# The sum of the curves arriving at each node
SUM_CURVES = """float z${layer}[$b][N];
        FOR(to, $b) FOR(n, N) z${layer}[to][n] = 0;
        FOR(from, $a) FOR(to, $b) FOR(k, $k) {
            const Curve c = curves[$first + (from * $b + to) * $k + k];
            FOR(n, N) {
                const float v = $received - c.shift;
                z${layer}[to][n] += c.gain * (RISE * v - c.height * omega(c.start + c.steep * v));
            }
        }"""

# The sigmoid of each node
NODES = """float f${next}[$b][N], df${next}[$b][N];
        FOR(to, $b) FOR(n, N) {
            const float s = 1 / (1 + exp(-SLOPE * z${layer}[to][n]));
            f${next}[to][n] = s;
            df${next}[to][n] = SLOPE * s * (1 - s);
        }"""

# The gradient of every curve. $collect passes the error on to the node before; the first layer has none.
GRADIENTS = """FOR(from, $a) FOR(to, $b) FOR(k, $k) {
            const uint j = $first + (from * $b + to) * $k + k;
            const Curve c = curves[j];
            float3 g = 0;
            FOR(n, ROWS) {
                const float v = $received - c.shift, z = c.start + c.steep * v, o = omega(z),
                            slope = z > ${lowest}f ? o / (1 + o) : 0, e = $outgoing,
                            dv = e * (RISE - c.height * c.steep * slope);
                g += float3(e * (RISE * v - c.height * o), -dv,
                            -e * (c.dheight * o + c.height * slope * (c.dstart + c.dsteep * v)));
                $collect
            }
            g = simd_sum(g);
            if (lane == 0) {
                gradient[group][3*j] = g.x * c.dgain;
                gradient[group][3*j+1] = g.y * c.gain * c.dshift;
                gradient[group][3*j+2] = g.z * c.gain * c.dstate;
            }
        }"""

COLLECT = "e${previous}[from][n] += c.gain * dv;"
COLLECT_POSITIVE = "e${previous}[from][n] += (((from * $b + to) * $k + k) % 2 ? -c.gain : c.gain) * dv;"


def number(value):
    """Written so that Metal reads it as a number with a decimal point."""
    return repr(float(value))


def write_program(network, threads, train, validation):
    """The complete program, as text (as smoothness.training.gpu.program.write_program)."""
    first_curve = [position // 3 for position in positions(network)]    # number of the first curve of each layer
    shapes, last = network.without_bias.shapes, len(network.filters) - 1
    lowest, highest = network.shift_limits
    received = RECEIVED_POSITIVE if network.positive else RECEIVED
    collect = COLLECT_POSITIVE if network.positive else COLLECT
    bias = network.parameters - 1                                       # the last weight
    values = dict(current0=CURRENT[0], dcurrent=CURRENT[1] - CURRENT[0], alpha0=SHARPNESS[0],
                  dalpha=SHARPNESS[1] - SHARPNESS[0], resistance0=RESISTANCE[0],
                  dresistance=RESISTANCE[1] - RESISTANCE[0], rise_r=RISE * R, shift0=lowest,
                  dshift=highest - lowest)
    prepare = fill(PREPARE, **{name: number(value) for name, value in values.items()})
    constants = fill(CONSTANTS, inputs=network.inputs, curves=bias // 3, output=first_curve[last],
                     most=number(network.output_gain), hidden=number(GAIN_LIMIT), slope=number(1 / WIDTH),
                     rise=number(RISE), lowest=number(LOWEST))
    shared = "threadgroup Curve curves[CURVES];"
    forward, validate, backward = [], [], []
    for layer, (a, b, k, _) in enumerate(shapes):
        names = dict(layer=layer, previous=layer - 1, next=layer + 1, a=a, b=b, k=k, first=first_curve[layer],
                     incoming="in" if layer == 0 else f"f{layer}", lowest=number(LOWEST),
                     outgoing="error[n]" if layer == last else f"e{layer}[to][n]",
                     scale=SCALE, scale2=SCALE ** 2, floor=VARIANCE_FLOOR)
        names["received"] = fill(received, **names)
        sums = fill(SUM_CURVES, **names)
        forward.append(sums)
        validate.append(sums)
        if layer == last:
            rest = [f"FOR(n, N) out[n] = z{layer}[0][n] + w[{bias}];"]
        else:
            shared += f" float m{layer}[{b}], q{layer}[{b}];"
            forward.append(fill(MOMENTS, **names))
            rest = [fill(NORMALISE, **names), fill(NODES, **names)]
        forward += rest
        validate += rest
        if layer == 0:
            steps = [fill(GRADIENTS, collect="", **names)]
        else:
            steps = [fill(START_ERRORS, **names), fill(GRADIENTS, collect=fill(collect, **names), **names),
                     fill(THROUGH_NODES, **names), fill(THROUGH_NORMALISATION, **names)]
        backward = steps + backward
    backward.insert(0, f"{{ float g = 0; FOR(n, ROWS) g += error[n]; GRADIENT({bias}, g) }}")
    forward = lines(forward)
    return fill(FRAME[FRAME.index("#include"):], parameters=network.parameters, threads=threads, train=train,
                validation=validation, one_minus_beta1=1 - BETA1, one_minus_beta2=1 - BETA2, epsilon=EPSILON,
                constants=constants, shared=shared, setup="", prepare=prepare, forward=forward,
                backward=lines(backward), validate=lines(validate),
                measure=fill(MEASURE, forward=forward) if network.normalised else "")
