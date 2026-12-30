// One PPO training cycle (a rollout, then ten passes) for any actor that common/network.py builds:
// PhyKAN or MLP, any shape, any normalisation. It follows common/ppo.py step by step; the
// checks compare the two. The task comes from the experiment folder, included at build time
// (build.sh: -include <experiment>/<task>.hpp), so this file holds no task.
//
// Actor description, passed by bridge.py:
//   spec[0] network      0 = PhyKAN, 1 = MLP
//   spec[1] depth        number of hidden layers L
//   spec[2] filters      PhyKAN filters per edge K
//   spec[3] normalisation 0 = none, 1 = fixed scale, 2 = learned scale (batch norm), 3 = the mean only (no scale)
//   spec[4] learn_shift  beta learned
//   spec[5] hidden_bias  MLP hidden layers have biases (only without normalisation)
//   spec[6] output_bias  PhyKAN scalar added to the output
//   spec[7] activation   MLP: 0 = SiLU, 1 = ReLU, 2 = logistic sigmoid
//   spec[8]              PhyKAN output edges' gain limit, in thousandths (1500: +-1.5, as every other edge)
//   spec[9]              PhyKAN filter: 0 = corner filter (paper), 1 = Q filter (common/phykan.py)
//   spec[10 ...]         layer sizes: inputs, L hidden widths, outputs (1)
//   scale                the fixed scale (normalisation 1); 1 with the mean only (normalisation 3)
// A network with no hidden layer (depth 0) and a normalisation subtracts the mean of its output sum instead
// (common/network.py, common/CENTRING.md); its one stored moment follows those of the hidden units.
// Parameter order, as PyTorch lists network.py's parameters: PhyKAN output bias (if any), hidden
// layers, normalisations (gamma, beta), output layer; then log sigma; then the critic (SiLU 4-W-W-1).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
namespace {
// M: largest rollout. B: minibatch. W: width of the critic's hidden layers (CRITIC_WIDTH, set by build.sh).
// C: number of critic parameters (4-W-W-1: weights and biases of three layers).
#ifndef CRITIC_WIDTH
#define CRITIC_WIDTH 64
#endif
constexpr int M = 1024, B = 64, W = CRITIC_WIDTH, C = 4 * W + W + W * W + W + W + 1;
// eps: added to the batch variance. clock_hz: the FPAA clock warp 4e6 / pi (common/phykan.py, _WARP).
constexpr double eps = 1e-5, ln10 = 2.302585092994045684, clock_hz = 4e6 / 3.14159265358979323846;
inline double sq(double v) { return v * v; }
// e^x from additions, multiplications and bit operations only, so that the compiler can compute
// several at once (4 or 8 per instruction) inside loops; the library exp computes one at a time.
// x = k ln2 + r with k an integer and |r| <= ln2 / 2; e^x = 2^k e^r. e^r from its Taylor series to
// r^13 (remainder below 2e-17 of the result); 2^k written directly into the exponent bits.
// Accuracy: within a few units in the last place of exp. Valid for -708 <= x <= 709; x is clamped there.
inline double vexp(double x) {
    x = x < -708. ? -708. : (x > 709. ? 709. : x);
    constexpr double shift = 6755399441055744.0;             // 1.5 * 2^52: adding it rounds to an integer
    constexpr double ln2_hi = 0.693147180369123816490, ln2_lo = 1.90821492927058770002e-10;
    const double t = x * 1.4426950408889634074 + shift;      // k + shift; k sits in the low bits of t
    const double k = t - shift;
    const double r = (x - k * ln2_hi) - k * ln2_lo;
    double q = 1. / 6227020800.;                             // 1/13!
    q = q * r + 1. / 479001600.;  q = q * r + 1. / 39916800.; q = q * r + 1. / 3628800.;
    q = q * r + 1. / 362880.;     q = q * r + 1. / 40320.;    q = q * r + 1. / 5040.;
    q = q * r + 1. / 720.;        q = q * r + 1. / 120.;      q = q * r + 1. / 24.;
    q = q * r + 1. / 6.;          q = q * r + .5;             q = q * r + 1.;
    q = q * r + 1.;
    const int64_t ki = __builtin_bit_cast(int64_t, t) - __builtin_bit_cast(int64_t, shift);
    return q * __builtin_bit_cast(double, (ki + 1023) << 52);
}
inline double logistic(double z) { return 1. / (1. + vexp(-z)); }
// Frequency presented to the filters for an activity in [0, 1]; jac = d frequency / d activity.
inline double frequency(double activity, double *jac = nullptr) {
    const double t = exp(ln10 * (3.65 + 1.5 * activity)) / clock_hz;
    if (jac) *jac = clock_hz * 1.5 * ln10 * t / (1 + t * t);
    return clock_hz * atan(t);
}
struct Stats { double mean, var; };
Stats moments(const double *v, int n, int stride) {
    double a = 0, b = 0;
    for (int i = 0; i < n; i++) a += v[i * stride];
    a /= n;
    for (int i = 0; i < n; i++) b += sq(v[i * stride] - a);
    return {a, b / n};
}
// One band-pass filter: gain * |high-pass| * |low-pass| at frequency nu.
// low, l2: low-pass corner and its square; h2: square of the high-pass corner;
// dg, dlogl, dlogh: derivatives of gain, log low corner and log high corner by the raw parameters.
struct Filter {
    double gain, low, h2, l2, dg, dlogl, dlogh;
    void load(const double *p, double limit) {    // limit: the physical gain ranges over +-limit
        double g = logistic(2 * p[0]), l = logistic(2 * p[1]), h = logistic(2 * p[2]);
        gain = 2 * limit * (g - .5); low = exp(ln10 * (3.65 + 1.9 * l)); l2 = low * low;
        h2 = sq(exp(ln10 * (3.65 + 1.9 * h)));
        dg = 4 * limit * g * (1 - g); dlogl = 3.8 * ln10 * l * (1 - l); dlogh = 3.8 * ln10 * h * (1 - h);
    }
    double value(double nu) const { return gain * low * nu / sqrt((nu * nu + h2) * (nu * nu + l2)); }
    // Adds the raw-parameter gradient to d[0..2]; returns d value / d nu times dz.
    double backward(double nu, double dz, double *d) const {
        const double xx = nu * nu, a = h2 / (xx + h2), b = xx / (xx + l2);
        const double base = dz * low * nu / sqrt((xx + h2) * (xx + l2));
        d[0] += base * dg; d[1] += base * gain * b * dlogl; d[2] -= base * gain * a * dlogh;
        return base * gain * (a - b) / nu;
    }
};

// The Q filter (common/phykan.py): gain / sqrt(1 + Q^2 D^2), x = nu / c, D = x - 1/x, P = x + 1/x, with the centre
// c = 10^(3.65 + 1.9 l) and the sharpness Q = 10^(-1 + 2 h). dlogc, dlogq: derivatives of log c and log Q by the raw
// parameters. dr/dlog c = r Q^2 D P / (1 + Q^2 D^2), dr/dlog Q = -r Q^2 D^2 / (1 + Q^2 D^2), dr/dlog nu = -dr/dlog c.
// A struct of its own, so that the code of the corner filter, and its rounding, stay as they were.
struct QFilter {
    double gain, centre, q2, dg, dlogc, dlogq;
    void load(const double *p, double limit) {    // limit: the physical gain ranges over +-limit
        double g = logistic(2 * p[0]), l = logistic(2 * p[1]), h = logistic(2 * p[2]);
        gain = 2 * limit * (g - .5); centre = exp(ln10 * (3.65 + 1.9 * l)); q2 = sq(exp(ln10 * (-1 + 2 * h)));
        dg = 4 * limit * g * (1 - g); dlogc = 3.8 * ln10 * l * (1 - l); dlogq = 4 * ln10 * h * (1 - h);
    }
    double value(double nu) const { const double x = nu / centre, D = x - 1 / x; return gain / sqrt(1 + q2 * D * D); }
    // Adds the raw-parameter gradient to d[0..2]; returns d value / d nu times dz.
    double backward(double nu, double dz, double *d) const {
        const double x = nu / centre, D = x - 1 / x, P = x + 1 / x, S = 1 / (1 + q2 * D * D), base = dz * sqrt(S);
        const double t = gain * base * q2 * D * S;               // dz times gain times r Q^2 D / (1 + Q^2 D^2)
        d[0] += base * dg; d[1] += t * P * dlogc; d[2] -= t * D * dlogq;
        return -t * P / nu;
    }
};

struct Spec {
    int network, depth, filters, norm, learn_shift, hidden_bias, output_bias, activation, q_filter;
    vector<int> sizes;
    double scale, out_limit;
    Spec(const int *s, double fixed_scale) : network(s[0]), depth(s[1]), filters(s[2]), norm(s[3]),
        learn_shift(s[4]), hidden_bias(s[5]), output_bias(s[6]), activation(s[7]), q_filter(s[9]),
        sizes(s + 10, s + 10 + s[1] + 2), scale(fixed_scale), out_limit(s[8] / 1000.) {}
    bool phykan() const { return network == 0; }
    // No hidden layer: the output sum is centred (its mean subtracted, no scale).
    bool centred_output() const { return depth == 0 && norm != 0; }
    // The mean only: the sum is not divided by its spread.
    bool mean_only() const { return norm == 3; }
    // Does the layer from sizes[l] to sizes[l+1] have biases? Hidden layers: spec[5]; the output layer: MLP only.
    bool has_bias(int l) const { return l < depth ? hidden_bias != 0 : !phykan(); }
    // Number of raw values of the layer from sizes[l] to sizes[l+1].
    int layer_size(int l, bool bias) const {
        const int in = sizes[l], out = sizes[l + 1];
        return phykan() ? in * out * filters * 3 : in * out + (bias ? out : 0);
    }
    // Number of normalisation parameters (gamma if learned, beta if learned) of hidden layer l.
    int norm_size(int l) const {
        const int w = sizes[l + 1];
        return (norm == 2 ? w : 0) + (norm && learn_shift ? w : 0);
    }
    int count() const {
        int n = 0;
        for (int l = 0; l < depth; l++) n += layer_size(l, hidden_bias) + norm_size(l);
        return n + layer_size(depth, !phykan()) + (phykan() && output_bias ? 1 : 0);
    }
};

// The actor for one set of parameters, with room for batches of up to M states.
struct Actor {
    const Spec &sp;
    const double *p;
    int L;
    vector<int> layer_start, norm_start;  // where each layer's and each normalisation's parameters start in p
    int output_bias_at;                   // where the PhyKAN output bias is (0: it is the first parameter)
    vector<vector<Filter>> f;             // PhyKAN filters per layer, [in][out][K]
    vector<vector<QFilter>> fq;           // the same with the Q filter (spec[9] = 1)
    // Workspace per hidden layer, [state][unit]; a[0] holds the conditioned inputs.
    // a: activities, z: sums, standardised: (z - mu) / sqrt(var + eps) (the mean only: z - mu), slope: d activity / d u,
    // d: gradients during backward.
    vector<vector<double>> a, z, standardised, slope, d;
    vector<vector<Stats>> batch;          // batch moments per hidden layer
    vector<double> dcentred;              // centred output: gradient w.r.t. the output sum
    Actor(const Spec &s, const double *params, int nmax) : sp(s), p(params), L(s.depth),
        layer_start(L + 1), norm_start(L), f(L + 1), fq(L + 1), a(L + 1), z(L), standardised(L), slope(L), d(L + 1), batch(L) {
        output_bias_at = 0;
        int o = sp.phykan() && sp.output_bias ? 1 : 0;
        for (int l = 0; l < L; l++) { layer_start[l] = o; o += sp.layer_size(l, sp.hidden_bias); }
        for (int l = 0; l < L; l++) { norm_start[l] = o; o += sp.norm_size(l); }
        layer_start[L] = o;
        if (sp.phykan())
            for (int l = 0; l <= L; l++) {
                const size_t count = sp.sizes[l] * sp.sizes[l + 1] * sp.filters;
                const double limit = l == L ? sp.out_limit : 1.5;
                if (sp.q_filter) {
                    fq[l].resize(count);
                    for (size_t i = 0; i < count; i++) fq[l][i].load(p + layer_start[l] + 3 * i, limit);
                } else {
                    f[l].resize(count);
                    for (size_t i = 0; i < count; i++) f[l][i].load(p + layer_start[l] + 3 * i, limit);
                }
            }
        for (int l = 0; l <= L; l++) { a[l].resize(nmax * sp.sizes[l]); d[l].resize(nmax * sp.sizes[l]); }
        for (int l = 0; l < L; l++) {
            const int w = sp.sizes[l + 1];
            z[l].resize(nmax * w); standardised[l].resize(nmax * w); slope[l].resize(nmax * w); batch[l].resize(w);
        }
    }
    double gamma(int l, int j) const { return sp.norm == 2 ? p[norm_start[l] + j] : sp.scale; }
    double beta(int l, int j) const {
        if (!sp.learn_shift) return 0.;
        return p[norm_start[l] + (sp.norm == 2 ? sp.sizes[l + 1] : 0) + j];
    }
    // Sum into out[s][j] (width `out`) from the activities act[s][i] of layer l.
    void sums(int l, const double *act, int n, double *out) const {
        const int in = sp.sizes[l], w = sp.sizes[l + 1], K = sp.filters;
        const bool bias = sp.has_bias(l);
        for (int s = 0; s < n; s++)
            for (int j = 0; j < w; j++) {
                double v = (!sp.phykan() && bias) ? p[layer_start[l] + in * w + j] : 0.;
                for (int i = 0; i < in; i++) {
                    if (sp.phykan()) {
                        double edge = 0;
                        for (int k = 0; k < K; k++)
                            edge += sp.q_filter ? fq[l][(i * w + j) * K + k].value(act[s * in + i])
                                                : f[l][(i * w + j) * K + k].value(act[s * in + i]);
                        v += edge;
                    } else v += p[layer_start[l] + j * in + i] * act[s * in + i];
                }
                out[s * w + j] = v;
            }
    }
    // Forward pass for n states (observations obs[s][inputs]).
    // stored: moments to use (nullptr: moments of this batch). store: write the batch moments there.
    void forward(const double *obs, int n, const Stats *stored, double *y, Stats *store = nullptr) {
        const int in = sp.sizes[0];
        for (int s = 0; s < n * in; s++) a[0][s] = sp.phykan() ? frequency(logistic(2 * obs[s])) : obs[s];
        int unit = 0;
        for (int l = 0; l < L; l++) {
            const int w = sp.sizes[l + 1];
            sums(l, a[l].data(), n, z[l].data());
            for (int j = 0; j < w; j++, unit++) {
                Stats st{0., 1.};
                if (sp.norm) {
                    st = stored ? stored[unit] : moments(z[l].data() + j, n, w);
                    batch[l][j] = st;
                    if (store) store[unit] = st;
                }
                const double inv = sp.mean_only() ? 1. : 1. / sqrt(st.var + eps);
                for (int s = 0; s < n; s++) {
                    const int q = s * w + j;
                    double u = z[l][q];
                    if (sp.norm) { standardised[l][q] = (u - st.mean) * inv; u = gamma(l, j) * standardised[l][q] + beta(l, j); }
                    if (sp.phykan()) {
                        const double h = logistic(2 * u);
                        double jac;
                        a[l + 1][q] = frequency(h, &jac);
                        slope[l][q] = jac * 2 * h * (1 - h);
                    } else if (sp.activation == 0) {
                        const double g = logistic(u);
                        a[l + 1][q] = u * g; slope[l][q] = g * (1 + u * (1 - g));
                    } else if (sp.activation == 2) {
                        const double h = logistic(u);
                        a[l + 1][q] = h; slope[l][q] = h * (1 - h);
                    } else {
                        a[l + 1][q] = u > 0 ? u : 0.; slope[l][q] = u > 0 ? 1. : 0.;
                    }
                }
            }
        }
        sums(L, a[L].data(), n, y);
        if (sp.centred_output()) {                         // y - mean(y), the mean stored or of this batch
            const Stats st = stored ? stored[unit] : moments(y, n, 1);
            if (store) store[unit] = st;
            for (int s = 0; s < n; s++) y[s] -= st.mean;
        }
        if (sp.phykan() && sp.output_bias) for (int s = 0; s < n; s++) y[s] += p[output_bias_at];
    }
    // Adds to g the gradient of sum_s dy[s] * y[s], after forward(). batch_moments: the moments came from
    // the batch, so the gradient also flows through mu and var.
    void backward(const double *dy, int n, bool batch_moments, double *g) {
        const int K = sp.filters;
        for (int l = L; l >= 0; l--) {
            const int in = sp.sizes[l], w = sp.sizes[l + 1];
            const double *dout = l == L ? dy : d[l].data();     // gradient w.r.t. this layer's sums
            if (l == L && sp.centred_output() && batch_moments) {   // through the batch mean: dy - mean(dy)
                double avg = 0;
                for (int s = 0; s < n; s++) avg += dy[s];
                dcentred.resize(n);
                for (int s = 0; s < n; s++) dcentred[s] = dy[s] - avg / n;
                dout = dcentred.data();
            }
            if (l < L) {                                        // through normalisation and activation
                double *dz = d[l + 1].data();                   // reused: d[l+1] held d/d activity
                for (int j = 0; j < w; j++) {
                    const double inv = sp.mean_only() ? 1. : 1. / sqrt(batch[l][j].var + eps);
                    double avg = 0, inner = 0;
                    for (int s = 0; s < n; s++) {
                        const int q = s * w + j;
                        double du = dz[q] * slope[l][q];
                        if (sp.norm) {
                            if (sp.norm == 2) g[norm_start[l] + j] += du * standardised[l][q];
                            if (sp.learn_shift) g[norm_start[l] + (sp.norm == 2 ? w : 0) + j] += du;
                            du *= gamma(l, j);
                            avg += du; inner += du * standardised[l][q];
                        }
                        dz[q] = du;
                    }
                    if (sp.norm) {
                        if (!batch_moments) avg = inner = 0.;
                        if (sp.mean_only()) inner = 0.;         // no division by the spread, so no gradient through it
                        for (int s = 0; s < n; s++) {
                            const int q = s * w + j;
                            dz[q] = inv * (dz[q] - avg / n - standardised[l][q] * (inner / n));
                        }
                    }
                }
                dout = dz;
            }
            if (l == L && sp.phykan() && sp.output_bias) for (int s = 0; s < n; s++) g[output_bias_at] += dy[s];
            // Layer l: from activities a[l] (width in) to sums (width w), gradient dout.
            double *dprev = l > 0 ? d[l].data() : nullptr;
            if (dprev) fill(dprev, dprev + n * in, 0.);
            const bool bias = sp.has_bias(l);
            for (int s = 0; s < n; s++)
                for (int j = 0; j < w; j++) {
                    const double dj = dout[s * w + j];
                    if (!sp.phykan() && bias) g[layer_start[l] + in * w + j] += dj;
                    for (int i = 0; i < in; i++) {
                        const double x = a[l][s * in + i];
                        if (sp.phykan()) {
                            double back = 0;
                            for (int k = 0; k < K; k++) {
                                const int idx = (i * w + j) * K + k;
                                back += sp.q_filter ? fq[l][idx].backward(x, dj, g + layer_start[l] + 3 * idx)
                                                    : f[l][idx].backward(x, dj, g + layer_start[l] + 3 * idx);
                            }
                            if (dprev) dprev[s * in + i] += back;
                        } else {
                            g[layer_start[l] + j * in + i] += dj * x;
                            if (dprev) dprev[s * in + i] += dj * p[layer_start[l] + j * in + i];
                        }
                    }
                }
        }
    }
};

// Critic: SiLU MLP 4-W-W-1, matrix products through the caller's BLAS.
using Gemm = void (*)(const char *, const char *, const int *, const int *, const int *, const double *,
                      const double *, const int *, const double *, const int *, const double *, double *, const int *);
Gemm mm;
void product(char ta, char tb, int m, int n, int k, const double *a, const double *b, double *y) {
    double one = 1, zero = 0;
    int lda = ta == 'N' ? k : m, ldb = tb == 'N' ? n : k;
    mm(&tb, &ta, &n, &m, &k, &one, b, &ldb, a, &lda, &zero, y, &n);
}
struct Critic { double w1[W][4], b1[W], w2[W * W], b2[W], out[W], bias; };
static_assert(sizeof(Critic) == C * sizeof(double));
extern "C" int critic_parameters() { return C; }
// Values of n <= B states; with g, also adds the gradient of the mean squared error to `target`.
// Each loop over the W units is a plain loop over contiguous memory, so that the compiler computes
// 4 or 8 units per instruction (exponentials included); sums over units stay in their original order.
void values(const Critic &net, const double *obs, int n, double *val, Critic *g = nullptr, const double *target = nullptr) {
    alignas(64) double a[B * W], j[B * W], b[B * W], w1t[4][W];
    for (int h = 0; h < W; h++) for (int q = 0; q < 4; q++) w1t[q][h] = net.w1[h][q];
    for (int i = 0; i < n; i++) {
        alignas(64) double u[W];
        const double *x = obs + 4 * i;
        for (int h = 0; h < W; h++) {            // same order of terms as before: b1, then q = 0..3
            double v = net.b1[h];
            v += w1t[0][h] * x[0]; v += w1t[1][h] * x[1]; v += w1t[2][h] * x[2]; v += w1t[3][h] * x[3];
            u[h] = v;
        }
        double *ai = a + i * W, *ji = j + i * W;
        for (int h = 0; h < W; h++) {
            const double s = logistic(u[h]);
            ai[h] = u[h] * s; ji[h] = s * (1 + u[h] * (1 - s));
        }
    }
    product('N', 'T', n, W, W, a, net.w2, b);
    for (int i = 0; i < n; i++) {
        alignas(64) double act[W], u[W];
        double *bi = b + i * W;
        for (int h = 0; h < W; h++) u[h] = bi[h] + net.b2[h];
        for (int h = 0; h < W; h++) {
            const double s = logistic(u[h]);
            act[h] = u[h] * s; bi[h] = s * (1 + u[h] * (1 - s));
        }
        double y = net.bias;
        for (int h = 0; h < W; h++) y += net.out[h] * act[h];
        val[i] = y;
        if (g) {
            const double dv = 2 * (y - target[i]) / n;
            g->bias += dv;
            for (int h = 0; h < W; h++) { g->out[h] += dv * act[h]; bi[h] *= dv * net.out[h]; g->b2[h] += bi[h]; }
        }
    }
    if (!g) return;
    product('T', 'N', W, W, n, b, a, g->w2);
    product('N', 'N', n, W, W, b, net.w2, a);
    alignas(64) double gw1t[4][W] = {};
    for (int i = 0; i < n; i++) {
        const double *di = a + i * W, *ji = j + i * W, *x = obs + 4 * i;
        alignas(64) double d[W];
        for (int h = 0; h < W; h++) d[h] = di[h] * ji[h];
        for (int h = 0; h < W; h++) g->b1[h] += d[h];
        for (int q = 0; q < 4; q++) for (int h = 0; h < W; h++) gw1t[q][h] += d[h] * x[q];
    }
    for (int h = 0; h < W; h++) for (int q = 0; q < 4; q++) g->w1[h][q] += gw1t[q][h];
}
// Adam with the gradient norm clipped at 0.5, as torch.nn.utils.clip_grad_norm_ and torch.optim.Adam.
void adam(double *w, double *m, double *v, const double *grad, int n, int t, double lr) {
    double norm = 0;
    for (int i = 0; i < n; i++) norm += grad[i] * grad[i];
    const double clip = min(1., .5 / (sqrt(norm) + 1e-6));
    double rate = lr / (1 - pow(.9, t)), scale_v = 1. / sqrt(1 - pow(.999, t));
    for (int i = 0; i < n; i++) {
        double d = clip * grad[i];
        m[i] = .9 * m[i] + .1 * d;
        v[i] = .999 * v[i] + .001 * d * d;
        w[i] -= rate * m[i] / (scale_v * sqrt(v[i]) + 1e-8);
    }
}
}  // namespace

extern "C" void blas(Gemm f) { mm = f; }
extern "C" int parameter_count(const int *spec) { return Spec(spec, 0.).count(); }

// Deterministic test episodes from the given starts, each at most max_steps long. Writes max_steps for an
// episode in which the pole stays up, and minus the action on which it fell otherwise, so that a fall on the
// last action is told apart from balancing to the end. (Training episodes stay capped at task::MAX_STEPS.)
extern "C" void evaluate(const int *spec, double scale, const double *task_params, const double *w,
                         const Stats *stats, const task::State *starts, int n, int max_steps, int *lengths) {
    const Spec sp(spec, scale);
    Actor actor(sp, w, 1);
    for (int i = 0; i < n; i++) {
        task::State x = starts[i];
        int t = 0;
        bool fell = false;
        double o[task::OBS], y;
        do {
            ++t;
            task::observe(x, o);
            actor.forward(o, 1, sp.norm ? stats : nullptr, &y);
            fell = task::advance(x, tanh(y), task_params);
        } while (!fell && t < max_steps);
        lengths[i] = fell ? -t : t;
    }
}

// One rollout of n steps, then `epochs` passes over it in minibatches given by `order`.
// w, m, v: parameters and Adam moments (actor, log sigma, critic). stats: stored moments.
// counters: steps in the current episode, starts used, Adam step. Returns 0, or an error code.
extern "C" int cycle(const int *spec, double scale, const double *task_params,
                     double *w, double *m, double *v, Stats *stats, task::State *state, int *counters,
                     const task::State *starts, const double *noise, const int *order, int n, int epochs,
                     double alr, double clr, double min_log_sd, double *episodes_done, int *lengths) {
    constexpr int O = task::OBS;
    static_assert(O == 4, "the critic takes four inputs");
    const Spec sp(spec, scale);
    const int A = sp.count() + 1;                 // actor parameters and log sigma
    if (!mm || n > M || n < 2) return 1;
    // age: steps in the current episode; reset: starts used so far; t: Adam step (kept between rollouts).
    int &age = counters[0], &reset = counters[1], &t = counters[2];
    vector<double> x(M * O), next(M * O), u(M), logp(M), r(M), pred(M), future(M), adv(M), target(M);
    vector<char> fail(M), end(M);
    const Stats *acting = sp.norm ? stats : nullptr;
    {
        Actor actor(sp, w, 1);
        int count = 0;
        for (int i = 0; i < n; i++) {
            task::observe(*state, &x[i * O]);
            double mean;
            actor.forward(&x[i * O], 1, acting, &mean);
            u[i] = mean + exp(w[A - 1]) * noise[i];
            logp[i] = -.5 * sq(noise[i]) - w[A - 1];
            fail[i] = task::advance(*state, tanh(u[i]), task_params);
            task::observe(*state, &next[i * O]);
            r[i] = task::reward(*state, fail[i]);
            ++age; end[i] = fail[i] || age == task::MAX_STEPS;
            if (end[i]) { lengths[count++] = age; *state = starts[++reset]; age = 0; }
        }
        episodes_done[0] = count;
    }
    // The critic's parameters follow the actor's in w; read them as a Critic.
    const Critic &critic = *reinterpret_cast<Critic *>(w + A);
    for (int i = 0; i < n; i += B) {
        int len = min(B, n - i);
        values(critic, &x[i * O], len, &pred[i]);
        values(critic, &next[i * O], len, &future[i]);
    }
    // Advantages by GAE (discount .99, lambda .95), from the last step back, as common/ppo.py gae().
    double following = 0;
    for (int i = n - 1; i >= 0; i--) {
        double delta = r[i] + (fail[i] ? 0 : .99 * future[i]) - pred[i];
        adv[i] = delta + (end[i] ? 0 : .99 * .95 * following); following = adv[i];
        target[i] = pred[i] + adv[i];
    }
    Stats st = moments(adv.data(), n, 1);
    for (int i = 0; i < n; i++) adv[i] = (adv[i] - st.mean) / (sqrt(st.var) + 1e-8);
    vector<double> ga(A), obs(B * O), mean(B), dy(B), goals(B), result(B);
    for (int pass = 0; pass < epochs; pass++) {
        for (int b = 0; b < n; b += B) {
            const int size = min(n - b, B);
            const int *idx = order + pass * n + b;
            for (int j = 0; j < size; j++) {
                copy_n(&x[idx[j] * O], O, &obs[j * O]);
                goals[j] = target[idx[j]];
            }
            // Clipped PPO loss; moments from this minibatch when normalised.
            fill(ga.begin(), ga.end(), 0.);
            Actor actor(sp, w, B);
            actor.forward(obs.data(), size, nullptr, mean.data());
            const double logsd = w[A - 1], invsd = exp(-logsd);     // log sigma and 1 / sigma
            for (int j = 0; j < size; j++) {
                const int q = idx[j];
                const double z = (u[q] - mean[j]) * invsd;
                const double ratio = exp(-.5 * z * z - logsd - logp[q]);
                double dl = -adv[q] * ratio / size;
                if ((adv[q] > 0 && ratio > 1.2) || (adv[q] < 0 && ratio < .8)) dl = 0.;   // clip 0.2
                ga[A - 1] += dl * (z * z - 1);
                dy[j] = dl * z * invsd;
            }
            actor.backward(dy.data(), size, sp.norm != 0, ga.data());
            Critic g{};
            values(critic, obs.data(), size, result.data(), &g, goals.data());
            t++;
            adam(w, m, v, ga.data(), A, t, alr);
            w[A - 1] = max(min_log_sd, min(1., w[A - 1]));
            adam(w + A, m + A, v + A, reinterpret_cast<double *>(&g), C, t, clr);
        }
    }
    if (sp.norm) {                                    // store moments of the rollout states
        Actor actor(sp, w, M);
        actor.forward(x.data(), n, nullptr, pred.data(), stats);
    }
    for (int i = 0; i < A + C; i++) if (!isfinite(w[i])) return 2;
    return 0;
}

// Actor outputs for n observations with stored moments (nullptr: moments of these observations).
extern "C" void outputs(const int *spec, double scale, const double *w, const Stats *stats,
                        const double *obs, int n, double *y) {
    const Spec sp(spec, scale);
    Actor actor(sp, w, n);
    actor.forward(obs, n, sp.norm ? stats : nullptr, y);
}
