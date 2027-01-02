"""The curves on the connections, written for the graphics chip. The same formulas as `connections` in connections.py,
which is the reference: `python connections.py check` compares the two, values and gradients.

A curve r(f; p, q) has one input and two numbers, and it is multiplied by its gain g:

    original    r = u / sqrt((1 + u^2) (1 + d^2)),  d = f p,  u = f q       p = 1 / low corner,  q = 1 / high corner
    q           r = 1 / sqrt(1 + q^2 (x - 1/x)^2),  x = f p                 p = 1 / centre,      q = sharpness
    sigmoid     r = sigmoid(p f + q)
    silu        r = z sigmoid(z),  z = p f + q
"""
import torch

CURVE = {
    "original": """float d = f * p, u = f * q, A = rsqrt(1 + u * u), B = rsqrt(1 + d * d);
                   float ru = A * A * A * B, rd = -u * d * A * B * B * B;
                   return float4(u * A * B, q * ru + p * rd, f * rd, f * ru);""",
    "q": """float x = f * p, t = x - 1 / x, r = rsqrt(1 + q * q * t * t), s = -q * t * r * r * r;
            float rx = q * s * (1 + 1 / (x * x));
            return float4(r, p * rx, f * rx, t * s);""",
    "sigmoid": """float r = 1 / (1 + exp(-(p * f + q))), s = r * (1 - r);
                  return float4(r, p * s, f * s, s);""",
    "silu": """float z = p * f + q, c = 1 / (1 + exp(-z)), s = c + z * c * (1 - c);
               return float4(z * c, p * s, f * s, s);""",
}
# value, derivative by f, by p and by q. Sizes n: networks, points, from, to, curves
PROGRAM = """
#include <metal_stdlib>
using namespace metal;
inline float4 curve(float f, float p, float q) { CURVE }
kernel void forward(device const float* f, device const float* w, device float* out, constant long* n,
                    uint3 at [[thread_position_in_grid]]) {
    int P = n[1], A = n[2], B = n[3], K = n[4];
    float total = 0;
    for (int a = 0; a < A; a++) {
        float x = f[(at.z * P + at.y) * A + a];
        device const float* c = w + (((at.z * A + a) * B + at.x) * K) * 3;
        for (int k = 0; k < K; k++) total += c[3 * k] * curve(x, c[3 * k + 1], c[3 * k + 2]).x;
    }
    out[(at.z * P + at.y) * B + at.x] = total;
}
kernel void back_input(device const float* f, device const float* w, device const float* g, device float* out,
                       constant long* n, uint3 at [[thread_position_in_grid]]) {
    int P = n[1], A = n[2], B = n[3], K = n[4];
    float x = f[(at.z * P + at.y) * A + at.x], total = 0;
    for (int b = 0; b < B; b++) {
        device const float* c = w + (((at.z * A + at.x) * B + b) * K) * 3;
        float sum = 0;
        for (int k = 0; k < K; k++) sum += c[3 * k] * curve(x, c[3 * k + 1], c[3 * k + 2]).y;
        total += sum * g[(at.z * P + at.y) * B + b];
    }
    out[(at.z * P + at.y) * A + at.x] = total;
}
kernel void back_weights(device const float* f, device const float* w, device const float* g, device float* out,
                         constant long* n, uint3 at [[thread_position_in_grid]]) {
    int P = n[1], A = n[2], B = n[3], K = n[4];
    int b = at.x / K, a = at.y, place = ((at.z * A + a) * B * K + at.x) * 3;
    float3 c = float3(w[place], w[place + 1], w[place + 2]), total = 0;
    for (int i = 0; i < P; i++) {
        float4 r = curve(f[(at.z * P + i) * A + a], c.y, c.z);
        total += g[(at.z * P + i) * B + b] * float3(r.x, c.x * r.z, c.x * r.w);
    }
    out[place] = total.x; out[place + 1] = total.y; out[place + 2] = total.z;
}
"""
programs = {}


def program(curve):
    if curve not in programs:
        programs[curve] = torch.mps.compile_shader(PROGRAM.replace("CURVE", CURVE[curve]))
    return programs[curve]


class SumOfCurves(torch.autograd.Function):
    """f: [network, point, from]; w: [network, from, to, curve, (g, p, q)]; returns [network, point, to]."""

    @staticmethod
    def forward(ctx, f, w, curve):
        f, w = f.contiguous(), w.contiguous()
        ctx.save_for_backward(f, w)
        ctx.curve = curve
        N, P, A = f.shape
        B, K = w.shape[2:4]
        ctx.sizes = [N, P, A, B, K]
        out = torch.empty(N, P, B, device="mps")
        program(curve).forward(f, w, out, ctx.sizes, threads=(B, P, N))
        return out

    @staticmethod
    def backward(ctx, g):
        f, w = ctx.saved_tensors
        N, P, A, B, K = ctx.sizes
        g = g.contiguous()
        to_f = None
        if ctx.needs_input_grad[0]:
            to_f = torch.empty_like(f)
            program(ctx.curve).back_input(f, w, g, to_f, ctx.sizes, threads=(A, P, N))
        to_w = torch.empty_like(w)
        program(ctx.curve).back_weights(f, w, g, to_w, ctx.sizes, threads=(B * K, A, N))
        return to_f, to_w, None
