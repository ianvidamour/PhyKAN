"""The sum of the curves on the connections, the slow part of the training, for each kind of computer.

A curve r(f; p, q) has one input and two numbers, and it is multiplied by its gain g:

    original    r = u / sqrt((1 + u^2) (1 + d^2)),  d = f p,  u = f q       p = 1 / low corner,  q = 1 / high corner
    q           r = 1 / sqrt(1 + q^2 (x - 1/x)^2),  x = f p                 p = 1 / centre,      q = sharpness
    sigmoid     r = sigmoid(p f + q)

    plain_sum       written for reading; any computer
    SumOfCurves     the same as a small program for the Apple graphics chip, with the derivatives written out
    compiled_sum    plain_sum turned by PyTorch into one program for an NVIDIA graphics card

checks/agreement.py compares them, values and derivatives.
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
}
# value, derivative by f, by p and by q. Sizes n: copies, poses, from, to, curves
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
programs = {}                                   # each program is built once


def plain_sum(f, w, version):
    """f: [copy, pose, from]; w: [copy, from, to, curve, (g, p, q)]; returns [copy, pose, to]."""
    f = f[:, :, :, None, None]
    g, p, q = w[:, None].unbind(dim=-1)
    if version == "original":
        d, u = f * p, f * q
        r = u / torch.sqrt((1 + u ** 2) * (1 + d ** 2))
    elif version == "q":
        x = f * p
        r = 1 / torch.sqrt(1 + q ** 2 * (x - 1 / x) ** 2)
    else:
        r = torch.sigmoid(p * f + q)
    return (g * r).sum(dim=(2, 4))


def program(version):
    if version not in programs:
        programs[version] = torch.mps.compile_shader(PROGRAM.replace("CURVE", CURVE[version]))
    return programs[version]


class SumOfCurves(torch.autograd.Function):
    """plain_sum on the graphics chip."""

    @staticmethod
    def forward(ctx, f, w, version):
        f, w = f.contiguous(), w.contiguous()
        ctx.save_for_backward(f, w)
        ctx.version = version
        N, P, A = f.shape
        B, K = w.shape[2:4]
        ctx.sizes = [N, P, A, B, K]
        out = torch.empty(N, P, B, device="mps")
        program(version).forward(f, w, out, ctx.sizes, threads=(B, P, N))
        return out

    @staticmethod
    def backward(ctx, g):
        f, w = ctx.saved_tensors
        N, P, A, B, K = ctx.sizes
        g = g.contiguous()
        to_f = None
        if ctx.needs_input_grad[0]:
            to_f = torch.empty_like(f)
            program(ctx.version).back_input(f, w, g, to_f, ctx.sizes, threads=(A, P, N))
        to_w = torch.empty_like(w)
        program(ctx.version).back_weights(f, w, g, to_w, ctx.sizes, threads=(B * K, A, N))
        return to_f, to_w, None


compiled_sum = torch.compile(plain_sum)         # nothing is built until it is first used


def sum_of_curves(f, w, version):
    """The fastest version for the computer that holds the numbers."""
    if f.device.type == "mps":
        return SumOfCurves.apply(f, w, version)
    if f.device.type == "cuda":
        return compiled_sum(f, w, version)
    return plain_sum(f, w, version)
