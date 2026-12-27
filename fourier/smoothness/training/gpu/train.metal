// Trains many copies of one network on an Apple graphics card (GPU). The language is Metal, which is close to C++.
//
// WHO DOES WHAT. All copies are trained at the same time. Each copy has a team of THREADS threads. The training points
// are shared out over the team: each thread takes ROWS of them. The threads of a team also share the weights, and wait
// for each other at every SYNC.
//
// ONE STEP
//     prepare     what depends only on the weights (for PhyKAN: gain and corners of every filter)
//     forward     output of the network for every training point
//     backward    gradient of the error for every weight, by the chain rule, added up over the team
//     Adam        new weights
//
// After the last step the network is scored on the validation points, and the best weights so far are kept.
//
// This file is the same for every network. program.py replaces each $name by the part that depends on the network; these
// parts are in phykan.py and dense.py. To read the complete program of one network, see the end of program.py.

#include <metal_stdlib>
using namespace metal;

constant uint PARAMETERS = $parameters, THREADS = $threads, GROUPS = THREADS / 32;
constant uint TRAIN = $train, VALIDATION = $validation, ROWS = TRAIN / THREADS;
$constants

// ---- Abbreviations

// Loop over i = 0 ... n-1
#define FOR(i, n) for (uint i = 0; i < uint(n); i++)

// The same loop shared out over the team: each thread takes every THREADS-th value of i
#define SHARE(i, n) for (uint i = thread_index; i < uint(n); i += THREADS)

// Wait until every thread of the team is here
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)

// The hardware adds up over 32 threads (a group) in one instruction, simd_sum. Thread 0 of the group stores the result.
// The groups are added up later, in the Adam step.
#define GRADIENT(i, value) { float total = simd_sum(value); if (lane == 0) gradient[group][i] = total; }

// Replaces a value by its sum over the whole team
#define SUM(value) { value = simd_sum(value); if (lane == 0) sums[group] = value; SYNC; \
                     value = 0; FOR(q, GROUPS) value += sums[q]; SYNC; }

// False for infinity and not-a-number
inline bool finite(float v) { return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u; }

kernel void train(
    // Arrays that stay on the GPU between calls. Each has one block per copy.
    device float *weights_out [[buffer(0)]],            // the weights
    device float *mean [[buffer(1)]],                   // Adam's running average of the gradient ...
    device float *square [[buffer(2)]],                 // ... and of its square
    device float *best [[buffer(3)]],                   // the weights with the lowest validation error so far ...
    device float *lowest [[buffer(4)]],                 // ... and that error
    device float *score [[buffer(5)]],                  // the validation error now
    // Data, [data set, input, point]. For PhyKAN the inputs are already frequencies.
    device const float *x [[buffer(6)]], device const float *y [[buffer(7)]],
    device const float *x_val [[buffer(8)]], device const float *y_val [[buffer(9)]],
    device const int *which [[buffer(10)]],             // the data set of each copy
    device const float *rate [[buffer(11)]],            // the learning rate of each copy
    device const float *correction [[buffer(12)]],      // Adam's two corrections for each step
    constant uint &steps [[buffer(13)]],                // steps to do in this call
    constant uint &check [[buffer(14)]],                // 1: score on the validation points at the end
    device float *gradients [[buffer(15)]],             // room for the partial sums of the gradient
    // Where this thread is
    uint copy [[threadgroup_position_in_grid]],         // which copy it works on
    uint thread_index [[thread_index_in_threadgroup]],  // its number in the team
    uint group [[simdgroup_index_in_threadgroup]],      // which group of 32
    uint lane [[thread_index_in_simdgroup]])            // its number in the group
{
    // `threadgroup` memory is shared by the team. Everything else declared below belongs to one thread.
    threadgroup float w[PARAMETERS], sums[GROUPS];
    device float (*gradient)[PARAMETERS] = (device float (*)[PARAMETERS])(gradients + copy * GROUPS * PARAMETERS);
    $shared

    // Load the weights of this copy and the training points of this thread
    const uint at = copy * PARAMETERS, set = which[copy];
    float in[INPUTS][ROWS], target[ROWS];
    FOR(n, ROWS) {
        target[n] = y[set * TRAIN + thread_index * ROWS + n];
        FOR(i, INPUTS) in[i][n] = x[(set * INPUTS + i) * TRAIN + thread_index * ROWS + n];
    }
    SHARE(i, PARAMETERS) w[i] = weights_out[at + i];
    SYNC;
    $setup

    FOR(step, steps) {
        $prepare

        // N is the number of points that the forward part works on: ROWS here, 1 for the validation points
        float out[ROWS], error[ROWS];
        {
        #define N ROWS
        $forward
        #undef N
        FOR(n, ROWS) error[n] = 2.0f / TRAIN * (out[n] - target[n]);        // derivative of the mean squared error
        $backward
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

        // Adam: a = learning rate with the first correction, c = the second correction
        const float a = rate[copy] * correction[2 * step], c = correction[2 * step + 1];
        SHARE(i, PARAMETERS) {
            float g = 0;
            FOR(q, GROUPS) g += gradient[q][i];
            const float m = mean[at + i] + ${one_minus_beta1}f * (g - mean[at + i]);
            const float s = square[at + i] + ${one_minus_beta2}f * (g * g - square[at + i]);
            mean[at + i] = m;
            square[at + i] = s;
            w[i] -= a * m / (sqrt(s) * c + ${epsilon}f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    SHARE(i, PARAMETERS) weights_out[at + i] = w[i];

    if (check) {
        $prepare
        $measure

        // Mean squared error over the validation points, one point at a time
        float total = 0;
        SHARE(v, VALIDATION) {
            #define N 1
            float in[INPUTS][N], out[N];
            FOR(i, INPUTS) in[i][0] = x_val[(set * INPUTS + i) * VALIDATION + v];
            $validate
            #undef N
            const float d = out[0] - y_val[set * VALIDATION + v];
            total += d * d;
        }
        total = simd_sum(total);
        if (lane == 0) sums[group] = total;
        SYNC;
        float result = 0;
        FOR(q, GROUPS) result += sums[q];
        result /= VALIDATION;

        // Keep the weights if this is the lowest error so far
        const bool better = finite(result) && result < lowest[copy];
        SYNC;
        if (better) SHARE(i, PARAMETERS) best[at + i] = w[i];
        threadgroup_barrier(mem_flags::mem_device);
        if (thread_index == 0) { score[copy] = result; if (better) lowest[copy] = result; }
    }
}
