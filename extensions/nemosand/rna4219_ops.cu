// Legacy RNA4219 gate kernel (moved verbatim from ops.cu).
#include "nemosand/sidecar.h"

#include <cmath>
#include <stdexcept>

namespace bnk {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// every thread gets the block's total; sh: 32 floats; blockDim.x a multiple of 32
__device__ __forceinline__ float block_sum(float v, float * sh) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < nw ? sh[l] : 0.f;
    return warp_sum(v);
}
__device__ __forceinline__ float sigm(float x) {
    if (x >= 0.f) return 1.f / (1.f + __expf(-x));
    const float e = __expf(x);
    return e / (1.f + e);
}

// Rectified smooth-step constants for gamma = 3.5 (the llama.cpp patch /
// gating.py): s0 = sigmoid(-3.5), scale = 1 / (1 - s0), bias = -s0 / (1 - s0).
constexpr float kRectScale = 1.03019738f;
constexpr float kRectBias = -0.03019738f;

// grid (T, 3), 1024 threads per (token, stream)
__global__ void __launch_bounds__(1024) nemosand_gate_k(float * __restrict__ S, const float * __restrict__ kv,
                                                        const float * __restrict__ gate_w,
                                                        const float * __restrict__ live_keep, int E, float eps,
                                                        NemosandGateParams p) {
    __shared__ float sh[32];
    const int t = blockIdx.x, s = blockIdx.y;
    if (live_keep[t] == 0.f) return;   // dead token: S stays bit-identical
    if (p.mask[s] == 0.f) return;      // masked stream: S stays bit-identical
    if (p.alpha == 0.f) return;
    float * h = S + ((size_t) t * 3 + s) * E;
    const float * kk = kv + (size_t) t * 4 * E + (size_t) s * E;
    const float * vv = kv + (size_t) t * 4 * E + (size_t) 3 * E;
    const float * ww = gate_w + (size_t) s * E;
    float ssx = 0.f, ssk = 0.f, dt = 0.f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float hv = h[e], kvv = kk[e];
        ssx += hv * hv;
        ssk += kvv * kvv;
        dt += hv * ww[e] * kvv;
    }
    ssx = block_sum(ssx, sh);
    ssk = block_sum(ssk, sh);
    dt = block_sum(dt, sh);
    // dot = sum(rmsnorm(x) * rmsnorm(k) * w) / sqrt(E), factored through the
    // two RMS scales: dt * rstd_x * rstd_k / sqrt(E).
    const float dot = dt * rsqrtf(ssx / E + eps) * rsqrtf(ssk / E + eps) * rsqrtf((float) E);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    float gate = sigm(dot < 0.f ? -mag : mag);  // positive sign at dot == 0
    if (p.smooth_temp == 0.f) {
        gate = fminf(fmaxf(gate - p.tau, 0.f), 1.f);
    } else {
        const float ind = fminf(fmaxf(kRectScale * sigm((gate - p.tau) / p.smooth_temp) + kRectBias, 0.f), 1.f);
        gate *= ind;
    }
    gate = gate * p.mask[s] * live_keep[t] * p.alpha;
    if (gate == 0.f) return;  // a zero gate stores nothing, bit-identical S
    for (int e = threadIdx.x; e < E; e += blockDim.x) h[e] += vv[e] * gate;
}

}  // namespace

void nemosand_gate(float * S, const float * kv, const float * gate_w, const float * live_keep, int T, int E,
                   float eps, NemosandGateParams params, cudaStream_t s) {
    if (T <= 0 || E <= 0) return;
    if (!S || !kv || !gate_w || !live_keep) throw std::runtime_error("nemosand: nemosand_gate got a null pointer");
    nemosand_gate_k<<<dim3((unsigned) T, 3), 1024, 0, s>>>(S, kv, gate_w, live_keep, E, eps, params);
    check_launch("nemosand_gate");
}

}  // namespace bnk
