// cleanroom_v3 gate kernel (stream 2 only; see sidecar.h).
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

// cleanroom_v3 gate: one 1024-thread block per token, stream 2 only.
// hn = RMSNorm(S2, norm_h), kn = RMSNorm(k, norm_k) (factored through the two
// RMS scales, as in nemosand_gate_k but with the norm gains inside the dot);
// z = dot(hn, kn)/sqrt(E) + bias; g = sigmoid(z), dropped when g < tau;
// S2[i] += alpha_gamma * g * live_keep[t] * v[i]. Dead tokens, a zero
// coefficient and a below-tau gate return before any store, so S stays
// bit-for-bit in those cases.
__global__ void __launch_bounds__(1024) cleanroom_gate_k(float * __restrict__ S, const float * __restrict__ k_rows,
                                                         const float * __restrict__ v_rows,
                                                         const float * __restrict__ norm_h,
                                                         const float * __restrict__ norm_k,
                                                         const float * __restrict__ live_keep, int E, float eps,
                                                         float tau, float bias, float alpha_gamma) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    if (live_keep[t] == 0.f) return;
    if (alpha_gamma == 0.f) return;
    float * h = S + ((size_t) t * 3 + 2) * E;
    const float * kk = k_rows + (size_t) t * E;
    const float * vv = v_rows + (size_t) t * E;
    float ssx = 0.f, ssk = 0.f, dt = 0.f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float hv = h[e], kvv = kk[e];
        ssx += hv * hv;
        ssk += kvv * kvv;
        dt += hv * kvv * norm_h[e] * norm_k[e];
    }
    ssx = block_sum(ssx, sh);
    ssk = block_sum(ssk, sh);
    dt = block_sum(dt, sh);
    const float dot = dt * rsqrtf(ssx / E + eps) * rsqrtf(ssk / E + eps) * rsqrtf((float) E);
    const float gate = sigm(dot + bias);
    if (gate < tau) return;
    const float coeff = alpha_gamma * gate * live_keep[t];
    if (coeff == 0.f) return;
    for (int e = threadIdx.x; e < E; e += blockDim.x) h[e] += vv[e] * coeff;
}

}  // namespace

void cleanroom_gate(float * S, const float * k_rows, const float * v_rows, const float * norm_h,
                    const float * norm_k, const float * live_keep, int T, int E, float eps, float tau,
                    float bias, float alpha_gamma, cudaStream_t s) {
    if (T <= 0 || E <= 0) return;
    if (!S || !k_rows || !v_rows || !norm_h || !norm_k || !live_keep)
        throw std::runtime_error("nemosand: cleanroom_gate got a null pointer");
    cleanroom_gate_k<<<T, 1024, 0, s>>>(S, k_rows, v_rows, norm_h, norm_k, live_keep, E, eps, tau, bias,
                                        alpha_gamma);
    check_launch("cleanroom_gate");
}

}  // namespace bnk
