// Flash-Next QSA decode against unquantized FP32 K/V. Usage: test_qwen4_kv [--filter substring]
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "core/util.h"
#include "kernels/kvq.cuh"
#include "kernels/ops.h"
#include "kernels/qsa.h"

using namespace bnk;

namespace {
constexpr QsaShape sh{24, 2, 256, 4, 128, 4, 2048 / 4, 64, 1.e7f, 1.e-6f};
constexpr int H = sh.H, Hkv = sh.Hkv, D = sh.D;
constexpr float scale = 1.f / 16;  // 1/sqrt(D)

template <typename U>
void upload(DevBuf<U> & dst, const std::vector<U> & src) {
    dst.alloc(src.size());
    CUDA_CHECK(cudaMemcpy(dst.p, src.data(), src.size() * sizeof(U), cudaMemcpyHostToDevice));
}

void selection(DevBuf<int32_t> & sel, DevBuf<int32_t> & n_sel, int pos0, int T, unsigned seed) {
    std::vector<int32_t> blocks(T * sh.top_blocks), counts(T);
    for (int t = 0; t < T; ++t) {
        const int nblocks = (pos0 + t + 1) / sh.ratio;
        if (nblocks <= sh.top_blocks) continue;  // n_sel=0 means dense
        auto row = blocks.begin() + t * sh.top_blocks;
        const unsigned start = ((seed + t) * 2654435761u) % nblocks;
        // Avoid repeats if a future context has a multiple of 37 complete blocks.
        const int stride = nblocks % 37 ? 37 : 1;
        counts[t] = sh.top_blocks;
        for (int i = 0; i < counts[t]; ++i) row[i] = (start + i * stride) % nblocks;
        std::sort(row, row + counts[t]);
    }
    upload(sel, blocks);
    upload(n_sel, counts);
}

// One warp per query head. Only the incomplete block is appended unconditionally.
__global__ void reference_k(const float * q, const float * k, const float * v, const float * qfull,
                            const int32_t * sel, const int32_t * n_sel, int pos0, float * out) {
    const int w = blockIdx.x, t = w / H, hk = (w % H) / (H / Hkv);
    const int end = pos0 + t + 1, tail = end - end % sh.ratio;
    const int selected = n_sel[t] * sh.ratio;
    const int count = selected ? selected + end - tail : end;
    float m = -FLT_MAX, sum = 0, acc[8] = {};
    for (int i = 0; i < count; ++i) {
        int pos = i;
        if (selected) {
            pos = i < selected ? sel[t * sh.top_blocks + i / sh.ratio] * sh.ratio + i % sh.ratio
                               : tail + i - selected;
        }
        const int base = (pos * Hkv + hk) * D + threadIdx.x;
        float dot = 0;
        for (int j = 0; j < 8; ++j)
            dot += q[w * D + threadIdx.x + 32 * j] * k[base + 32 * j];
        for (int d = 16; d; d >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, d);
        const float score = dot * scale, next = fmaxf(m, score);
        const float corr = expf(m - next), p = expf(score - next);
        sum = sum * corr + p;
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * corr + p * v[base + 32 * j];
        m = next;
    }
    for (int j = 0; j < 8; ++j) {
        const int d = threadIdx.x + 32 * j;
        const float gate = qfull[w * 2 * D + D + d];
        out[w * D + d] = acc[j] / sum / (1.f + expf(-gate));
    }
}

bool case_result(const std::string & name, const char * mode, const float * out, const float * ref, size_t n, double gate) {
    std::vector<float> a(n), b(n);
    CUDA_CHECK(cudaMemcpy(a.data(), out, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    double aa = 0, bb = 0, ab = 0, err = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = a[i], y = b[i];
        aa += x * x;
        bb += y * y;
        ab += x * y;
        err += (x - y) * (x - y);
    }
    const double rel = std::sqrt(err / bb), cos = ab / std::sqrt(aa * bb);
    const bool ok = rel < gate && std::isfinite(cos);
    printf("[%s] %s mode=%s relL2=%.6g cos=%.8f gate=%.4g\n", ok ? "OK" : "FAIL",
           name.c_str(), mode, rel, cos, gate);
    return ok;
}

bool kvq_case(const std::string & name, const char * mode, int T, double gate) {
    constexpr int n_kv = 4096;
    const int pos0 = n_kv - T;
    kv_set_mode(kv_mode_parse(mode));
    DevBuf<float> qfull, q, k, v, norm, out, ref, scratch;
    DevBuf<int32_t> sel, n_sel, zero, pos;
    DevBuf<half> kc, vc;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<float> x(n_kv * Hkv * D);
    for (auto * buf : {&k, &v}) {
        for (size_t i = 0; i < x.size(); ++i) x[i] = normal(rng) * (i % D % 37 == 0 ? 8.f : 1.f);
        upload(*buf, x);
    }
    x.resize(T * H * 2 * D);
    for (float & f : x) f = normal(rng);
    upload(qfull, x);
    upload(norm, std::vector<float>(D, 1.f));
    zero.alloc(1);
    upload(pos, std::vector<int>{pos0});
    selection(sel, n_sel, pos0, T, 7);
    kc.alloc(n_kv * Hkv * kv_row_halves(D));
    vc.alloc(kc.n);
    q.alloc(T * H * D);
    out.alloc(q.n);
    ref.alloc(q.n);
    scratch.alloc(attention_scratch_floats(T, H, D, n_kv));

    // H=0 launches just the KV heads for the prefix, avoiding 4096 rows of unused Q and gates.
    attn_prep(nullptr, k, v, nullptr, norm, nullptr, kc, vc, pos0, 0, Hkv, D, sh.n_rot,
              sh.rope_base, zero, sh.eps, nullptr);
    const int offset = pos0 * Hkv * D;
    attn_prep(qfull, k.p + offset, v.p + offset, norm, norm, q, kc, vc, T, H, Hkv, D, sh.n_rot,
              sh.rope_base, pos, sh.eps, nullptr);
    qsa_attention(q, kc, vc, qfull, sel, n_sel, out, T, sh, pos, scale, scratch, nullptr);
    CUDA_CHECK(cudaGetLastError());

    // Apply the same norm and partial RoPE to the original keys, keeping FP32 throughout.
    attn_prep_bnkv(nullptr, k, nullptr, norm, nullptr, n_kv, 0, Hkv, D, sh.n_rot,
                   sh.rope_base, zero, sh.eps, nullptr);
    reference_k<<<T * H, 32>>>(q.p, k.p, v.p, qfull.p, sel.p, n_sel.p, pos0, ref.p);
    CUDA_CHECK(cudaGetLastError());
    return case_result(name, mode, out, ref, out.n, gate);
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && (argc != 3 || strcmp(argv[1], "--filter") != 0)) {
        fprintf(stderr, "Usage: %s [--filter substring]\n", argv[0]);
        return 2;
    }
    const char * filter = argc == 3 ? argv[2] : "";
    int ran = 0, failed = 0;
    const struct { const char * mode; double gate; } controls[] = {
        {"f16", 1.e-3}, {"q8", 0.05}, {"fp8", 0.10}, {"nvfp4", 0.20}
    };
    for (const auto & c : controls) {
        for (int T : {1, 5}) {
            const std::string name = "kvq/T=" + std::to_string(T);
            if ((name + " mode=" + c.mode).find(filter) == std::string::npos) continue;
            ++ran;
            if (!kvq_case(name, c.mode, T, c.gate)) ++failed;
        }
    }
    if (!ran) fprintf(stderr, "No cases matched '%s'\n", filter);
    return !ran || failed ? 1 : 0;
}
