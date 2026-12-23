// Shared NemoSand kernel: the compact-row scatter used by
// NemosandSidecar::gather. Profile gates live in rna4219_ops.cu /
// cleanroom_ops.cu.
#include "nemosand/sidecar.h"

#include <cmath>
#include <stdexcept>

namespace bnk {
namespace {

// one block per compact row
__global__ void nemosand_scatter_k(const float * __restrict__ compact, const int64_t * __restrict__ dst,
                                   float * __restrict__ out, int head_dim) {
    const int64_t row = blockIdx.x;
    const float * src = compact + (size_t) row * head_dim;
    float * d = out + dst[row];
    for (int j = threadIdx.x; j < head_dim; j += blockDim.x) d[j] = src[j];
}

}  // namespace

void nemosand_scatter_rows(const float * compact, const int64_t * dst_offsets, float * out, int64_t n_rows,
                           int head_dim, cudaStream_t s) {
    if (n_rows <= 0 || head_dim <= 0) return;
    if (!compact || !dst_offsets || !out)
        throw std::runtime_error("nemosand: nemosand_scatter_rows got a null pointer");
    if (n_rows > 0x7fffffffLL) throw std::runtime_error("nemosand: scatter row count overflows the grid");
    nemosand_scatter_k<<<(unsigned) n_rows, 256, 0, s>>>(compact, dst_offsets, out, head_dim);
    check_launch("nemosand_scatter_rows");
}

}  // namespace bnk
