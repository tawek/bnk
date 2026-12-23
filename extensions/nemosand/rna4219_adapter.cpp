// Legacy RNA4219 profile only: loading the folded KV/gate .bin adapters and
// the per-window projection + gate application. The shared table/gather
// pipeline lives in sidecar.cpp; see sidecar.h.
#include "nemosand/sidecar.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "ggml.h"

namespace bnk {
namespace {

namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string & msg) { throw std::runtime_error("nemosand: " + msg); }

uint64_t stat_regular(const std::string & path, const std::string & what) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) fail("missing " + what + " file: " + path);
    const uint64_t size = fs::file_size(path, ec);
    if (ec) fail("cannot stat " + what + " file: " + path);
    return size;
}

std::vector<uint8_t> read_bytes(const std::string & path, const std::string & what) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot read " + what + " file: " + path);
    in.seekg(0, std::ios::end);
    const std::streampos end = in.tellg();
    if (end < 0) fail("cannot read " + what + " file: " + path);
    std::vector<uint8_t> bytes((size_t) end);
    in.seekg(0, std::ios::beg);
    if (!bytes.empty() && !in.read((char *) bytes.data(), (std::streamsize) bytes.size()))
        fail("cannot read " + what + " file: " + path);
    return bytes;
}

// The raw adapters are little-endian on disk whatever the host byte order:
// every element is assembled byte by byte.
uint16_t le_u16(const uint8_t * p) { return (uint16_t) (p[0] | ((uint16_t) p[1] << 8)); }
uint32_t le_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

}  // namespace

void NemosandSidecar::load_rna4219_adapter(const NemosandConfig & cfg) {
    const double alpha = cfg.runtime.alpha, tau = cfg.runtime.tau, smooth = cfg.runtime.smooth_temp;
    params_.alpha = (float) alpha;
    params_.tau = (float) tau;
    params_.smooth_temp = (float) smooth;
    for (int s = 0; s < 3; ++s) params_.mask[s] = (float) cfg.runtime.stream_mask[s];

    if (cfg.adapter.endian != "little")
        fail("adapter endian must be 'little', got '" + cfg.adapter.endian + "'");
    if (cfg.adapter.kv_format != "f16") fail("adapter kv_format must be 'f16' in this spike");
    if (cfg.adapter.gate_format != "f32") fail("adapter gate_format must be 'f32' in this spike");

    const int64_t kv_rows = (int64_t) (streams_ + 1) * hidden_dim_;  // 3 key streams + 1 value
    if (cfg.adapter.kv_rows != kv_rows || cfg.adapter.kv_cols != row_dim_ || cfg.adapter.gate_rows != streams_ ||
        cfg.adapter.gate_cols != hidden_dim_)
        fail("declared adapter shapes (kv_rows=" + std::to_string(cfg.adapter.kv_rows) +
             ", kv_cols=" + std::to_string(cfg.adapter.kv_cols) + ", gate_rows=" +
             std::to_string(cfg.adapter.gate_rows) + ", gate_cols=" + std::to_string(cfg.adapter.gate_cols) +
             ") do not match the derived shapes (kv_rows=" + std::to_string(kv_rows) +
             ", kv_cols=" + std::to_string(row_dim_) + ", gate_rows=" + std::to_string(streams_) +
             ", gate_cols=" + std::to_string(hidden_dim_) + ")");
    const __int128 kv_want = (__int128) kv_rows * row_dim_ * 2;
    const __int128 gate_want = (__int128) streams_ * hidden_dim_ * 4;
    if ((__int128) stat_regular(cfg.adapter.kv_path, "adapter kv") != kv_want)
        fail("adapter kv file bytes mismatch: " + cfg.adapter.kv_path + ", expected " +
             std::to_string((uint64_t) kv_want) + " bytes (kv_rows*kv_cols*2)");
    if ((__int128) stat_regular(cfg.adapter.gate_path, "adapter gate") != gate_want)
        fail("adapter gate file bytes mismatch: " + cfg.adapter.gate_path + ", expected " +
             std::to_string((uint64_t) gate_want) + " bytes (gate_rows*gate_cols*4)");

    // F16 KV adapter: little-endian halves converted to F32 on the host and
    // uploaded once; the F32 gate adapter likewise. Documented row order:
    // KV output rows [0, E), [E, 2E), [2E, 3E) are the stream keys, [3E, 4E)
    // the shared value; gate rows are per stream.
    {
        const std::vector<uint8_t> bytes = read_bytes(cfg.adapter.kv_path, "adapter kv");
        // read_bytes re-derives the size from the file it actually read; if the
        // file shrank since the stat check above, fail instead of indexing
        // past the returned buffer in the conversion loop below.
        if ((__int128) bytes.size() != kv_want)
            fail("adapter kv file bytes mismatch: " + cfg.adapter.kv_path + " read " +
                 std::to_string(bytes.size()) + " bytes, expected " + std::to_string((uint64_t) kv_want) +
                 " bytes (file changed during load?)");
        std::vector<float> host((size_t) (kv_rows * row_dim_));
        for (size_t i = 0; i < host.size(); ++i) host[i] = ggml_fp16_to_fp32(le_u16(bytes.data() + 2 * i));
        kv_precision_ = cfg.runtime.kv_precision;
        if (kv_precision_ == "q8_0") {
            // Quantized to Q8_0 at load (76 MiB vs 302 MiB F32): the stage KV
            // budget on 16 GiB cards cannot spare the F32 footprint.
            const size_t rb = ggml_row_size(GGML_TYPE_Q8_0, row_dim_);
            std::vector<uint8_t> q(rb * (size_t) kv_rows);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, host.data(), q.data(), 0, kv_rows, row_dim_, nullptr);
            kv_mat_ = upload_matrix(q.data(), GGML_TYPE_Q8_0, kv_rows, row_dim_, rb, true, &kv_alloc_);
        } else if (kv_precision_ == "f16") {
            // The file bytes are already little-endian F16 halves in row order.
            kv16_.alloc(host.size());
            CUDA_CHECK(cudaMemcpy(kv16_.p, bytes.data(), host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            kv_mat_ = QMat{kv16_.p, GGML_TYPE_F16, kv_rows, row_dim_, (size_t) row_dim_ * sizeof(uint16_t)};
        } else {  // "f32": exact
            kv_dev_.alloc(host.size());
            CUDA_CHECK(cudaMemcpy(kv_dev_.p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
            kv_mat_ = QMat{kv_dev_.p, GGML_TYPE_F32, kv_rows, row_dim_, (size_t) row_dim_ * sizeof(float)};
        }
    }
    {
        const std::vector<uint8_t> bytes = read_bytes(cfg.adapter.gate_path, "adapter gate");
        if ((__int128) bytes.size() != gate_want)
            fail("adapter gate file bytes mismatch: " + cfg.adapter.gate_path + " read " +
                 std::to_string(bytes.size()) + " bytes, expected " + std::to_string((uint64_t) gate_want) +
                 " bytes (file changed during load?)");
        std::vector<float> host((size_t) streams_ * hidden_dim_);
        for (size_t i = 0; i < host.size(); ++i) {
            const uint32_t u = le_u32(bytes.data() + 4 * i);
            std::memcpy(&host[i], &u, sizeof(u));
        }
        gate_.alloc(host.size());
        CUDA_CHECK(cudaMemcpy(gate_.p, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
}

void NemosandSidecar::apply_rna4219(
    float * S, int T, cudaStream_t stream,
    const std::function<void(const QMat &, const float *, int64_t, int, float *, int64_t)> & mm_f32) {
    if (kv_precision_ == "q8_0") {
        // GEMV windows are at most kMaxGemvRows; prefill chunks are larger.
        const ActQ8 & act = engram_act(stream);
        const QMat & W = kv_mat_;
        for (int t0 = 0; t0 < T; t0 += kMaxGemvRows) {
            const int n = std::min(kMaxGemvRows, T - t0);
            ActQ8 sub = act_rows(act, t0);
            gemv(W, &sub, nullptr, 0, n, kv_out_.p + (size_t) t0 * W.rows, W.rows, false, stream);
        }
        check_launch("nemosand kv q8_0");
    } else if (kv_precision_ == "f16") {
        // Float GEMV in <=16-row windows (mm_f32's cuBLAS branch needs F32 data).
        const QMat & W = kv_mat_;
        for (int t0 = 0; t0 < T; t0 += kMaxGemvRows) {
            const int n = std::min(kMaxGemvRows, T - t0);
            gemv(W, nullptr, engram_.p + (size_t) t0 * row_dim_, row_dim_, n, kv_out_.p + (size_t) t0 * W.rows,
                 W.rows, false, stream);
        }
        check_launch("nemosand kv f16");
    } else {
        const QMat & W = kv_mat_;
        mm_f32(W, engram_.p, row_dim_, T, kv_out_.p, W.rows);
    }
    nemosand_gate(S, kv_out_.p, gate_.p, live_dev_.p, T, hidden_dim_, eps_, params_, stream);
}

}  // namespace bnk
