// cleanroom_v3 profile only: loading the safetensors graft adapter
// (W_key/W_val BF16, RMSNorm gains, gate scalars) and the per-window
// apply. The shared table/gather pipeline lives in sidecar.cpp; see sidecar.h.
#include "nemosand/sidecar.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

#include "ggml.h"
#include "kernels/ops.h"
#include "server/json.h"

namespace bnk {
namespace {

[[noreturn]] void fail(const std::string & msg) { throw std::runtime_error("nemosand: " + msg); }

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

uint32_t le_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

void ensure_dev_float(DevBuf<float> & b, size_t count) {
    if (count > b.n) b.alloc(count);
}

// ---- cleanroom_v3 safetensors adapter ---------------------------------------
// Minimal reader for the single-file safetensors adapter: u64 little-endian
// header length, a JSON header object (parsed with the shared server/json.h
// parser; numbers arrive as doubles, exact for these shapes/offsets), then
// raw tensor bytes at 8 + hdr_len + data_offsets.
struct StTensor {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0, off1 = 0;  // relative to the data base
};

struct StFile {
    std::vector<uint8_t> bytes;
    uint64_t data_base = 0;  // 8 + header length
    std::map<std::string, StTensor> tensors;
    std::map<std::string, std::string> metadata;  // __metadata__ string entries
};

std::string st_shape_str(const std::vector<int64_t> & shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) s += (i ? "," : "") + std::to_string(shape[i]);
    return s + "]";
}

StFile load_safetensors(const std::string & path) {
    StFile st;
    st.bytes = read_bytes(path, "cleanroom adapter");
    if (st.bytes.size() < 8) fail("cleanroom adapter file too small: " + path);
    uint64_t hdr_len = 0;
    for (int i = 0; i < 8; ++i) hdr_len |= (uint64_t) st.bytes[(size_t) i] << (8 * i);
    if (hdr_len > st.bytes.size() - 8)
        fail("cleanroom adapter header length out of bounds: " + path);
    st.data_base = 8 + hdr_len;
    Json root;
    try {
        root = Json::parse(std::string((const char *) st.bytes.data() + 8, (size_t) hdr_len));
    } catch (const std::exception & e) {
        fail("cleanroom adapter header JSON invalid in " + path + ": " + e.what());
    }
    if (root.kind != Json::Obj) fail("cleanroom adapter header must be a JSON object: " + path);
    auto u64_num = [&](const Json & v, const std::string & what) {
        if (v.kind != Json::Num || !std::isfinite(v.n) || std::floor(v.n) != v.n || v.n < 0 ||
            v.n > 9007199254740991.0)
            fail("cleanroom " + what + " must be a nonnegative integer in " + path);
        return (uint64_t) v.n;
    };
    for (const auto & kv : root.o) {
        const std::string & name = kv.first;
        const Json & v = kv.second;
        if (name == "__metadata__") {
            if (v.kind != Json::Obj) fail("cleanroom __metadata__ must be an object in " + path);
            for (const auto & mkv : v.o)
                if (mkv.second.kind == Json::Str) st.metadata[mkv.first] = mkv.second.s;
            continue;
        }
        if (v.kind != Json::Obj || !v.has("dtype") || v["dtype"].kind != Json::Str || !v.has("shape") ||
            v["shape"].kind != Json::Arr || !v.has("data_offsets") || v["data_offsets"].kind != Json::Arr ||
            v["data_offsets"].a.size() != 2)
            fail("cleanroom tensor '" + name + "' header malformed in " + path);
        StTensor t;
        t.dtype = v["dtype"].s;
        for (const Json & d : v["shape"].a) t.shape.push_back((int64_t) u64_num(d, "tensor '" + name + "' shape"));
        t.off0 = u64_num(v["data_offsets"].a[0], "tensor '" + name + "' data_offsets");
        t.off1 = u64_num(v["data_offsets"].a[1], "tensor '" + name + "' data_offsets");
        if (t.off1 < t.off0 || t.off1 > st.bytes.size() - (size_t) st.data_base)
            fail("cleanroom tensor '" + name + "' data_offsets out of bounds in " + path);
        st.tensors[name] = std::move(t);
    }
    return st;
}

const StTensor & st_require(const StFile & st, const std::string & path, const std::string & name) {
    const auto it = st.tensors.find(name);
    if (it == st.tensors.end()) fail("cleanroom adapter missing tensor '" + name + "' in " + path);
    return it->second;
}

size_t st_dtype_size(const std::string & dtype, const std::string & name) {
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "F32") return 4;
    fail("cleanroom tensor '" + name + "' has unsupported dtype '" + dtype + "' (want BF16 or F32)");
}

void st_expect_shape(const StTensor & t, const std::string & path, const std::string & name,
                     const std::vector<int64_t> & want) {
    if (t.shape != want)
        fail("cleanroom tensor '" + name + "' shape " + st_shape_str(t.shape) + " in " + path +
             ", expected " + st_shape_str(want));
}

uint64_t st_numel_checked(const StFile & st, const StTensor & t, const std::string & name) {
    __int128 n = 1;
    for (int64_t d : t.shape) n *= d;
    const __int128 want = n * (int) st_dtype_size(t.dtype, name);
    if (want != (__int128) (t.off1 - t.off0))
        fail("cleanroom tensor '" + name + "' byte span " + std::to_string(t.off1 - t.off0) + " does not match " +
             "dtype/shape in the safetensors header");
    (void) st;
    return (uint64_t) n;
}

// F32 tensor (norms, gate scalars) decoded to host floats, shapes checked.
std::vector<float> st_f32_tensor(const StFile & st, const std::string & path, const std::string & name,
                                 const std::vector<int64_t> & want_shape) {
    const StTensor & t = st_require(st, path, name);
    if (t.dtype != "F32")
        fail("cleanroom tensor '" + name + "' dtype must be F32, got '" + t.dtype + "' in " + path);
    st_expect_shape(t, path, name, want_shape);
    const uint64_t n = st_numel_checked(st, t, name);
    const uint8_t * p = st.bytes.data() + (size_t) st.data_base + (size_t) t.off0;
    std::vector<float> out((size_t) n);
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t u = le_u32(p + 4 * (size_t) i);
        std::memcpy(&out[(size_t) i], &u, sizeof(u));
    }
    return out;
}

// BF16 [rows][cols] matrix uploaded as F16 (the legacy f16 KV path's layout).
void st_upload_bf16_as_f16(const StFile & st, const std::string & path, const std::string & name,
                           int64_t rows, int64_t cols, DevBuf<half> & buf, QMat & mat) {
    const StTensor & t = st_require(st, path, name);
    if (t.dtype != "BF16")
        fail("cleanroom tensor '" + name + "' dtype must be BF16, got '" + t.dtype + "' in " + path);
    st_expect_shape(t, path, name, {rows, cols});
    st_numel_checked(st, t, name);
    const uint8_t * p = st.bytes.data() + (size_t) st.data_base + (size_t) t.off0;
    std::vector<uint16_t> host((size_t) (rows * cols));
    std::vector<float> row_f32((size_t) cols);
    for (int64_t r = 0; r < rows; ++r) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) (p + (size_t) r * (size_t) cols * 2), row_f32.data(), cols);
        ggml_fp32_to_fp16_row(row_f32.data(), (ggml_fp16_t *) (host.data() + (size_t) r * (size_t) cols), cols);
    }
    buf.alloc(host.size());
    CUDA_CHECK(cudaMemcpy(buf.p, host.data(), host.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    mat = QMat{buf.p, GGML_TYPE_F16, rows, cols, (size_t) cols * sizeof(uint16_t)};
}

float st_tau(const StFile & st) {
    const auto it = st.metadata.find("calibrated_tau");
    if (it == st.metadata.end()) return 0.705f;
    char * end = nullptr;
    const double v = std::strtod(it->second.c_str(), &end);
    if (end == it->second.c_str() || *end != '\0' || !std::isfinite(v))
        fail("cleanroom metadata calibrated_tau is not a number: '" + it->second + "'");
    return (float) v;
}

}  // namespace

void NemosandSidecar::load_cleanroom_adapter(const NemosandConfig & cfg) {
    // cleanroom_v3: one safetensors file (kv_path) carries W_key/W_val
    // (BF16 [E][row_dim]), the three RMSNorm gains, and the gate_bias /
    // gamma scalars; tau comes from __metadata__.calibrated_tau. The
    // matrices upload as F16 (mirroring the legacy f16 KV path),
    // the norms as F32. Shapes must match the recipient hidden dim and
    // the hash-derived row_dim exactly.
    const StFile st = load_safetensors(cfg.adapter.kv_path);
    st_upload_bf16_as_f16(st, cfg.adapter.kv_path, "layer1.engram_graft.w_key.weight", hidden_dim_,
                          row_dim_, key16_, key_mat_);
    st_upload_bf16_as_f16(st, cfg.adapter.kv_path, "layer1.engram_graft.w_val.weight", hidden_dim_,
                          row_dim_, val16_, val_mat_);
    auto up_norm = [&](const char * name, int64_t n, DevBuf<float> & buf) {
        const std::vector<float> v = st_f32_tensor(st, cfg.adapter.kv_path, name, {n});
        buf.alloc(v.size());
        CUDA_CHECK(cudaMemcpy(buf.p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
    };
    up_norm("layer1.engram_graft.norm_e.weight", row_dim_, norm_e_);
    up_norm("layer1.engram_graft.norm_h.weight", hidden_dim_, norm_h_);
    up_norm("layer1.engram_graft.norm_k.weight", hidden_dim_, norm_k_);
    gate_bias_ = st_f32_tensor(st, cfg.adapter.kv_path, "layer1.engram_graft.gate_bias", {1})[0];
    gamma_ = st_f32_tensor(st, cfg.adapter.kv_path, "layer1.engram_graft.gamma", {1})[0];
    tau_ = st_tau(st);
    kv_precision_ = "cleanroom_v3";
}

void NemosandSidecar::apply_cleanroom(float * S, int T, float alpha, cudaStream_t stream) {
    if (!cleanroom_) fail("apply_cleanroom: sidecar is not in cleanroom_v3 mode");
    if (!prepared_) fail("apply_cleanroom: prepare() must be called first");
    if (T != prepared_T_)
        fail("apply_cleanroom: T (" + std::to_string(T) + ") != prepared T (" +
             std::to_string(prepared_T_) + ")");
    if (T <= 0 || alpha == 0.f || gamma_ == 0.f) return;  // exact no-op: S untouched
    if (!S) fail("apply_cleanroom: null S");
    ensure_dev_float(k_out_, (size_t) T * hidden_dim_);
    ensure_dev_float(v_out_, (size_t) T * hidden_dim_);
    // In place on engram_: rmsnorm_rows first reduces the whole row, then
    // writes each element from the value it just read at that index, so
    // y == x (same row stride) cannot corrupt the normalization.
    rmsnorm_rows(engram_.p, norm_e_.p, engram_.p, T, row_dim_, row_dim_, row_dim_, eps_, stream);
    for (int t0 = 0; t0 < T; t0 += kMaxGemvRows) {
        const int n = std::min(kMaxGemvRows, T - t0);
        gemv(key_mat_, nullptr, engram_.p + (size_t) t0 * row_dim_, row_dim_, n,
             k_out_.p + (size_t) t0 * hidden_dim_, hidden_dim_, false, stream);
        gemv(val_mat_, nullptr, engram_.p + (size_t) t0 * row_dim_, row_dim_, n,
             v_out_.p + (size_t) t0 * hidden_dim_, hidden_dim_, false, stream);
    }
    check_launch("nemosand cleanroom projections");
    cleanroom_gate(S, k_out_.p, v_out_.p, norm_h_.p, norm_k_.p, live_dev_.p, T, hidden_dim_, eps_, tau_,
                   gate_bias_, alpha * gamma_, stream);
}

}  // namespace bnk
