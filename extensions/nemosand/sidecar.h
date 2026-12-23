// NemoSand PLE sidecar: owns the single-shard GGUF table, the folded KV/gate
// adapters (KV storage per runtime.kv_precision: Q8_0 76 MiB quantized at
// load, F16 151 MiB exact halves, or F32 302 MiB exact — the F32 footprint
// matters against the stage KV budget on 16 GiB cards), and the per-window
// gather scratch. prepare() stages the selected live table rows into pinned
// mapped host memory (dead items stage nothing and read no table bytes);
// gather() dequantizes those rows on the caller's stream, scatters them into
// the token-major [T][n_cols][head_dim] engram buffer, and uploads the
// per-token liveness mask. The caller projects the engram rows through
// kv_matrix() into kv_output() (quantized GEMV for Q8_0 via engram_act(),
// float GEMV for F16, cuBLAS/GEMV F32 for F32) and injects the result with
// nemosand_gate(). The cleanroom_v3 profile (adapter.kind == "cleanroom_v3")
// instead loads its W_key/W_val/norms/gate scalars from one safetensors file
// (kv_path) and injects via apply_cleanroom() + cleanroom_gate(); the table,
// bridge, hash and gather pipeline are identical.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "nemosand/config.h"
#include "nemosand/hash.h"
#include "core/gguf_model.h"
#include "core/util.h"
#include "kernels/gemv.h"

namespace bnk {

// Gate parameters by value; live_keep is the separate per-token 0/1 mask.
struct NemosandGateParams {
    float alpha = 0.f;
    float tau = 0.f;
    float smooth_temp = 0.f;
    float mask[3] = {0.f, 0.f, 0.f};
};

// S[t][s][e] += kv[t][3E + e] * gate, gate from the RMS-normalized
// residual/key dot for stream s (see ops.cu). Masked streams and
// dead tokens keep S bit-for-bit (their blocks return before any store).
void nemosand_gate(float * S, const float * kv, const float * gate_w, const float * live_keep, int T, int E,
                   float eps, NemosandGateParams params, cudaStream_t s);

// cleanroom_v3 profile (see README): S_stream2 += alpha_gamma * g * v with
// g = sigmoid(dot(RMSNorm(S2, norm_h), RMSNorm(k, norm_k)) / sqrt(E) + bias),
// zeroed below tau and for dead tokens; streams 0/1 untouched. k/v are
// [T][E] rows already projected from the RMSNormed engram rows.
void cleanroom_gate(float * S, const float * k_rows, const float * v_rows, const float * norm_h,
                    const float * norm_k, const float * live_keep, int T, int E, float eps, float tau,
                    float bias, float alpha_gamma, cudaStream_t s);

// Copies each compact dequantized row (head_dim floats) to out + dst_offsets[i].
void nemosand_scatter_rows(const float * compact, const int64_t * dst_offsets, float * out, int64_t n_rows,
                           int head_dim, cudaStream_t s);

class NemosandSidecar {
public:
    explicit NemosandSidecar(const NemosandConfig & cfg);
    ~NemosandSidecar();
    NemosandSidecar(const NemosandSidecar &) = delete;
    NemosandSidecar & operator=(const NemosandSidecar &) = delete;
    NemosandSidecar(NemosandSidecar &&) = delete;
    NemosandSidecar & operator=(NemosandSidecar &&) = delete;

    // Validates every row of every live item (items.size() must equal T, a
    // live item carries n_cols rows, a dead item none), copies the live rows
    // in token-then-column order into the pinned staging buffer, and records
    // the liveness mask and scatter destinations. Dead items read no table
    // bytes. Throws without mutating the previous prepared state.
    //
    // Synchronization contract: gather() records an event when its
    // dequantize/scatter kernels complete on the caller's stream, and
    // prepare() waits only for that event before overwriting or freeing the
    // staging buffer — so a queued dequantize from the previous window can
    // never race the host copies below, while the rest of that window's
    // work already queued behind the gather (KV projection, gate, blocks)
    // keeps running. That is what lets the next chunk's preparation overlap
    // the current chunk's compute instead of draining the whole stream.
    // Callers therefore need no synchronization of their own between
    // windows; the gather stream must still be alive at the next prepare().
    void prepare(const std::vector<NemosandHashItem> & items, int T);
    // Ask the kernel to read the pages holding these global table rows
    // (ahead of the prepare() that will copy them). Throws on a row outside
    // the table, like prepare(). Reads no bytes itself and stages nothing.
    void prefetch_rows(const std::vector<uint64_t> & global_rows);
    // Dequantizes the staged rows on `stream`, zeroes the engram buffer,
    // scatters the live rows into it, and uploads the liveness mask.
    void gather(cudaStream_t stream);
    // cleanroom_v3 only: consumes the gathered engram rows in place
    // (RMSNorm with norm_e, then the W_key/W_val projections chunked like the
    // legacy f16 path) and injects into stream 2 of S via cleanroom_gate.
    // Call exactly once per gather() (a second call would re-normalize the
    // already-normalized engram rows). alpha=0 (or gamma=0) is an exact no-op.
    void apply_cleanroom(float * S, int T, float alpha, cudaStream_t stream);
    // Legacy RNA4219 only: projects the gathered engram rows through the KV
    // adapter (q8_0 chunked GEMV via engram_act, f16 chunked float GEMV, f32
    // via the caller's mm_f32) and injects via nemosand_gate. The caller has
    // already gathered; this consumes the engram rows without mutating them.
    void apply_rna4219(float * S, int T, cudaStream_t stream,
                       const std::function<void(const QMat &, const float *, int64_t, int, float *,
                                                int64_t)> & mm_f32);
    // Quantizes the gathered engram rows on `stream` into the scratch ActQ8
    // (sized by reserve()/prepare(), so no allocation moves after capture).
    const ActQ8 & engram_act(cudaStream_t stream);
    // Pre-sizes every per-window scratch buffer (pinned staging, engram,
    // compact rows, scatter offsets, kv_out, liveness) for windows of up to
    // max_T tokens, once at install, so no buffer grows, frees or moves after
    // a CUDA graph has been captured over gather()/mm/gate. prepare() reuses
    // the reserved host vectors in place, keeping their data pointers stable
    // for the graph's captured host->device copies.
    void reserve(int max_T);
    // Graph mode: stage a full T*n_cols rows for every window (dead tokens
    // stage table row 0, whose projected values the gate ignores via
    // live_keep==0), so the dequantize/scatter row counts are a pure function
    // of T and a graph captured for one window replays correctly for the next
    // window of the same T regardless of its liveness pattern. Off (eager):
    // only live rows are staged and dead engram rows stay zero.
    void set_pad_all_rows(bool on) { pad_all_rows_ = on; }
    bool pad_all_rows() const { return pad_all_rows_; }

    int layer() const { return layer_; }
    int n_cols() const { return n_cols_; }
    int row_dim() const { return row_dim_; }
    int head_dim() const { return head_dim_; }
    int hidden_dim() const { return hidden_dim_; }
    int streams() const { return streams_; }
    int prepared_T() const { return prepared_T_; }
    float rms_eps() const { return eps_; }
    NemosandGateParams gate_params() const { return params_; }

    const QMat & kv_matrix() const { return kv_mat_; }            // [kv_rows][kv_cols], device (Q8_0/F16/F32 per runtime.kv_precision)
    const std::string & kv_precision() const { return kv_precision_; }
    const float * gate_weights() const { return gate_.p; }        // [streams][E], device
    const float * engram_rows() const { return engram_.p; }       // [T][n_cols][head_dim], device
    float * kv_output() const { return kv_out_.p; }               // [T][(streams+1)*E], device
    const float * live_keep() const { return live_dev_.p; }       // [T] 0/1, device (valid after gather)

    // cleanroom_v3 profile (adapter.kind == "cleanroom_v3"; legacy otherwise).
    bool cleanroom() const { return cleanroom_; }
    const QMat & key_matrix() const { return key_mat_; }          // [E][row_dim] F16, device
    const QMat & val_matrix() const { return val_mat_; }          // [E][row_dim] F16, device
    const float * norm_e() const { return norm_e_.p; }            // [row_dim] device
    const float * norm_h() const { return norm_h_.p; }            // [E] device
    const float * norm_k() const { return norm_k_.p; }            // [E] device
    float gate_tau() const { return tau_; }                       // safetensors metadata calibrated_tau
    float gate_bias() const { return gate_bias_; }
    float gate_gamma() const { return gamma_; }

private:
    // Profile loaders, dispatched from the ctor by adapter.kind after the
    // shared table load (implementations in rna4219_adapter.cpp /
    // cleanroom_adapter.cpp).
    void load_rna4219_adapter(const NemosandConfig & cfg);
    void load_cleanroom_adapter(const NemosandConfig & cfg);
    void ensure_pinned(size_t bytes);
    void willneed_locals(const std::vector<uint64_t> & locals);  // batched MADV_WILLNEED for not-yet-seen table pages
    void wait_gather_done();  // wait for the most recent gather's dequantize/scatter (not the whole stream)

    int layer_ = 1;
    int n_cols_ = 0, row_dim_ = 0, head_dim_ = 0, hidden_dim_ = 0, streams_ = 0;
    float eps_ = 0.f;
    NemosandGateParams params_{};

    GgufModel table_;                       // keeps the single-shard mapping alive
    const uint8_t * table_data_ = nullptr;  // row zero of the table tensor
    int table_type_ = GGML_TYPE_Q8_0;
    int64_t table_rows_ = 0;
    size_t table_row_bytes_ = 0;
    uint64_t row_base_ = 0;

    // Legacy RNA4219 profile buffers (rna4219_adapter.cpp): the folded KV
    // matrix (kv_dev_ F32 path only, kv16_ F16 path only, kv_mat_ Q8_0 path),
    // the per-stream gate weights, and the gate params (params_ above).
    DevBuf<float> kv_dev_, gate_, engram_, compact_, kv_out_, live_dev_;  // kv_dev_: F32 path only
    DevBuf<uint16_t> kv16_;                                             // F16 path only
    // cleanroom_v3 only (cleanroom_adapter.cpp): BF16 adapter matrices converted to F16 at load, the
    // RMSNorm gains, the per-window k/v projection outputs, and the gate
    // scalars (tau from safetensors metadata, bias/gamma F32 tensors).
    bool cleanroom_ = false;
    DevBuf<half> key16_, val16_;
    DevBuf<float> norm_e_, norm_h_, norm_k_, k_out_, v_out_;
    QMat key_mat_{}, val_mat_{};
    float tau_ = 0.705f, gate_bias_ = 0.f, gamma_ = 0.f;
    DevBuf<int64_t> scatter_dev_;
    DevBuf<int8_t> actq_;
    DevBuf<float> actd_;
    DevBuf<int16_t> acts_;
    ActQ8 act_{};
    void * kv_alloc_ = nullptr;  // upload_matrix allocation behind kv_mat_ (Q8 path)
    std::string kv_precision_ = "q8_0";
    QMat kv_mat_{};

    std::vector<uint64_t> page_seen_;    // one bit per table page already WILLNEED-ed (1.7 MB for 52 GB)
    uintptr_t page_base_ = 0;            // page-aligned table_data_
    size_t page_count_ = 0;
    int page_bits_ = 12;
    uint8_t * staged_host_ = nullptr;  // cudaHostAllocMapped; staged_dev_ is its device alias
    void * staged_dev_ = nullptr;
    size_t staged_cap_ = 0;
    int device_ = 0;
    cudaEvent_t gather_done_ = nullptr;  // recorded by gather(); prepare()/reserve() wait on it
    bool gather_pending_ = false;        // a gather has not been waited on yet
    bool gather_captured_ = false;       // the pending gather ran under graph capture (no event recorded)
    cudaStream_t last_stream_ = nullptr; // gather stream (fallback sync for captured gathers)

    std::vector<float> live_host_;
    std::vector<int64_t> scatter_host_;
    bool pad_all_rows_ = false;
    size_t staged_rows_ = 0;
    int prepared_T_ = 0;
    bool prepared_ = false;
};

}  // namespace bnk
