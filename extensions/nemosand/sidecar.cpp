#include "nemosand/sidecar.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <thread>

#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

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

void ensure_dev_float(DevBuf<float> & b, size_t count) {
    if (count > b.n) b.alloc(count);
}

}  // namespace

NemosandSidecar::NemosandSidecar(const NemosandConfig & cfg) {
    if (!cfg.active())
        fail("sidecar requires an active config (runtime.enabled and alpha != 0)");
    layer_ = cfg.layer;
    streams_ = cfg.streams;
    hidden_dim_ = cfg.hidden_dim;
    head_dim_ = cfg.hash.head_dim;
    if (streams_ != 3) fail("streams must be 3 in this spike, got " + std::to_string(streams_));
    if (hidden_dim_ < 1) fail("hidden_dim (E) must be positive");
    if (cfg.hash.ngram < 2 || cfg.hash.heads < 1 || head_dim_ < 1) fail("hash ngram/heads/head_dim must be >= 2/1/1");
    const int64_t n_cols_wide = (int64_t) (cfg.hash.ngram - 1) * cfg.hash.heads;
    const int64_t row_dim_wide = n_cols_wide * head_dim_;
    if (n_cols_wide != cfg.n_cols || row_dim_wide != cfg.row_dim)
        fail("derived dimensions (n_cols=" + std::to_string(n_cols_wide) + ", row_dim=" +
             std::to_string(row_dim_wide) + ") do not match the config (n_cols=" + std::to_string(cfg.n_cols) +
             ", row_dim=" + std::to_string(cfg.row_dim) + ")");
    n_cols_ = cfg.n_cols;
    row_dim_ = cfg.row_dim;

    const double alpha = cfg.runtime.alpha, tau = cfg.runtime.tau, smooth = cfg.runtime.smooth_temp;
    if (!std::isfinite(alpha) || !(alpha > 0)) fail("runtime.alpha must be positive when enabled");
    if (!std::isfinite(tau) || tau < 0 || !std::isfinite(smooth) || smooth < 0)
        fail("runtime.tau and runtime.smooth_temp must be finite and nonnegative");
    if (cfg.runtime.keep != 1.0) fail("runtime.keep must be 1.0 in this spike");
    if (!(cfg.runtime.rms_eps > 0) || !std::isfinite(cfg.runtime.rms_eps)) fail("runtime.rms_eps must be positive");
    for (int s = 0; s < 3; ++s) {
        const double m = cfg.runtime.stream_mask[s];
        if (!std::isfinite(m) || m < 0 || m > 1) fail("runtime.stream_mask entries must be in [0,1]");
    }
    eps_ = (float) cfg.runtime.rms_eps;

    if (cfg.tokenizer.token_map_endian != "little")
        fail("token_map endian must be 'little', got '" + cfg.tokenizer.token_map_endian + "'");
    if (!cfg.adapter.kind.empty() && cfg.adapter.kind != "cleanroom_v3")
        fail("adapter kind must be '' or 'cleanroom_v3', got '" + cfg.adapter.kind + "'");
    cleanroom_ = cfg.adapter.kind == "cleanroom_v3";

    // Table: one shard, read-only mapping. A table row is one head_dim-wide
    // quant row (MXFP4 136 / Q8_0 272 bytes at width 256).
    const uint64_t table_size = stat_regular(cfg.table.path, "table");
    try {
        table_.open_single(cfg.table.path);
    } catch (const std::exception & e) {
        fail(std::string("table GGUF open failed: ") + cfg.table.path + " (" + e.what() + ")");
    }
    const TensorRef * tensor = table_.find(cfg.table.tensor);
    if (!tensor) fail("table tensor not found: " + cfg.table.tensor + " in " + cfg.table.path);
    const bool mx = tensor->type == GGML_TYPE_MXFP4, q8 = tensor->type == GGML_TYPE_Q8_0;
    if (!mx && !q8)
        fail("table tensor '" + cfg.table.tensor + "' has unsupported type " +
             std::string(ggml_type_name((ggml_type) tensor->type)) + " (expected MXFP4 or Q8_0)");
    if ((cfg.table.format == "mxfp4" && !mx) || (cfg.table.format == "q8_0" && !q8))
        fail("table format mismatch: config format '" + cfg.table.format + "' but tensor type is " +
             std::string(ggml_type_name((ggml_type) tensor->type)));
    if (tensor->n_dims != 2 || tensor->ne[2] != 1 || tensor->ne[3] != 1 || tensor->ne[0] != head_dim_ ||
        (head_dim_ % 32) != 0 || tensor->ne[1] <= 0)
        fail("table tensor shape mismatch: '" + cfg.table.tensor + "' is [" + std::to_string(tensor->ne[0]) +
             " x " + std::to_string(tensor->ne[1]) + "], expected head_dim=" + std::to_string(head_dim_) +
             " columns in whole 32-value blocks");
    table_type_ = (int) tensor->type;
    table_rows_ = tensor->ne[1];
    table_row_bytes_ = ggml_row_size(tensor->type, tensor->ne[0]);
    if (table_row_bytes_ != tensor->row_bytes() ||
        (__int128) table_rows_ * table_row_bytes_ != (__int128) tensor->nbytes)
        fail("table tensor row bytes mismatch for '" + cfg.table.tensor + "'");
    if ((__int128) tensor->file_offset + tensor->nbytes > table_size)
        fail("table tensor out of file bounds (incomplete table file): " + cfg.table.path);
    if ((__int128) cfg.table.row_base + table_rows_ > std::numeric_limits<uint64_t>::max())
        fail("table row_base + rows overflows the global row range");
    row_base_ = cfg.table.row_base;
    table_data_ = tensor->data;
    if (!table_data_) fail("table tensor has no mapped data: " + cfg.table.tensor);
    // No whole-table prefetch at load (the qwen4exp PLE path locks its table
    // in RAM; 52 GiB pinned beside the expert arena is not acceptable here).
    // prepare() batches MADV_WILLNEED for the window's not-yet-seen pages
    // instead (page_seen_ bitmap: most pages are touched once per prefill,
    // and a per-page syscall for already-resident pages would dominate).
    if (const long pg = sysconf(_SC_PAGESIZE); pg > 0) {
        page_bits_ = __builtin_ctzll((unsigned long long) pg);
        page_base_ = (uintptr_t) table_data_ & ~(uintptr_t) (pg - 1);
        page_count_ = (size_t) ((tensor->nbytes + (size_t) pg - 1) / (size_t) pg) + 1;
        page_seen_.assign((page_count_ + 63) / 64, 0);
    }

    if (cleanroom_)
        load_cleanroom_adapter(cfg);
    else
        load_rna4219_adapter(cfg);

    CUDA_CHECK(cudaGetDevice(&device_));
    CUDA_CHECK(cudaEventCreateWithFlags(&gather_done_, cudaEventDisableTiming));
}

NemosandSidecar::~NemosandSidecar() {
    if (gather_done_) cudaEventDestroy(gather_done_);
    if (kv_alloc_) cudaFree(kv_alloc_);
    if (staged_host_) cudaFreeHost(staged_host_);
}

void NemosandSidecar::wait_gather_done() {
    if (!gather_pending_) return;
    if (gather_captured_) {
        // The gather ran inside a captured graph: no host event was recorded
        // (synchronizing one is invalid), so fall back to the stream. Decode
        // rounds are synchronous anyway; the event path matters for eager
        // pipelined prefill, which is never captured.
        CUDA_CHECK(cudaStreamSynchronize(last_stream_));
    } else {
        CUDA_CHECK(cudaEventSynchronize(gather_done_));
    }
    gather_pending_ = false;
    gather_captured_ = false;
}

void NemosandSidecar::ensure_pinned(size_t bytes) {
    if (bytes <= staged_cap_) return;
    if (staged_host_) {
        cudaFreeHost(staged_host_);
        staged_host_ = nullptr;
        staged_dev_ = nullptr;
    }
    staged_cap_ = 0;
    if (bytes == 0) return;
    CUDA_CHECK(cudaHostAlloc((void **) &staged_host_, bytes, cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&staged_dev_, staged_host_, device_));
    staged_cap_ = bytes;
}

void NemosandSidecar::prepare(const std::vector<NemosandHashItem> & items, int T) {
    // A previous gather's dequantize may still be reading the staging buffer
    // through its mapped alias on that stream; same-stream queuing does not
    // order host writes against queued kernels, so wait for the gather event
    // before ensure_pinned can free the buffer or the copies below overwrite
    // it. Only the gather itself is waited on: work queued behind it on the
    // stream (projection, gate, blocks) keeps running meanwhile.
    wait_gather_done();
    if (T < 0) fail("prepare: T must be nonnegative");
    if (items.size() != (size_t) T)
        fail("prepare: items.size() (" + std::to_string(items.size()) + ") != T (" + std::to_string(T) + ")");
    std::vector<uint64_t> locals;
    std::vector<int64_t> offsets;
    std::vector<float> live((size_t) T, 0.f);
    for (int t = 0; t < T; ++t) {
        const NemosandHashItem & item = items[(size_t) t];
        if (item.dead) {
            if (!item.rows.empty()) fail("prepare: a dead item carries rows (hasher contract violation)");
            if (pad_all_rows_) {
                // Fixed-size staging for graph replay (see the header): table
                // row 0 fills the dead token's slices; the gate skips the
                // token (live_keep stays 0), so these values never reach S.
                for (int c = 0; c < n_cols_; ++c) {
                    locals.push_back(0);
                    offsets.push_back((int64_t) t * row_dim_ + (int64_t) c * head_dim_);
                }
            }
            continue;
        }
        if ((int64_t) item.rows.size() != n_cols_)
            fail("prepare: live item rows.size() (" + std::to_string(item.rows.size()) + ") != n_cols (" +
                 std::to_string(n_cols_) + ")");
        live[(size_t) t] = 1.f;
        for (int c = 0; c < n_cols_; ++c) {
            const uint64_t row = item.rows[(size_t) c];
            if (row < row_base_ || row - row_base_ >= (uint64_t) table_rows_)
                fail("prepare: global row " + std::to_string(row) + " outside the table row range [" +
                     std::to_string(row_base_) + ", " + std::to_string(row_base_ + (uint64_t) table_rows_) + ")");
            locals.push_back(row - row_base_);
            offsets.push_back((int64_t) t * row_dim_ + (int64_t) c * head_dim_);
        }
    }

    ensure_pinned(locals.size() * table_row_bytes_);
    if (T > 0) {
        ensure_dev_float(engram_, (size_t) T * row_dim_);
        ensure_dev_float(kv_out_, (size_t) T * (streams_ + 1) * hidden_dim_);
        ensure_dev_float(live_dev_, (size_t) T);
    }
    if (!locals.empty()) {
        ensure_dev_float(compact_, locals.size() * head_dim_);
        if (locals.size() > scatter_dev_.n) scatter_dev_.alloc(locals.size());
    }
    // Live rows only, token-then-column order; dead items touched nothing above.
    // Rows scatter over a multi-GiB table: ask the kernel for every row's pages
    // at once (MADV_WILLNEED starts the reads and returns), then copy in
    // parallel - a cold row otherwise costs a synchronous 4 KiB fault in series
    // (the DeepSeek engram gather pattern).
    {
        const size_t n = locals.size();
        willneed_locals(locals);
        auto copy_row = [&](size_t i) {
            std::memcpy(staged_host_ + i * table_row_bytes_, table_data_ + (size_t) locals[i] * table_row_bytes_,
                        table_row_bytes_);
        };
        if (n <= 4096) {
            for (size_t i = 0; i < n; ++i) copy_row(i);
        } else {
            std::atomic<size_t> next{0};
            auto worker = [&]() {
                for (size_t i; (i = next.fetch_add(1)) < n;) copy_row(i);
            };
            std::vector<std::thread> th;
            for (int i = 1; i < 8; ++i) th.emplace_back(worker);
            worker();
            for (auto & t : th) t.join();
        }
    }

    // Reuse the reserved host buffers in place (resize within capacity keeps
    // the data pointer): a captured graph's host->device copies bake in these
    // addresses, so they must not move between windows.
    live_host_.resize(live.size());
    std::copy(live.begin(), live.end(), live_host_.begin());
    scatter_host_.resize(offsets.size());
    std::copy(offsets.begin(), offsets.end(), scatter_host_.begin());
    staged_rows_ = locals.size();
    prepared_T_ = T;
    prepared_ = true;
}

void NemosandSidecar::willneed_locals(const std::vector<uint64_t> & locals) {
    if (locals.empty()) return;
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return;
    std::vector<uintptr_t> pages;
    pages.reserve(locals.size());
    for (uint64_t r : locals)
        pages.push_back((uintptr_t) (table_data_ + (size_t) r * table_row_bytes_) &
                        ~(uintptr_t) (page - 1));
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    // Skip pages already WILLNEED-ed this process lifetime: most of a
    // prefill's pages are resident after their first touch, and a madvise
    // syscall per resident page (~45K/chunk) costs more than the copies.
    // A page the kernel evicted meanwhile simply faults in during the
    // caller's memcpy — correctness unchanged.
    std::vector<uintptr_t> todo;
    todo.reserve(pages.size());
    for (uintptr_t a : pages) {
        const size_t idx = (size_t) ((a - page_base_) >> page_bits_);
        if (idx < page_count_) {
            uint64_t & word = page_seen_[idx >> 6];
            const uint64_t bit = 1ULL << (idx & 63);
            if (word & bit) continue;
            word |= bit;
        }
        todo.push_back(a);
    }
#ifdef SYS_process_madvise
    size_t done = 0;
    bool batch_ok = true;
    std::vector<iovec> iov;
    iov.reserve(1024);
    while (done < todo.size()) {
        iov.clear();
        for (size_t k = done; k < todo.size() && iov.size() < 1024; ++k)
            iov.push_back({(void *) todo[k], (size_t) page});
        const long r = syscall(SYS_process_madvise, (pid_t) 0, iov.data(), iov.size(), MADV_WILLNEED);
        if (r <= 0) {
            batch_ok = false;
            break;
        }
        done += (size_t) r;
    }
    if (batch_ok) return;
    todo.erase(todo.begin(), todo.begin() + (long) done);
#endif
    for (uintptr_t a : todo) madvise((void *) a, (size_t) page, MADV_WILLNEED);
}

void NemosandSidecar::prefetch_rows(const std::vector<uint64_t> & global_rows) {
    std::vector<uint64_t> locals;
    locals.reserve(global_rows.size());
    for (uint64_t row : global_rows) {
        if (row < row_base_ || row - row_base_ >= (uint64_t) table_rows_)
            fail("prefetch: global row " + std::to_string(row) + " outside the table row range [" +
                 std::to_string(row_base_) + ", " + std::to_string(row_base_ + (uint64_t) table_rows_) + ")");
        locals.push_back(row - row_base_);
    }
    willneed_locals(locals);
}

void NemosandSidecar::reserve(int max_T) {
    wait_gather_done();
    if (max_T <= 0) return;
    const size_t rows = (size_t) max_T * (size_t) n_cols_;
    ensure_pinned(rows * table_row_bytes_);
    ensure_dev_float(engram_, (size_t) max_T * row_dim_);
    ensure_dev_float(compact_, rows * (size_t) head_dim_);
    ensure_dev_float(kv_out_, (size_t) max_T * (streams_ + 1) * hidden_dim_);
    ensure_dev_float(live_dev_, (size_t) max_T);
    if (actq_.n < (size_t) max_T * (size_t) row_dim_) actq_.alloc((size_t) max_T * (size_t) row_dim_);
    if (actd_.n < (size_t) max_T * (row_dim_ / 32)) actd_.alloc((size_t) max_T * (row_dim_ / 32));
    if (acts_.n < (size_t) max_T * (row_dim_ / 16)) acts_.alloc((size_t) max_T * (row_dim_ / 16));
    if (scatter_dev_.n < rows) scatter_dev_.alloc(rows);
    if (cleanroom_) {
        ensure_dev_float(k_out_, (size_t) max_T * hidden_dim_);
        ensure_dev_float(v_out_, (size_t) max_T * hidden_dim_);
    }
    live_host_.resize((size_t) max_T);
    scatter_host_.resize(rows);
}

void NemosandSidecar::gather(cudaStream_t stream) {
    if (!prepared_) fail("gather: prepare() must be called first");
    // Recorded on every path: prepare()/reserve() wait for this event before
    // touching the staging buffer again (see wait_gather_done). Under graph
    // capture no event is recorded (the wait falls back to the stream).
    auto finish = [&]() {
        last_stream_ = stream;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
            status == cudaStreamCaptureStatusActive) {
            gather_captured_ = true;
            gather_pending_ = true;
            return;
        }
        gather_captured_ = false;
        if (!gather_done_) CUDA_CHECK(cudaEventCreateWithFlags(&gather_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(gather_done_, stream));
        gather_pending_ = true;
    };
    if (prepared_T_ == 0) {
        finish();
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(live_dev_.p, live_host_.data(), (size_t) prepared_T_ * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemsetAsync(engram_.p, 0, (size_t) prepared_T_ * row_dim_ * sizeof(float), stream));
    if (staged_rows_ == 0) {
        finish();
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(scatter_dev_.p, scatter_host_.data(), staged_rows_ * sizeof(int64_t),
                               cudaMemcpyHostToDevice, stream));
    // The staged rows live in mapped pinned host memory and are read by the
    // dequantizer through their device alias (the DeepSeek eg_rows pattern);
    // the unregistered table mapping is never handed to a kernel.
    const QMat staging{staged_dev_, table_type_, (int64_t) staged_rows_, head_dim_, table_row_bytes_};
    dequant_rows(staging, 0, (int64_t) staged_rows_, compact_.p, stream);
    nemosand_scatter_rows(compact_.p, scatter_dev_.p, engram_.p, (int64_t) staged_rows_, head_dim_, stream);
    check_launch("nemosand gather");
    finish();
}

const ActQ8 & NemosandSidecar::engram_act(cudaStream_t stream) {
    if (!prepared_) fail("engram_act: prepare() must be called first");
    const size_t rows = (size_t) std::max(0, prepared_T_);
    if (actq_.n < rows * (size_t) row_dim_) actq_.alloc(rows * (size_t) row_dim_);
    if (actd_.n < rows * (row_dim_ / 32)) actd_.alloc(rows * (row_dim_ / 32));
    if (acts_.n < rows * (row_dim_ / 16)) acts_.alloc(rows * (row_dim_ / 16));
    act_ = ActQ8{actq_.p, actd_.p, acts_.p, nullptr, row_dim_, prepared_T_, row_dim_};
    if (prepared_T_ > 0) quantize_act(engram_.p, row_dim_, prepared_T_, row_dim_, act_, stream);
    check_launch("nemosand quantize engram");
    return act_;
}

}  // namespace bnk
