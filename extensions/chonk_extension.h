#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "chonk/chonk_model.h"
#include "engine/engine.h"
#include "kernels/gemv.h"

namespace bnk {

// One token span of a run window handed to extensions before execution.
// `history` points at the token prefix ending at pos0 (a slot history, a
// prefix copy, or a pipelined-prefill running prefix owned by the engine).
struct ExtensionSpan {
    int slot = 0;
    const std::vector<int32_t> * history = nullptr;
    const int32_t * tokens = nullptr;
    int T = 0;
    int pos0 = 0;
};

struct ExtensionLoadCtx {
    const std::string * model_path = nullptr;
    const EngineOptions * opt = nullptr;
    int n_stages = 0;
    int stage_b0 = 0;
    int stage_b1 = 0;
    bool offload = false;
};

struct ExtensionReadyCtx {
    int anchor_device = 0;
    int reserve_rows = 0;
    bool graphs_on = false;
    bool verbose = false;
};

struct ExtensionBlockCtx {
    int layer = 0;
    int T = 0;
    float * S = nullptr;              // stage residual streams [T][3][E]
    cudaStream_t stream = nullptr;    // the stage's main stream
    int device = 0;
    // Engine-provided F32 GEMM/GEMV on the stage (bound by the engine).
    std::function<void(const QMat &, const float *, int64_t, int, float *, int64_t)> mm_f32;
};

// An extension installed into ChonkEngine by the code creating the engine.
// The engine only calls these hooks; what an extension does inside them (and
// whether it changes anything at all) is entirely its own business. With no
// extensions registered every hook is absent and the engine runs its plain
// paths unchanged.
class ChonkExtension {
public:
    virtual ~ChonkExtension() = default;
    virtual bool active() const { return false; }
    virtual int anchor_layer() const { return -1; }  // block the before_block hook fires at, -1 = none
    virtual void on_load_estimated(const ExtensionLoadCtx &) {}
    virtual void on_load_stages(const ExtensionLoadCtx &) {}
    virtual void on_load_ready(const ExtensionReadyCtx &) {}
    virtual void finish_install(ChonkConfig &, int reserve_rows, bool graphs_on, int device) {}
    virtual void prepare(const std::vector<ExtensionSpan> & spans) {}
    // Spans whose tokens are known ahead of execution (e.g. the next prefill
    // chunk while the current one runs): extensions may do the work those
    // spans will need at prepare() time now — warming caches and/or stashing
    // computed state for the matching prepare() — so the run itself does
    // not wait on it. Must not alter prepared state; default no-op.
    virtual void prefetch(const std::vector<ExtensionSpan> & spans) {}
    virtual void invalidate() {}                     // history changed under any prepared state
    virtual void before_block(const ExtensionBlockCtx &) {}
};

}  // namespace bnk
