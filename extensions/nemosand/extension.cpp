#include "nemosand/extension.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "core/util.h"

namespace bnk {

NemosandExtension::NemosandExtension(std::string manifest_path) : manifest_path_(std::move(manifest_path)) {}

NemosandExtension::NemosandExtension(std::unique_ptr<NemosandConfig> cfg, std::unique_ptr<NemosandBridge> bridge,
                                     std::unique_ptr<NemosandHasher> hasher,
                                     std::unique_ptr<NemosandSidecar> sidecar)
    : cfg_(std::move(cfg)), bridge_(std::move(bridge)), hasher_(std::move(hasher)), sidecar_(std::move(sidecar)) {}

void NemosandExtension::check_load(const NemosandConfig & cfg, const EngineOptions & opt, int n_stages, int stage_b0,
                                   int stage_b1, bool offload) {
    if (!cfg.active()) return;
    // Slots, stages, CUDA graphs, built-in MTP, vision (mmproj), parking and
    // expert offload are all supported: the bridge is stateless, contexts are
    // rebuilt from history on every window (parking/checkpoint/rollback/
    // fork/speculation-discard safe), sidecar scratch is pre-sized at install
    // (graph-capture safe), and offload only moves expert weights. The one
    // genuinely impossible configuration is a manifest layer outside the
    // loaded blocks: there is no stage that could run the hook.
    (void) opt;
    (void) n_stages;
    (void) offload;
    if (cfg.layer < stage_b0 || cfg.layer >= stage_b1)
        throw std::runtime_error("nemosand: manifest layer " + std::to_string(cfg.layer) +
                                 " is not in the loaded blocks [" + std::to_string(stage_b0) + ", " +
                                 std::to_string(stage_b1) + ")");
}

void NemosandExtension::clear_prepared() {
    prepared_ = false;
    prepared_T_ = 0;
    prepared_slot_ = -1;
    prepared_pos0_ = -1;
}

void NemosandExtension::on_load_estimated(const ExtensionLoadCtx & ctx) {
    clear_prepared();
    sidecar_.reset();
    bridge_.reset();
    hasher_.reset();
    cfg_.reset();
    if (manifest_path_.empty()) return;
    cfg_ = std::make_unique<NemosandConfig>(load_nemosand_manifest(manifest_path_, *ctx.model_path));
    if (cfg_->active()) check_load(*cfg_, *ctx.opt, ctx.n_stages, ctx.stage_b0, ctx.stage_b1, ctx.offload);
}

void NemosandExtension::on_load_stages(const ExtensionLoadCtx & ctx) {
    if (cfg_ && cfg_->active())
        check_load(*cfg_, *ctx.opt, ctx.n_stages, ctx.stage_b0, ctx.stage_b1, ctx.offload);
}

void NemosandExtension::on_load_ready(const ExtensionReadyCtx & ctx) {
    if (!cfg_ || !cfg_->active()) return;
    {
        DeviceScope ds(ctx.anchor_device);
        sidecar_ = std::make_unique<NemosandSidecar>(*cfg_);
        hasher_ = std::make_unique<NemosandHasher>(*cfg_);
        bridge_ = std::make_unique<NemosandBridge>(*cfg_);
    }
    if (ctx.verbose)
        fprintf(stderr, "bnk: nemochonk: nemosand sidecar active at blk.%d\n", sidecar_->layer());
}

void NemosandExtension::finish_install(ChonkConfig & cfg, int reserve_rows, bool graphs_on, int device) {
    if (!sidecar_) return;
    if (cfg.E != 0 && cfg.E != sidecar_->hidden_dim())
        throw std::runtime_error("nemosand: manifest hidden_dim " + std::to_string(sidecar_->hidden_dim()) +
                                 " does not match the model embedding width " + std::to_string(cfg.E));
    cfg.E = sidecar_->hidden_dim();
    cfg.eps = sidecar_->rms_eps();  // the loader already validated this against the model
    dev_ = device;
    // Pre-size all per-window scratch to the maximum window (reserve_rows: the
    // largest run()/prefill-chunk window; batched and decode windows are
    // smaller) so buffers never grow or move after a CUDA graph capture.
    // With graphs on, also stage a fixed T*n_cols rows per window so the
    // captured dequantize/scatter shapes depend only on T.
    {
        DeviceScope ds(device);
        sidecar_->reserve(reserve_rows);
    }
    sidecar_->set_pad_all_rows(graphs_on);
    clear_prepared();
}

std::vector<NemosandContext> NemosandExtension::build_contexts(const std::vector<ExtensionSpan> & spans) {
    auto bad = [](const std::string & msg) { throw std::runtime_error("nemosand: " + msg); };
    std::vector<NemosandContext> ctxs;
    for (const ExtensionSpan & span : spans) {
        if (span.slot < 0 || !span.history) bad("prepare: bad slot " + std::to_string(span.slot));
        if (span.T < 0) bad("prepare: T must be nonnegative");
        if (span.T > 0 && !span.tokens) bad("prepare: tokens must not be null when T is positive");
        // Image placeholder tokens (negative ids) in the history or the window are
        // legal: the bridge treats them as suffix breaks and a current image
        // token as dead. pos0 must end exactly at the end of the span's history
        // prefix (a slot history, a prefix copy, or the pipelined-prefill
        // running prefix all satisfy this by construction).
        if (span.pos0 != (int) span.history->size())
            bad("prepare: pos0=" + std::to_string(span.pos0) + " does not match history size " +
                std::to_string(span.history->size()));
        // Bounded contexts from prior history plus the current window; the history
        // itself is appended only by the caller after execution, never here.
        std::vector<NemosandContext> one =
            nemosand_build_contexts(*span.history, span.tokens, span.T, span.pos0, cfg_->hash.window);
        ctxs.insert(ctxs.end(), std::make_move_iterator(one.begin()), std::make_move_iterator(one.end()));
    }
    return ctxs;
}

std::vector<NemosandHashItem> NemosandExtension::hash_items(const std::vector<NemosandContext> & ctxs) {
    if (!cfg_ || !bridge_ || !hasher_)
        throw std::runtime_error("nemosand: prepare: sidecar stack is incomplete (bridge/hasher not installed)");
    const std::vector<NemosandDonorItem> donors = bridge_->request(ctxs);
    std::vector<NemosandHashItem> items;
    items.reserve(donors.size());
    for (const NemosandDonorItem & d : donors) items.push_back((*hasher_)(d));
    return items;
}

void NemosandExtension::prepare(const std::vector<ExtensionSpan> & spans) {
    if (!sidecar_) return;
    int T_tot = 0;
    for (const ExtensionSpan & span : spans) T_tot += span.T;
    // A stale prepared window (graph replay never runs apply on the CPU, or a
    // run aborted between prepare and apply) is simply dropped: contexts are
    // rebuilt from history on every prepare, so re-preparing is always safe.
    clear_prepared();
    std::vector<NemosandHashItem> items;
    bool stashed = stash_valid_ && stash_key_.size() == spans.size();
    if (stashed)
        for (size_t i = 0; i < spans.size(); ++i)
            stashed &= stash_key_[i] == StashKey{spans[i].slot, spans[i].pos0, spans[i].T};
    if (stashed) {
        // Computed ahead by prefetch(): reuse instead of re-running the
        // bridge and hasher for the same spans.
        items = std::move(stash_items_);
    } else {
        items = hash_items(build_contexts(spans));
    }
    stash_valid_ = false;
    stash_items_.clear();
    stash_key_.clear();
    {
        // Stage on the sidecar's device even when the caller currently holds
        // another stage's device scope (pipelined lanes): prepare waits for
        // the last gather's event and copies into pinned staging.
        DeviceScope ds(dev_);
        sidecar_->prepare(items, T_tot);
    }
    prepared_ = true;
    prepared_T_ = T_tot;
    prepared_slot_ = spans.empty() ? -1 : spans[0].slot;
    prepared_pos0_ = spans.empty() ? -1 : spans[0].pos0;
}

void NemosandExtension::prefetch(const std::vector<ExtensionSpan> & spans) {
    if (!sidecar_) return;
    // Do the next window's bridge+hash work now and ask the kernel for its
    // table pages, so neither the retokenization nor the I/O waits inside
    // the run that consumes them. Items are stashed for that prepare();
    // prepared state is untouched. One chunk ahead is enough: the pages
    // then stream in during the current chunk's compute instead of being
    // faulted in one by one at each chunk boundary.
    std::vector<NemosandHashItem> items = hash_items(build_contexts(spans));
    std::vector<uint64_t> rows;
    for (const NemosandHashItem & item : items) {
        if (item.dead) continue;
        rows.insert(rows.end(), item.rows.begin(), item.rows.end());
    }
    sidecar_->prefetch_rows(rows);
    stash_key_.clear();
    for (const ExtensionSpan & span : spans) stash_key_.push_back({span.slot, span.pos0, span.T});
    stash_items_ = std::move(items);
    stash_valid_ = true;
}

void NemosandExtension::invalidate() {
    clear_prepared();
    stash_valid_ = false;
    stash_items_.clear();
    stash_key_.clear();
}

void NemosandExtension::before_block(const ExtensionBlockCtx & ctx) {
    if (!sidecar_) return;
    auto bad = [](const std::string & msg) { throw std::runtime_error("nemosand: " + msg); };
    if (!prepared_)
        bad("apply: no prepared window (prepare_nemosand must run exactly once before the stage executes)");
    if (ctx.T != prepared_T_)
        bad("apply: T=" + std::to_string(ctx.T) + " does not match the prepared window T=" +
            std::to_string(prepared_T_));
    int cur_dev = -1;
    CUDA_CHECK(cudaGetDevice(&cur_dev));
    if (ctx.device != dev_ || cur_dev != ctx.device)
        bad("apply: the stage device does not match the sidecar device");
    if (!ctx.S) bad("apply: the stage has no residual buffer");
    sidecar_->gather(ctx.stream);
    if (sidecar_->cleanroom())
        sidecar_->apply_cleanroom(ctx.S, ctx.T, (float) cfg_->runtime.alpha, ctx.stream);
    else
        sidecar_->apply_rna4219(ctx.S, ctx.T, ctx.stream, ctx.mm_f32);
    clear_prepared();
}

std::unique_ptr<ChonkExtension> make_nemosand_extension(std::string manifest_path) {
    return std::make_unique<NemosandExtension>(std::move(manifest_path));
}

ExtensionCli nemosand_cli_spec() {
    ExtensionCli spec;
    spec.prefix = "nemosand";
    spec.options = {{"manifest", true, "BNK_NEMOSAND_MANIFEST"}};
    spec.create = [](const std::map<std::string, std::string> & values, bool enabled) -> std::unique_ptr<ChonkExtension> {
        if (!enabled) return nullptr;
        const auto it = values.find("manifest");
        const std::string manifest = it == values.end() ? "" : it->second;
        return make_nemosand_extension(manifest);
    };
    return spec;
}

// Self-registration: this static object runs before main and adds the
// nemosand spec to the discovery registry.
static const ExtensionCliRegistrar kNemosandCliRegistrar{nemosand_cli_spec()};

}  // namespace bnk
