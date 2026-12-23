// The NemoSand PLE sidecar as a ChonkExtension for ChonkEngine: owns the
// config, bridge, hasher and sidecar plus the prepared-window bookkeeping,
// and implements the engine's extension hooks. Built by the code creating
// the engine (tools/bnk_main.cpp) from a manifest path, or directly from
// prebuilt components (test seam).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "chonk_extension.h"
#include "extension_cli.h"
#include "nemosand/bridge.h"
#include "nemosand/config.h"
#include "nemosand/hash.h"
#include "nemosand/sidecar.h"

namespace bnk {

class NemosandExtension : public ChonkExtension {
public:
    explicit NemosandExtension(std::string manifest_path);
    // Test seam: components prebuilt.
    NemosandExtension(std::unique_ptr<NemosandConfig> cfg, std::unique_ptr<NemosandBridge> bridge,
                      std::unique_ptr<NemosandHasher> hasher, std::unique_ptr<NemosandSidecar> sidecar);

    static void check_load(const NemosandConfig & cfg, const EngineOptions & opt, int n_stages, int stage_b0,
                           int stage_b1, bool offload);

    bool active() const override { return sidecar_ != nullptr; }
    int anchor_layer() const override {
        if (sidecar_) return sidecar_->layer();
        if (cfg_ && cfg_->active()) return cfg_->layer;
        return -1;
    }
    void on_load_estimated(const ExtensionLoadCtx & ctx) override;
    void on_load_stages(const ExtensionLoadCtx & ctx) override;
    void on_load_ready(const ExtensionReadyCtx & ctx) override;
    void finish_install(ChonkConfig & cfg, int reserve_rows, bool graphs_on, int device) override;
    void prepare(const std::vector<ExtensionSpan> & spans) override;
    void prefetch(const std::vector<ExtensionSpan> & spans) override;
    void invalidate() override;
    void before_block(const ExtensionBlockCtx & ctx) override;

private:
    void clear_prepared();
    // Bridge + hasher over already-built contexts (shared by prepare/prefetch).
    std::vector<NemosandHashItem> hash_items(const std::vector<NemosandContext> & ctxs);
    // Bounded contexts for spans (history prefix per span must end at pos0).
    std::vector<NemosandContext> build_contexts(const std::vector<ExtensionSpan> & spans);

    std::string manifest_path_;
    std::unique_ptr<NemosandConfig> cfg_;
    std::unique_ptr<NemosandBridge> bridge_;
    std::unique_ptr<NemosandHasher> hasher_;
    std::unique_ptr<NemosandSidecar> sidecar_;
    bool prepared_ = false;
    int prepared_T_ = 0;
    int prepared_slot_ = -1;
    int prepared_pos0_ = -1;
    int dev_ = 0;
    // One-chunk-ahead stash: hash items computed by prefetch() for the next
    // window, consumed by the matching prepare() (same slot/pos0/T spans).
    // Cleared on use and on invalidate() (any history change).
    struct StashKey {
        int slot = -1;
        int pos0 = -1;
        int T = 0;
        bool operator==(const StashKey &) const = default;
    };
    bool stash_valid_ = false;
    std::vector<StashKey> stash_key_;
    std::vector<NemosandHashItem> stash_items_;
};

std::unique_ptr<ChonkExtension> make_nemosand_extension(std::string manifest_path);

ExtensionCli nemosand_cli_spec();

}  // namespace bnk
