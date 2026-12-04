#pragma once

#include "engine/host/options.h"
#include "models/common/model.h"
#include "seppia/draft.h"
#include "seppia/engine.h"
#include "seppia/tier.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace seppia {

void register_builtin_models();

models::RuntimeConfig make_runtime_config(const ResolvedOptions& resolved, const gpu::Facts& facts,
                                          bool allow_pruned_unembed, bool enable_spec);
int fit_ctx_or_throw(const gpu::Profile& profile, std::size_t margin_bytes, const char* caller,
                     const ModelConfig& model = ModelConfig::inkling2_mini(),
                     std::span<const models::DeviceShare> shares = {});

class Session {
  public:
    struct PrefillOutcome {
        const float* last_logits_dev = nullptr;
        int reused_tokens = 0;
        ReuseMode reuse = ReuseMode::none;
        bool cancelled = false;
    };

    Session(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
            int min_park_tokens) noexcept;

    PrefillOutcome prepare_and_prefill(const Prompt& prompt, CancelToken cancel);
    void note_decoded(std::span<const int32_t> materialized_tokens, bool drafter_synced);
    void forget_state() noexcept;

    int used_ctx_tokens() const noexcept { return static_cast<int>(tokens_in_state_.size()); }

  private:
    void park_live();
    void reset_all();

    models::ModelRuntime& runtime_;
    draft::Drafter* drafter_ = nullptr;
    tier::Store* store_ = nullptr;
    int min_park_tokens_ = 256;

    std::vector<int32_t> tokens_in_state_;
    std::vector<int32_t> checkpoint_ids_;
    bool has_checkpoint_ = false;
    bool drafter_in_step_ = true;
};

}
