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

int fit_multi_slot_ctx_or_throw(const gpu::Profile& profile, std::size_t free_vram_bytes,
                                std::size_t margin_bytes, const char* caller,
                                const ModelConfig& model = ModelConfig::inkling2_mini(),
                                int num_slots = 1,
                                std::size_t multi_slot_overhead_bytes = 0);

int fit_ctx_or_throw(const gpu::Profile& profile, std::size_t margin_bytes, const char* caller,
                     const ModelConfig& model = ModelConfig::inkling2_mini(),
                     std::span<const models::DeviceShare> shares = {}, int num_slots = 1,
                     std::size_t multi_slot_overhead_bytes = 0);

class SlotPool {
  public:
    struct AcquiredSlot {
        int slot = 0;
        int reused_tokens = 0;
        ReuseMode reuse = ReuseMode::none;
        const float* last_logits_dev = nullptr;
    };

    struct PrefillOutcome {
        int slot = 0;
        const float* last_logits_dev = nullptr;
        int reused_tokens = 0;
        ReuseMode reuse = ReuseMode::none;
        bool cancelled = false;
    };

    SlotPool(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
             int min_park_tokens);

    SlotPool(const SlotPool&) = delete;
    SlotPool& operator=(const SlotPool&) = delete;

    int num_slots() const noexcept { return static_cast<int>(slots_.size()); }
    int active_slots() const noexcept;
    int used_ctx_tokens() const noexcept;
    int slot_used_ctx_tokens(int slot) const;
    bool is_slot_busy(int slot) const;
    bool is_prefill_completed(int slot) const;
    bool is_checkpoint_dirty(int slot) const;
    bool has_checkpoint(int slot) const;
    std::span<const int32_t> slot_tokens(int slot) const;
    std::span<const int32_t> slot_checkpoint_tokens(int slot) const;

    AcquiredSlot acquire(std::span<const int32_t> prompt_ids);
    void note_prefill_complete(int slot, std::span<const int32_t> prompt_ids);
    void note_decoded(int slot, std::span<const int32_t> materialized_tokens, bool drafter_synced);
    void release_slot(int slot, bool cancelled);
    void forget_slot(int slot) noexcept;

    PrefillOutcome prepare_and_prefill(const Prompt& prompt, CancelToken cancel);

  private:
    struct SlotEntry {
        bool busy = false;
        uint64_t last_used_tick = 0;
        std::vector<int32_t> tokens_in_state;
        std::vector<int32_t> checkpoint_ids;
        bool has_checkpoint = false;
        bool checkpoint_dirty = false;
        bool drafter_in_step = true;
        bool prefill_completed = false;
    };

    void check_slot(int slot) const;
    void park_slot_if_dirty(int slot);
    void reset_slot_cold(int slot);

    models::ModelRuntime& runtime_;
    draft::Drafter* drafter_ = nullptr;
    tier::Store* store_ = nullptr;
    int min_park_tokens_ = 4096;
    uint64_t tick_ = 0;
    std::vector<SlotEntry> slots_;
};

}
