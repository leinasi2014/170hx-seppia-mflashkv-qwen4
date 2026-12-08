#include "engine/cuda/slot_pool.h"

#include "core/cuda/check.h"
#include "core/cuda/peer.h"
#include "core/host/check.h"
#include "core/host/perf.h"
#include "models/inkling2/inkling2.h"
#include "models/qwen4/qwen4.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace seppia {
namespace {

constexpr int k_min_fitted_ctx_tokens = 16;

bool starts_with_tokens(std::span<const int32_t> full, std::span<const int32_t> prefix) noexcept {
    return !prefix.empty() && prefix.size() <= full.size() &&
           std::equal(prefix.begin(), prefix.end(), full.begin());
}

}

void register_builtin_models() {
    static std::once_flag once;
    std::call_once(once, [] {
        models::inkling2::register_family();
        models::qwen4::register_family();
    });
}

models::RuntimeConfig make_runtime_config(const ResolvedOptions& resolved, const gpu::Facts& facts,
                                          bool allow_pruned_unembed, bool enable_spec) {
    models::RuntimeConfig cfg{};
    cfg.model_path = resolved.options.model_path;
    cfg.vision_path = resolved.options.vision_path;
    cfg.ple_path = resolved.options.ple_path;
    cfg.devices = resolved_devices(resolved.options);
    cfg.parallel = resolved.options.parallel;
    cfg.allreduce = resolved.options.allreduce;
    cfg.vision_disabled = resolved.options.overrides.has_vision.has_value() &&
                          !*resolved.options.overrides.has_vision;
    cfg.model = ModelConfig{};
    cfg.facts = facts;
    cfg.profile = resolved.profile;
    cfg.policy = resolved.weight_policy;
    cfg.max_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.cap_ctx_tokens = resolved.profile.ctx.tokens;
    cfg.use_cuda_graphs = resolved.options.use_cuda_graphs;
    cfg.use_pruned_unembed = allow_pruned_unembed;
    cfg.enable_spec = enable_spec;
    cfg.max_batch = resolved.options.max_batch;
    cfg.prefill_slice_tokens = resolved.options.prefill_slice_tokens;
    return cfg;
}

int fit_multi_slot_ctx_or_throw(const gpu::Profile& profile, std::size_t free_vram_bytes,
                                std::size_t margin_bytes, const char* caller,
                                const ModelConfig& model, int num_slots,
                                std::size_t multi_slot_overhead_bytes) {
    if (num_slots <= 1) {
        if (profile.ctx.mode != gpu::CtxMode::auto_fit) return profile.ctx.tokens;
        const int fitted = gpu::fit_ctx(free_vram_bytes, margin_bytes, profile.precision.kv,
                                        profile.ctx.tokens, model);
        if (fitted < k_min_fitted_ctx_tokens) {
            throw std::runtime_error(std::string(caller) +
                                     ": insufficient free VRAM to fit minimum context");
        }
        return fitted;
    }

    const std::size_t after_margin =
        free_vram_bytes > margin_bytes ? (free_vram_bytes - margin_bytes) : 0;
    const std::size_t pool_bytes =
        after_margin > multi_slot_overhead_bytes ? (after_margin - multi_slot_overhead_bytes) : 0;
    const std::size_t per_slot_bytes = pool_bytes / static_cast<std::size_t>(num_slots);
    const int fitted =
        gpu::fit_ctx(per_slot_bytes, 0, profile.precision.kv, profile.ctx.tokens, model);

    if (profile.ctx.mode != gpu::CtxMode::auto_fit) {
        if (fitted < profile.ctx.tokens) {
            throw std::runtime_error(
                std::string(caller) + ": fixed context of " + std::to_string(profile.ctx.tokens) +
                " tokens across " + std::to_string(num_slots) +
                " slots exceeds available VRAM (max fit per slot: " + std::to_string(fitted) +
                " tokens)");
        }
        return profile.ctx.tokens;
    }

    if (fitted < k_min_fitted_ctx_tokens) {
        throw std::runtime_error(std::string(caller) +
                                 ": insufficient free VRAM to fit minimum context across " +
                                 std::to_string(num_slots) + " slots");
    }
    return fitted;
}

int fit_ctx_or_throw(const gpu::Profile& profile, std::size_t margin_bytes, const char* caller,
                     const ModelConfig& model, std::span<const models::DeviceShare> shares,
                     int num_slots, std::size_t multi_slot_overhead_bytes) {
    if (num_slots <= 1 && profile.ctx.mode != gpu::CtxMode::auto_fit) {
        return profile.ctx.tokens;
    }

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::size_t fit_margin = margin_bytes;
    if (shares.empty()) {
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    } else {
        free_bytes = std::numeric_limits<std::size_t>::max();
        fit_margin = 0;
        for (const models::DeviceShare& s : shares) {
            std::size_t dev_free = 0;
            std::size_t dev_total = 0;
            const cuda::ScopedDevice guard(s.device);
            CUDA_CHECK(cudaMemGetInfo(&dev_free, &dev_total));
            const std::size_t dev_avail = dev_free > margin_bytes ? (dev_free - margin_bytes) : 0;
            const double scaled = static_cast<double>(dev_avail) / std::max(s.fraction, 1e-6);
            free_bytes = std::min(free_bytes, static_cast<std::size_t>(scaled));
        }
    }
    return fit_multi_slot_ctx_or_throw(profile, free_bytes, fit_margin, caller, model, num_slots,
                                       multi_slot_overhead_bytes);
}

SlotPool::SlotPool(models::ModelRuntime& runtime, draft::Drafter* drafter, tier::Store* store,
                   int min_park_tokens)
    : runtime_(runtime),
      drafter_(drafter),
      store_(store),
      min_park_tokens_(std::max(0, min_park_tokens)),
      slots_(static_cast<std::size_t>(std::clamp(runtime.num_slots(), 1, k_max_batch_limit))) {}

int SlotPool::active_slots() const noexcept {
    int active = 0;
    for (const SlotEntry& s : slots_) {
        if (s.busy) ++active;
    }
    return active;
}

int SlotPool::used_ctx_tokens() const noexcept {
    std::size_t busy_max = 0;
    bool any_busy = false;
    std::size_t all_max = 0;
    for (const SlotEntry& s : slots_) {
        all_max = std::max(all_max, s.tokens_in_state.size());
        if (s.busy) {
            any_busy = true;
            busy_max = std::max(busy_max, s.tokens_in_state.size());
        }
    }
    return static_cast<int>(any_busy ? busy_max : all_max);
}

void SlotPool::check_slot(int slot) const {
    SEPPIA_CHECK(slot >= 0 && static_cast<std::size_t>(slot) < slots_.size(),
                 "SlotPool: slot out of range");
}

int SlotPool::slot_used_ctx_tokens(int slot) const {
    check_slot(slot);
    return static_cast<int>(slots_[static_cast<std::size_t>(slot)].tokens_in_state.size());
}

bool SlotPool::is_slot_busy(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].busy;
}

bool SlotPool::is_prefill_completed(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].prefill_completed;
}

bool SlotPool::is_checkpoint_dirty(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].checkpoint_dirty;
}

bool SlotPool::has_checkpoint(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].has_checkpoint;
}

std::span<const int32_t> SlotPool::slot_tokens(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].tokens_in_state;
}

std::span<const int32_t> SlotPool::slot_checkpoint_tokens(int slot) const {
    check_slot(slot);
    return slots_[static_cast<std::size_t>(slot)].checkpoint_ids;
}

void SlotPool::park_slot_if_dirty(int slot) {
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    if (store_ == nullptr || !s.has_checkpoint) return;
    const int n = static_cast<int>(s.checkpoint_ids.size());
    if (n < min_park_tokens_ || !s.checkpoint_dirty) {
        store_->note_skipped_park();
        return;
    }

    tier::Entry entry;
    entry.tokens = s.checkpoint_ids;
    if (drafter_ != nullptr) {
        const std::span<const int32_t> ctx = drafter_->context_tokens_slot(slot);
        entry.drafter_context.assign(ctx.begin(), ctx.end());
    }

    std::vector<ConstDeviceSpan> src = runtime_.slot_checkpoint_read_spans(slot, n);
    if (drafter_ != nullptr) {
        const std::vector<ConstDeviceSpan> draft_spans = drafter_->checkpoint_read_spans_slot(slot);
        src.insert(src.end(), draft_spans.begin(), draft_spans.end());
    }
    (void)store_->park(std::move(entry), src, runtime_.stream());
    s.checkpoint_dirty = false;
}

void SlotPool::reset_slot_cold(int slot) {
    runtime_.reset_slot(slot);
    if (drafter_ != nullptr) drafter_->reset_slot(slot, runtime_.stream());
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    s.tokens_in_state.clear();
    s.checkpoint_ids.clear();
    s.has_checkpoint = false;
    s.checkpoint_dirty = false;
    s.drafter_in_step = true;
    s.prefill_completed = false;
}

SlotPool::AcquiredSlot SlotPool::acquire(std::span<const int32_t> prompt_ids) {
    SEPPIA_CHECK(!prompt_ids.empty(), "SlotPool::acquire: prompt is empty");
    const std::size_t n = prompt_ids.size();

    int empty_idle_slot = -1;
    int lru_idle_slot = -1;
    uint64_t lru_idle_tick = std::numeric_limits<uint64_t>::max();

    int best_idle_slot = -1;
    int best_idle_matched = 0;
    bool best_idle_is_extend = false;
    uint64_t best_idle_tick = 0;

    int best_busy_src = -1;
    int best_busy_matched = 0;

    for (std::size_t i = 0; i < slots_.size(); ++i) {
        const SlotEntry& s = slots_[i];
        const int idx = static_cast<int>(i);
        if (!s.busy) {
            if (empty_idle_slot < 0 && s.tokens_in_state.empty() && !s.has_checkpoint) {
                empty_idle_slot = idx;
            }
            if (lru_idle_slot < 0 || s.last_used_tick < lru_idle_tick) {
                lru_idle_slot = idx;
                lru_idle_tick = s.last_used_tick;
            }

            const bool can_ext = (drafter_ == nullptr || s.drafter_in_step) &&
                                 s.tokens_in_state.size() < n &&
                                 starts_with_tokens(prompt_ids, s.tokens_in_state);
            const bool can_ckpt =
                !can_ext && s.has_checkpoint && starts_with_tokens(prompt_ids, s.checkpoint_ids);
            if (can_ext || can_ckpt) {
                const int matched = static_cast<int>(can_ext ? s.tokens_in_state.size()
                                                             : s.checkpoint_ids.size());
                const bool better =
                    matched > best_idle_matched ||
                    (matched == best_idle_matched && can_ext && !best_idle_is_extend) ||
                    (matched == best_idle_matched && can_ext == best_idle_is_extend &&
                     s.last_used_tick > best_idle_tick);
                if (better) {
                    best_idle_slot = idx;
                    best_idle_matched = matched;
                    best_idle_is_extend = can_ext;
                    best_idle_tick = s.last_used_tick;
                }
            }
        } else if (s.has_checkpoint && starts_with_tokens(prompt_ids, s.checkpoint_ids)) {
            const int matched = static_cast<int>(s.checkpoint_ids.size());
            if (matched > best_busy_matched) {
                best_busy_src = idx;
                best_busy_matched = matched;
            }
        }
    }

    if (empty_idle_slot >= 0) lru_idle_slot = empty_idle_slot;
    if (lru_idle_slot < 0) {
        throw std::runtime_error("SlotPool::acquire: no idle slot available");
    }

    const int best_vram_matched = std::max(best_idle_matched, best_busy_matched);
    std::optional<tier::PrefixMatch> parked_match;
    if (store_ != nullptr) {
        const int min_tokens = std::max(min_park_tokens_, best_vram_matched + 1);
        parked_match = store_->find_prefix(prompt_ids, min_tokens);
    }

    if (parked_match.has_value()) {
        const int dst_slot = lru_idle_slot;
        const uint64_t restore_id = parked_match->id;
        const std::shared_ptr<const tier::Meta> meta = store_->meta(restore_id);
        park_slot_if_dirty(dst_slot);

        if (meta != nullptr && !meta->entry.tokens.empty() && meta->entry.tokens.size() < n) {
            const int matched = static_cast<int>(meta->entry.tokens.size());
            if (drafter_ != nullptr) {
                drafter_->adopt_checkpoint_slot(dst_slot, meta->entry.drafter_context,
                                                runtime_.stream());
            }
            std::vector<DeviceSpan> dst = runtime_.slot_checkpoint_write_spans(dst_slot, matched);
            if (drafter_ != nullptr) {
                const std::vector<DeviceSpan> draft_spans =
                    drafter_->checkpoint_write_spans_slot(dst_slot);
                dst.insert(dst.end(), draft_spans.begin(), draft_spans.end());
            }
            if (store_->restore(restore_id, dst, runtime_.stream())) {
                runtime_.adopt_slot_checkpoint(dst_slot, matched);
                if (drafter_ != nullptr) {
                    drafter_->restore_checkpoint_slot(dst_slot, runtime_.stream());
                }
                SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
                ds.checkpoint_ids = meta->entry.tokens;
                ds.tokens_in_state = ds.checkpoint_ids;
                ds.has_checkpoint = true;
                ds.checkpoint_dirty = false;
                ds.drafter_in_step = true;
                ds.prefill_completed = (static_cast<std::size_t>(matched) == n);
                ds.busy = true;
                ds.last_used_tick = ++tick_;
                return AcquiredSlot{dst_slot, matched, ReuseMode::parked,
                                    runtime_.slot_checkpoint_logits_dev(dst_slot)};
            }
        }
        perf::state().note(
            "tier_restore_evicted",
            "parked entry evicted under tight budget; falling back to reset + prefill");
        reset_slot_cold(dst_slot);
        SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
        ds.busy = true;
        ds.last_used_tick = ++tick_;
        return AcquiredSlot{dst_slot, 0, ReuseMode::none, nullptr};
    }

    if (best_busy_matched > best_idle_matched) {
        const int dst_slot = lru_idle_slot;
        park_slot_if_dirty(dst_slot);
        const std::vector<int32_t> cloned_ids =
            slots_[static_cast<std::size_t>(best_busy_src)].checkpoint_ids;
        runtime_.clone_slot_checkpoint(best_busy_src, dst_slot, best_busy_matched);
        if (drafter_ != nullptr) {
            drafter_->clone_checkpoint_slot(best_busy_src, dst_slot, runtime_.stream());
            drafter_->restore_checkpoint_slot(dst_slot, runtime_.stream());
        }
        SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
        ds.checkpoint_ids = cloned_ids;
        ds.tokens_in_state = ds.checkpoint_ids;
        ds.has_checkpoint = true;
        ds.checkpoint_dirty = false;
        ds.drafter_in_step = true;
        ds.prefill_completed = (static_cast<std::size_t>(best_busy_matched) == n);
        ds.busy = true;
        ds.last_used_tick = ++tick_;
        return AcquiredSlot{dst_slot, best_busy_matched, ReuseMode::checkpoint,
                            runtime_.slot_checkpoint_logits_dev(dst_slot)};
    }

    if (best_idle_matched > 0) {
        if (best_idle_is_extend) {
            SlotEntry& s = slots_[static_cast<std::size_t>(best_idle_slot)];
            s.prefill_completed = false;
            s.busy = true;
            s.last_used_tick = ++tick_;
            return AcquiredSlot{best_idle_slot, best_idle_matched, ReuseMode::extend, nullptr};
        }

        const SlotEntry& src = slots_[static_cast<std::size_t>(best_idle_slot)];
        if (slots_.size() > 1 && empty_idle_slot >= 0 && empty_idle_slot != best_idle_slot &&
            src.tokens_in_state.size() > src.checkpoint_ids.size()) {
            const int dst_slot = empty_idle_slot;
            const std::vector<int32_t> cloned_ids = src.checkpoint_ids;
            runtime_.clone_slot_checkpoint(best_idle_slot, dst_slot, best_idle_matched);
            if (drafter_ != nullptr) {
                drafter_->clone_checkpoint_slot(best_idle_slot, dst_slot, runtime_.stream());
                drafter_->restore_checkpoint_slot(dst_slot, runtime_.stream());
            }
            SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
            ds.checkpoint_ids = cloned_ids;
            ds.tokens_in_state = ds.checkpoint_ids;
            ds.has_checkpoint = true;
            ds.checkpoint_dirty = false;
            ds.drafter_in_step = true;
            ds.prefill_completed = (static_cast<std::size_t>(best_idle_matched) == n);
            ds.busy = true;
            ds.last_used_tick = ++tick_;
            return AcquiredSlot{dst_slot, best_idle_matched, ReuseMode::checkpoint,
                                runtime_.slot_checkpoint_logits_dev(dst_slot)};
        }

        runtime_.restore_slot_checkpoint(best_idle_slot);
        if (drafter_ != nullptr) {
            drafter_->restore_checkpoint_slot(best_idle_slot, runtime_.stream());
        }
        SlotEntry& s = slots_[static_cast<std::size_t>(best_idle_slot)];
        s.tokens_in_state = s.checkpoint_ids;
        s.drafter_in_step = true;
        s.prefill_completed = (static_cast<std::size_t>(best_idle_matched) == n);
        s.busy = true;
        s.last_used_tick = ++tick_;
        return AcquiredSlot{best_idle_slot, best_idle_matched, ReuseMode::checkpoint,
                            runtime_.slot_checkpoint_logits_dev(best_idle_slot)};
    }

    const int dst_slot = lru_idle_slot;
    park_slot_if_dirty(dst_slot);
    reset_slot_cold(dst_slot);
    SlotEntry& ds = slots_[static_cast<std::size_t>(dst_slot)];
    ds.busy = true;
    ds.last_used_tick = ++tick_;
    return AcquiredSlot{dst_slot, 0, ReuseMode::none, nullptr};
}

void SlotPool::note_prefill_complete(int slot, std::span<const int32_t> prompt_ids) {
    check_slot(slot);
    runtime_.save_slot_checkpoint(slot);
    if (drafter_ != nullptr) drafter_->save_checkpoint_slot(slot, runtime_.stream());

    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    s.tokens_in_state.assign(prompt_ids.begin(), prompt_ids.end());
    s.checkpoint_ids = s.tokens_in_state;
    s.has_checkpoint = true;
    s.checkpoint_dirty = true;
    s.drafter_in_step = true;
    s.prefill_completed = true;
    s.last_used_tick = ++tick_;
}

void SlotPool::note_decoded(int slot, std::span<const int32_t> materialized_tokens,
                            bool drafter_synced) {
    check_slot(slot);
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    if (!materialized_tokens.empty()) {
        s.tokens_in_state.insert(s.tokens_in_state.end(), materialized_tokens.begin(),
                                 materialized_tokens.end());
    }
    if (!drafter_synced) s.drafter_in_step = false;
    s.last_used_tick = ++tick_;
}

void SlotPool::release_slot(int slot, bool cancelled) {
    check_slot(slot);
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    if (!s.busy) return;

    if (!s.prefill_completed) {
        (void)cancelled;
        if (s.has_checkpoint) {
            runtime_.restore_slot_checkpoint(slot);
            if (drafter_ != nullptr) drafter_->restore_checkpoint_slot(slot, runtime_.stream());
            s.tokens_in_state = s.checkpoint_ids;
            s.drafter_in_step = true;
        } else {
            reset_slot_cold(slot);
        }
    }
    s.prefill_completed = false;
    s.busy = false;
    s.last_used_tick = ++tick_;
}

void SlotPool::forget_slot(int slot) noexcept {
    if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) return;
    SlotEntry& s = slots_[static_cast<std::size_t>(slot)];
    s.tokens_in_state.clear();
    s.checkpoint_ids.clear();
    s.has_checkpoint = false;
    s.checkpoint_dirty = false;
    s.drafter_in_step = true;
    s.prefill_completed = false;
    s.busy = false;

    if (active_slots() == 0) {
        runtime_.drain_all();
        cuda::drain_teardown(runtime_.stream());
    }
    try {
        runtime_.abort_slot(slot, drafter_);
    } catch (...) {
    }
}

SlotPool::PrefillOutcome SlotPool::prepare_and_prefill(const Prompt& prompt, CancelToken cancel) {
    const std::span<const int32_t> ids = prompt.ids;
    SEPPIA_CHECK(!ids.empty(), "SlotPool::prepare_and_prefill: prompt is empty");
    const AcquiredSlot acq = acquire(ids);
    const float* last_logits_dev = acq.last_logits_dev;

    if (static_cast<std::size_t>(acq.reused_tokens) < ids.size()) {
        const models::PrefillRequest req{
            .tokens = ids.subspan(static_cast<std::size_t>(acq.reused_tokens)),
            .images = prompt.images,
            .start_pos = acq.reused_tokens,
            .record_taps = drafter_ != nullptr && drafter_->has_taps(),
            .cancel = cancel,
        };
        const models::PrefillResult pre = runtime_.prefill(req, drafter_);
        if (pre.cancelled) {
            release_slot(acq.slot, true);
            return PrefillOutcome{acq.slot, nullptr, acq.reused_tokens, acq.reuse, true};
        }
        last_logits_dev = pre.last_logits_dev;
        note_prefill_complete(acq.slot, ids);
    }

    return PrefillOutcome{acq.slot, last_logits_dev, acq.reused_tokens, acq.reuse, false};
}

}
