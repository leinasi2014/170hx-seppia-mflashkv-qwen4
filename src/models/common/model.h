#pragma once

#include "seppia/array.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/types.h"
#include "seppia/weights_policy.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia::models {

enum class ArchFamily : uint8_t {
    unknown = 0,
    inkling2,
    qwen3,
    qwen4,
    llama,
    gemma,
    deepseek,
};

inline constexpr auto k_arch_family_names = seppia::to_array<std::pair<std::string_view, ArchFamily>>({
    {"unknown", ArchFamily::unknown},
    {"inkling2", ArchFamily::inkling2},
    {"qwen3", ArchFamily::qwen3},
    {"qwen4", ArchFamily::qwen4},
    {"llama", ArchFamily::llama},
    {"gemma", ArchFamily::gemma},
    {"deepseek", ArchFamily::deepseek},
});

constexpr std::string_view name_of(ArchFamily family) noexcept {
    return lookup_name(k_arch_family_names, family);
}

struct DetectedModel {
    ArchFamily family = ArchFamily::unknown;
    std::string arch_name;
    ModelConfig config{};
};

struct DeviceShare {
    int device = 0;
    double fraction = 1.0;
};

struct RuntimeConfig {
    std::filesystem::path model_path;
    std::optional<std::filesystem::path> vision_path;
    std::optional<std::filesystem::path> ple_path;
    std::vector<int> devices;
    ParallelMode parallel = ParallelMode::none;
    AllReduceMode allreduce = AllReduceMode::auto_pick;
    bool vision_disabled = false;
    ModelConfig model = ModelConfig::inkling2_mini();
    gpu::Facts facts{};
    gpu::Profile profile{};
    weights::Policy policy{};
    int max_ctx_tokens = 65536;
    int cap_ctx_tokens = 65536;
    bool use_cuda_graphs = true;
    bool use_pruned_unembed = true;
    bool enable_spec = false;
};

struct PrefillRequest {
    std::span<const int32_t> tokens;
    std::span<const PromptImage> images;
    int start_pos = 0;
    bool record_taps = false;
    CancelToken cancel{};
};

struct PrefillResult {
    const float* last_logits_dev = nullptr;
    int processed_tokens = 0;
    bool cancelled = false;
};

struct SpecStats {
    int generated_tokens = 0;
    int materialized_tokens = 0;
    int rounds = 0;
    int accepted_tokens = 0;
    bool drafter_synced = true;
    FinishReason finish = FinishReason::stop;
};

constexpr FinishReason finish_reason_of(bool cancelled, bool hit_stop, bool hit_len,
                                        bool stopped_by_cb) noexcept {
    if (cancelled) return FinishReason::cancelled;
    if (hit_stop) return FinishReason::stop;
    if (hit_len) return FinishReason::length;
    if (stopped_by_cb) return FinishReason::stop;
    return FinishReason::ctx_limit;
}

class ModelRuntime {
  public:
    virtual ~ModelRuntime() = default;

    virtual const ModelConfig& config() const noexcept = 0;
    virtual const gpu::Facts& facts() const noexcept = 0;
    virtual const gpu::Paths& paths() const noexcept = 0;
    virtual Stream stream() const noexcept = 0;
    virtual void drain_all() noexcept {}
    virtual const edit::Plan& edit_plan() const noexcept = 0;
    virtual const weights::Policy& resolved_policy() const noexcept = 0;
    virtual uint64_t model_hash() const noexcept = 0;
    virtual std::string_view family_name() const noexcept = 0;
    virtual int vocab_size() const noexcept = 0;
    virtual int max_ctx_tokens() const noexcept = 0;
    virtual kv::Format kv_format() const noexcept = 0;
    virtual bool has_vision() const noexcept = 0;
    virtual int vision_tile_px() const noexcept { return 40; }
    virtual bool has_drafter() const noexcept = 0;
    virtual bool has_native_mtp() const noexcept { return false; }
    virtual bool has_width(int m) const noexcept = 0;
    virtual int head_device() const noexcept { return -1; }
    virtual std::vector<DeviceShare> device_shares() const { return {}; }
    virtual std::span<const int> verify_widths() const noexcept = 0;

    virtual draft::SharedWeights shared_drafter_weights() const noexcept = 0;
    virtual std::unique_ptr<draft::Drafter> make_native_drafter(
        draft::Kind, const draft::Settings&, int) {
        return nullptr;
    }
    virtual void bind_drafter(draft::Drafter* drafter) = 0;
    virtual void finalize_ctx_and_graphs(int fitted_ctx_tokens) = 0;
    virtual void reset_state() = 0;

    virtual void set_inputs(std::span<const int32_t> tokens, int position) = 0;
    virtual const float* run_step(int m) = 0;
    virtual const float* run_step_eager(int m) = 0;
    virtual void run_greedy_step1() = 0;
    virtual const float* decode_logits(int32_t token, int position) = 0;

    virtual PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) = 0;
    virtual SpecStats run_plain_decode(const float* first_logits_dev, int start_pos,
                                       int max_new_tokens, const Sampling& sampling,
                                       std::span<const int32_t> stop_ids,
                                       const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                       CancelToken cancel,
                                       std::span<const int32_t> prompt_ids = {}) = 0;
    virtual SpecStats run_spec_decode(const float* first_logits_dev, int start_pos,
                                      int max_new_tokens, const Sampling& sampling,
                                      std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel,
                                      std::span<const int32_t> prompt_ids = {}) = 0;

    virtual std::size_t checkpoint_bytes() const noexcept = 0;
    virtual std::size_t full_rows_bytes(int tokens) const noexcept = 0;
    virtual void save_device_checkpoint() = 0;
    virtual void restore_device_checkpoint() = 0;
    virtual std::vector<ConstDeviceSpan> park_read_spans(int tokens) const = 0;
    virtual std::vector<DeviceSpan> park_write_spans(int tokens) = 0;
    virtual const float* checkpoint_logits_dev() const noexcept = 0;

    virtual void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const = 0;
};

}
