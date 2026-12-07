#include "seppia/engine.h"

#include "core/cuda/check.h"
#include "core/cuda/peer.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "engine/cuda/session.h"
#include "engine/host/options.h"
#include "models/common/dflash2.h"
#include "models/common/model.h"
#include "models/common/registry.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia {
namespace {

constexpr std::size_t k_auto_fit_margin_bytes = std::size_t{320} << 20;
constexpr std::size_t k_vision_fit_margin_bytes = std::size_t{256} << 20;
constexpr int k_image_tile_px = 40;

double seconds_since(std::chrono::steady_clock::time_point t0) noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int image_tile_tokens(const PromptImage& img, int tile_px) noexcept {
    if (img.height_px <= 0 || img.width_px <= 0) return 0;
    const int step = tile_px > 0 ? tile_px : k_image_tile_px;
    const int rows = math::ceil_div(img.height_px, step);
    const int cols = math::ceil_div(img.width_px, step);
    return rows * cols;
}

void validate_prompt_images(const Prompt& prompt, bool has_vision, int tile_px) {
    if (!prompt.images.empty() && !has_vision) {
        throw std::invalid_argument("LiveEngine::generate: prompt has images but vision is disabled");
    }
    const int64_t n = static_cast<int64_t>(prompt.ids.size());
    int64_t end = 0;
    int64_t total_img_tokens = 0;
    for (const PromptImage& img : prompt.images) {
        if (!img.rgb || img.height_px <= 0 || img.width_px <= 0 ||
            img.rgb->size() != static_cast<std::size_t>(img.height_px) *
                                   static_cast<std::size_t>(img.width_px) * 3) {
            throw std::invalid_argument("LiveEngine::generate: invalid prompt image dimensions");
        }
        const int tokens = image_tile_tokens(img, tile_px);
        if (img.token_pos < end || static_cast<int64_t>(img.token_pos) + tokens > n) {
            throw std::invalid_argument("LiveEngine::generate: prompt images overlap or out of bounds");
        }
        end = static_cast<int64_t>(img.token_pos) + tokens;
        total_img_tokens += tokens;
    }

    int64_t negative_count = 0;
    for (int32_t id : prompt.ids) {
        if (id < 0) ++negative_count;
    }
    bool covered = negative_count == total_img_tokens;
    for (const PromptImage& img : prompt.images) {
        const int tokens = image_tile_tokens(img, tile_px);
        for (int k = 0; covered && k < tokens; ++k) {
            covered = prompt.ids[static_cast<std::size_t>(img.token_pos + k)] < 0;
        }
    }
    if (!covered) {
        throw std::invalid_argument(
            "LiveEngine::generate: negative token ids do not match prompt image spans");
    }
}

std::string derive_model_id(std::string_view family, edit::Kind edit_kind) {
    const std::string base = (family == "qwen4") ? "qwen4-35b-a3b" : "inkling-2-mini";
    if (edit_kind == edit::Kind::ablation || edit_kind == edit::Kind::combined) {
        return base + "-abliterated";
    }
    return base;
}

class LiveEngine final : public Engine {
  public:
    explicit LiveEngine(const Options& options) {
        const auto t_start = std::chrono::steady_clock::now();
        const std::vector<int> devices = resolved_devices(options);
        const int front_device = devices.front();
        head_device_ = options.parallel == ParallelMode::pp ? devices.back() : front_device;
        CUDA_CHECK(cudaSetDevice(front_device));

        const gpu::Facts facts = gpu::read(front_device);
        for (std::size_t i = 1; i < devices.size(); ++i) {
            const gpu::Facts other = gpu::read(devices[i]);
            if (other.cc() != facts.cc() || other.sms != facts.sms) {
                throw std::invalid_argument(
                    "open_engine: multi-GPU devices must be identical GPU models (device " +
                    std::to_string(devices[i]) + " differs from device " +
                    std::to_string(front_device) + ")");
            }
        }
        CUDA_CHECK(cudaSetDevice(front_device));
        const ResolvedOptions resolved = resolve_options(options, facts);

#ifdef NDEBUG
        for (const int dev : devices) {
            const cuda::ScopedDevice guard(dev);
            (void)cudaDeviceSetLimit(cudaLimitStackSize, 0);
        }
#endif

        edit::Plan edit_plan = edit::load(resolved.options.edit, nullptr);

        register_builtin_models();
        const bool has_dflash2_path =
            resolved.options.drafter.weights_path.has_value() &&
            dflash2::is_dflash2_checkpoint(*resolved.options.drafter.weights_path);
        const bool enable_spec =
            resolved.profile.drafter != draft::Kind::none ||
            (!resolved.options.overrides.drafter.has_value() && has_dflash2_path);
        const models::RuntimeConfig cfg = make_runtime_config(
            resolved, facts, resolved.options.use_pruned_unembed, enable_spec);
        runtime_ = models::open_model(cfg, std::move(edit_plan));
        CUDA_CHECK(cudaSetDevice(head_device_));

        const draft::SharedWeights shared_weights = runtime_->shared_drafter_weights();
        const bool has_native_mtp = runtime_->has_native_mtp();
        draft::Kind drafter_kind = resolved.profile.drafter;
        if (runtime_->family_name() != "inkling2" && !resolved.options.overrides.drafter) {
            if (has_dflash2_path) {
                drafter_kind = draft::Kind::dflash2;
            } else if (has_native_mtp) {
                drafter_kind = draft::Kind::mtp;
            } else if (drafter_kind == draft::Kind::dspark ||
                       drafter_kind == draft::Kind::hybrid ||
                       drafter_kind == draft::Kind::mtp) {
                drafter_kind = draft::Kind::none;
            }
        }
        if (shared_weights.embed.data == nullptr &&
            (drafter_kind == draft::Kind::dspark || drafter_kind == draft::Kind::dflash2 ||
             drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::hybrid)) {
            drafter_kind = draft::Kind::none;
        }
        draft::Settings draft_settings = resolved.options.drafter;
        if (resolved.options.overrides.draft.has_value()) {
            draft_settings.weight_format = *resolved.options.overrides.draft;
        } else if (drafter_kind == draft::Kind::dflash2 ||
                   (drafter_kind == draft::Kind::hybrid && has_dflash2_path)) {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::bf16)
                    ? weights::DenseFormat::bf16
                    : weights::DenseFormat::int8;
        } else {
            draft_settings.weight_format =
                (resolved.profile.precision.dense == weights::DenseFormat::int8)
                    ? weights::DenseFormat::int8
                    : weights::DenseFormat::bf16;
        }
        const bool use_native_mtp =
            has_native_mtp &&
            (drafter_kind == draft::Kind::mtp || drafter_kind == draft::Kind::dspark ||
             (drafter_kind == draft::Kind::hybrid && !has_dflash2_path));
        if (use_native_mtp) {
            drafter_ = runtime_->make_native_drafter(drafter_kind, draft_settings,
                                                     resolved.profile.ctx.tokens);
        } else {
            drafter_ = draft::make(drafter_kind, draft_settings, facts,
                                   resolved.options.use_cuda_graphs, resolved.options.model_path,
                                   &shared_weights, resolved.profile.ctx.tokens, runtime_->stream());
        }
        runtime_->bind_drafter(drafter_.get());

        gpu::Profile fit_profile = resolved.profile;
        fit_profile.precision.kv = runtime_->kv_format();
        ModelConfig fit_model = runtime_->config();
        const std::vector<models::DeviceShare> shares = runtime_->device_shares();
        if (options.parallel == ParallelMode::tp && shares.size() > 1 &&
            fit_model.indexer_head_dim > 0) {
            fit_model.indexer_head_dim *= static_cast<int>(shares.size());
        }
        const std::size_t fit_margin =
            k_auto_fit_margin_bytes + (runtime_->has_vision() ? k_vision_fit_margin_bytes : 0);
        runtime_->finalize_ctx_and_graphs(
            fit_ctx_or_throw(fit_profile, fit_margin, "open_engine", fit_model, shares));

        const weights::Policy& resolved_policy = runtime_->resolved_policy();
        gpu::Precision precision = resolved.profile.precision;
        if (!resolved_policy.w13_expert.empty()) precision.w13_expert = resolved_policy.w13_expert[0];
        if (!resolved_policy.w2_expert.empty()) precision.w2_expert = resolved_policy.w2_expert[0];
        precision.kv = runtime_->kv_format();
        kv_format_ = precision.kv;

        tier::Fingerprint fp{};
        fp.model_hash = runtime_->model_hash();
        fp.policy_hash = weights::hash(resolved_policy);
        fp.edit_hash = runtime_->edit_plan().hash;
        fp.drafter_hash = drafter_ ? drafter_->fingerprint_hash() : 0;
        fp.kv_format = kv_format_;
        fp.layout_version = 2;

        std::size_t drafter_ckpt_bytes = 0;
        if (drafter_) {
            for (const ConstDeviceSpan& sp : drafter_->checkpoint_read_spans()) {
                drafter_ckpt_bytes += sp.packed_bytes();
            }
        }
        const std::size_t full_snapshot_bytes =
            runtime_->checkpoint_bytes() + runtime_->full_rows_bytes(runtime_->max_ctx_tokens()) +
            drafter_ckpt_bytes;
        tier::Settings tier_settings = resolved.options.tier;
        if (options.parallel != ParallelMode::none) {
            const bool host_enabled =
                tier_settings.host_mode == tier::HostMode::auto_size ||
                (tier_settings.host_mode == tier::HostMode::fixed_bytes &&
                 tier_settings.host_budget_bytes > 0);
            const bool disk_enabled =
                tier_settings.disk_dir.has_value() && !tier_settings.disk_dir->empty();
            tier_settings.host_mode = tier::HostMode::disabled;
            tier_settings.disk_dir.reset();
            if (host_enabled || disk_enabled) {
                perf::state().note(
                    options.parallel == ParallelMode::pp ? "pp_park_disabled" : "tp_park_disabled",
                    "KV parking spans several devices; parking disabled under multi-GPU parallelism");
            }
        }
        store_ = tier::make(tier_settings, fp, full_snapshot_bytes);
        session_ = std::make_unique<Session>(*runtime_, drafter_.get(), store_.get(),
                                             resolved.options.tier.min_park_tokens);

        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

        model_id_ = derive_model_id(runtime_->family_name(), runtime_->edit_plan().kind);

        LiveStats st{};
        st.model_id = model_id_;
        st.gpu_name = std::string(facts.name.data());
        char pci_buf[32]{};
        if (cudaDeviceGetPCIBusId(pci_buf, static_cast<int>(sizeof(pci_buf)), head_device_) ==
            cudaSuccess) {
            st.gpu_pci_bus_id = pci_buf;
        }
        st.gpu_cc = facts.cc();
        st.gpu_sms = facts.sms;
        st.vram_used_bytes = total_bytes - free_bytes;
        st.vram_total_bytes = total_bytes;
        st.ready_s = seconds_since(t_start);
        st.precision_name = gpu::describe(precision);
        st.dense_summary = weights::summarize(resolved_policy);
        st.kv_format = kv_format_;
        st.kv_bytes = runtime_->full_rows_bytes(runtime_->max_ctx_tokens()) +
                      kv::fixed_bytes(kv_format_, runtime_->config());
        st.max_ctx_tokens = runtime_->max_ctx_tokens();
        st.used_ctx_tokens = 0;
        st.prefill_chunk_tokens = resolved.profile.prefill_chunk_tokens;
        st.drafter = drafter_ ? drafter_->kind() : draft::Kind::none;
        if (drafter_) st.drafter_label = std::string(drafter_->display_name());
        st.drafter_min_confidence = resolved.options.drafter.min_confidence;
        st.edit_kind = runtime_->edit_plan().kind;
        st.has_vision = runtime_->has_vision();
        st.parking = store_ ? store_->stats() : tier::Stats{};

        std::lock_guard lock(stats_mu_);
        cached_stats_ = std::move(st);
    }

    ~LiveEngine() noexcept override {
        if (runtime_) {
            (void)cudaSetDevice(head_device_);
            cuda::drain_teardown(runtime_->stream());
        }
    }

    std::string_view model_id() const noexcept override { return model_id_; }
    int max_ctx_tokens() const noexcept override { return runtime_->max_ctx_tokens(); }
    bool has_vision() const noexcept override { return runtime_->has_vision(); }
    int vision_tile_px() const noexcept override { return runtime_->vision_tile_px(); }
    int head_device() const noexcept override { return head_device_; }

    LiveStats live_stats() const override {
        LiveStats out;
        {
            std::lock_guard lock(stats_mu_);
            out = cached_stats_;
        }
        if (store_) out.parking = store_->stats();
        return out;
    }

    GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                           std::span<const int32_t> stop_ids,
                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                           CancelToken cancel,
                           std::atomic<int>* reused_tokens_out) override {
        if (prompt.ids.empty()) {
            throw std::invalid_argument("LiveEngine::generate: prompt is empty");
        }
        if (max_new_tokens < 0) {
            throw std::invalid_argument("LiveEngine::generate: max_new_tokens must be non-negative");
        }
        validate_prompt_images(prompt, runtime_->has_vision(), runtime_->vision_tile_px());
        CUDA_CHECK(cudaSetDevice(head_device_));

        const int prompt_tokens = static_cast<int>(prompt.ids.size());
        const int max_ctx = runtime_->max_ctx_tokens();
        if (prompt_tokens >= max_ctx) {
            throw std::invalid_argument("LiveEngine::generate: prompt of " +
                                        std::to_string(prompt_tokens) +
                                        " tokens does not fit max_ctx " + std::to_string(max_ctx));
        }

        const DecodePlan plan =
            plan_decode(prompt_tokens, max_ctx, max_new_tokens, sampling.forced.size(),
                        drafter_ != nullptr);
        const int budget = plan.budget;
        const bool hit_ctx_cap = plan.hit_ctx_cap;
        const bool use_spec = plan.use_spec;

        GenerateStats stats{};
        stats.prompt_tokens = prompt_tokens;
        const auto t_req = std::chrono::steady_clock::now();

        try {
            const Session::PrefillOutcome pre = session_->prepare_and_prefill(prompt, cancel);
            stats.reuse = pre.reuse;
            stats.reused_tokens = pre.reused_tokens;
            if (reused_tokens_out != nullptr) {
                reused_tokens_out->store(pre.reused_tokens, std::memory_order_release);
            }

            if (pre.cancelled) {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = FinishReason::cancelled;
                session_->forget_state();
                finalize_request_metrics(stats);
                return stats;
            }

            if (budget == 0) {
                cuda::sync_download(runtime_->stream());
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.finish = hit_ctx_cap ? FinishReason::ctx_limit : FinishReason::length;
                finalize_request_metrics(stats);
                return stats;
            }

            bool saw_first = false;
            auto decode_t0 = t_req;
            std::vector<int32_t> generated;
            generated.reserve(static_cast<std::size_t>(budget));
            auto emit_cb = [&](std::span<const int32_t> chunk) -> bool {
                if (!saw_first && !chunk.empty()) {
                    const auto t_first = std::chrono::steady_clock::now();
                    stats.ttft_s = std::chrono::duration<double>(t_first - t_req).count();
                    stats.prefill_s = stats.ttft_s;
                    decode_t0 = t_first;
                    saw_first = true;
                }
                generated.insert(generated.end(), chunk.begin(), chunk.end());
                return on_tokens ? on_tokens(chunk) : true;
            };

            const models::SpecStats dec =
                use_spec
                    ? runtime_->run_spec_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                stop_ids, *drafter_, emit_cb, cancel, prompt.ids)
                    : runtime_->run_plain_decode(pre.last_logits_dev, prompt_tokens, budget, sampling,
                                                 stop_ids, emit_cb, cancel, prompt.ids);
            cuda::sync_download(runtime_->stream());

            if (saw_first) {
                stats.decode_s = dec.generated_tokens > 1 ? seconds_since(decode_t0) : 0.0;
            } else {
                stats.prefill_s = seconds_since(t_req);
                stats.ttft_s = stats.prefill_s;
                stats.decode_s = 0.0;
            }
            stats.generated_tokens = dec.generated_tokens;
            stats.spec_rounds = dec.rounds;
            stats.spec_accepted_tokens = dec.accepted_tokens;
            stats.finish = (hit_ctx_cap && dec.finish == FinishReason::length)
                               ? FinishReason::ctx_limit
                               : dec.finish;

            SEPPIA_CHECK(dec.materialized_tokens >= 0 &&
                             static_cast<std::size_t>(dec.materialized_tokens) <= generated.size(),
                         "LiveEngine::generate: materialized_tokens out of range");
            const auto materialized = static_cast<std::size_t>(dec.materialized_tokens);
            const bool drafter_synced = (drafter_ == nullptr) || dec.drafter_synced;
            stats.materialized_tokens = dec.materialized_tokens;
            stats.drafter_synced = drafter_synced;
            session_->note_decoded(std::span<const int32_t>(generated.data(), materialized),
                                   drafter_synced);
            finalize_request_metrics(stats);
            return stats;
        } catch (...) {
            session_->forget_state();
            refresh_vram_cache();
            throw;
        }
    }

  private:
    void refresh_vram_cache() noexcept {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        try {
            const cuda::ScopedDevice guard(head_device_);
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return;
        } catch (...) {
            return;
        }
        std::lock_guard lock(stats_mu_);
        cached_stats_.vram_used_bytes = total_bytes - free_bytes;
        cached_stats_.vram_total_bytes = total_bytes;
        if (session_) cached_stats_.used_ctx_tokens = session_->used_ctx_tokens();
        if (store_) cached_stats_.parking = store_->stats();
    }

    void finalize_request_metrics(const GenerateStats& stats) {
        perf::state().emit(perf::Summary{
            .kv_format = kv::name_of(kv_format_),
            .reuse_mode = name_of(stats.reuse),
            .prompt_tokens = stats.prompt_tokens,
            .reused_tokens = stats.reused_tokens,
            .generated_tokens = stats.generated_tokens,
            .spec_rounds = stats.spec_rounds,
            .spec_accepted_tokens = stats.spec_accepted_tokens,
            .prefill_s = stats.prefill_s,
            .decode_s = stats.decode_s,
            .ttft_s = stats.ttft_s,
        });

        refresh_vram_cache();
        std::lock_guard lock(stats_mu_);
        cached_stats_.last_request = stats;
    }

    std::string model_id_;
    int head_device_ = 0;
    kv::Format kv_format_ = kv::Format::int8;
    std::unique_ptr<models::ModelRuntime> runtime_;
    std::unique_ptr<draft::Drafter> drafter_;
    std::unique_ptr<tier::Store> store_;
    std::unique_ptr<Session> session_;

    mutable std::mutex stats_mu_;
    LiveStats cached_stats_{};
};

}  // namespace

std::unique_ptr<Engine> open_engine(const Options& options) {
    return std::make_unique<LiveEngine>(options);
}

}  // namespace seppia
