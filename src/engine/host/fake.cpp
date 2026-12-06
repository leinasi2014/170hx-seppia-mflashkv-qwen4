#include "engine/host/fake.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

namespace seppia {
namespace {

constexpr int k_image_tile_px = 40;
constexpr auto k_cancel_poll_slice = std::chrono::milliseconds(5);

LiveStats populate_default_stats(const FakeConfig& cfg) {
    LiveStats st = cfg.initial_stats;
    if (st.model_id.empty()) st.model_id = cfg.model_id;
    if (st.gpu_name.empty()) st.gpu_name = "CPU FakeEngine";
    if (st.gpu_cc == 0) st.gpu_cc = 89;
    if (st.gpu_sms == 0) st.gpu_sms = 128;
    if (st.vram_total_bytes == 0) st.vram_total_bytes = std::size_t{24} << 30;
    if (st.vram_used_bytes == 0) st.vram_used_bytes = std::size_t{12} << 30;
    if (st.ready_s <= 0.0) st.ready_s = 0.05;
    if (st.precision_name.empty()) st.precision_name = "int8+nvfp4+k8v4";
    if (st.dense_summary.empty()) st.dense_summary = "int8";
    if (st.kv_bytes == 0) st.kv_bytes = kv::total_bytes(st.kv_format, cfg.max_ctx_tokens);
    st.max_ctx_tokens = cfg.max_ctx_tokens;
    if (st.prefill_chunk_tokens == 0) st.prefill_chunk_tokens = 2048;
    st.has_vision = cfg.has_vision;
    if (!st.parking.host.has_value()) {
        st.parking.host = tier::Usage{0, 0, std::size_t{16} << 30};
    }
    return st;
}

}  // namespace

FakeEngine::FakeEngine(FakeConfig config)
    : config_(std::move(config)), stats_(populate_default_stats(config_)) {
    if (config_.chunk_tokens <= 0) config_.chunk_tokens = 1;
}

LiveStats FakeEngine::live_stats() const {
    std::lock_guard lock(mu_);
    return stats_;
}

std::vector<FakeEngine::Call> FakeEngine::calls() const {
    std::lock_guard lock(mu_);
    return calls_;
}

bool FakeEngine::sleep_cancellable(double delay_s, CancelToken cancel) {
    if (delay_s <= 0.0) return !cancel.is_requested();
    const auto delay = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(delay_s));
    const auto deadline = std::chrono::steady_clock::now() + delay;
    while (std::chrono::steady_clock::now() < deadline) {
        if (cancel.is_requested()) return false;
        const auto remaining = deadline - std::chrono::steady_clock::now();
        const auto step = std::min<std::chrono::steady_clock::duration>(remaining, k_cancel_poll_slice);
        if (step > std::chrono::steady_clock::duration::zero()) {
            std::this_thread::sleep_for(step);
        }
    }
    return !cancel.is_requested();
}

int FakeEngine::image_tile_tokens(const PromptImage& img) noexcept {
    if (img.height_px <= 0 || img.width_px <= 0) return 0;
    const int rows = (img.height_px + k_image_tile_px - 1) / k_image_tile_px;
    const int cols = (img.width_px + k_image_tile_px - 1) / k_image_tile_px;
    return rows * cols;
}

GenerateStats FakeEngine::generate(
    const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens,
    CancelToken cancel,
    std::atomic<int>* reused_tokens_out) {
    if (!config_.has_vision && !prompt.images.empty()) {
        throw std::invalid_argument("vision is disabled on this engine");
    }
    const int prompt_tokens = static_cast<int>(prompt.ids.size());
    if (prompt_tokens >= config_.max_ctx_tokens) {
        throw std::invalid_argument("prompt exceeds max_ctx_tokens");
    }

    int image_tokens = 0;
    for (const PromptImage& img : prompt.images) image_tokens += image_tile_tokens(img);

    std::size_t call_idx = 0;
    int reused = 0;
    ReuseMode reuse = ReuseMode::none;
    {
        std::lock_guard lock(mu_);
        call_idx = calls_.size();
        calls_.push_back(Call{
            std::vector<int32_t>(prompt.ids.begin(), prompt.ids.end()),
            max_new_tokens,
            sampling,
            static_cast<int>(prompt.images.size()),
            image_tokens,
        });
        if (!last_seq_.empty() && last_seq_.size() < prompt.ids.size() &&
            std::equal(last_seq_.begin(), last_seq_.end(), prompt.ids.begin())) {
            reused = static_cast<int>(last_seq_.size());
            reuse = ReuseMode::extend;
        }
    }
    if (reused_tokens_out != nullptr) {
        reused_tokens_out->store(reused, std::memory_order_release);
    }

    if (config_.on_start) config_.on_start();

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> output;
    if (!sampling.forced.empty()) {
        output.assign(sampling.forced.begin(), sampling.forced.end());
    } else if (config_.responder) {
        output = config_.responder(prompt);
    } else {
        output = config_.default_tokens;
    }

    const int room = std::max(0, config_.max_ctx_tokens - prompt_tokens);
    const int requested = std::max(0, max_new_tokens);
    const int cap = std::min({static_cast<int>(output.size()), requested, room});
    const std::unordered_set<int32_t> stops(stop_ids.begin(), stop_ids.end());

    const auto t_prefill_end = std::chrono::steady_clock::now();
    double ttft_s = 0.0;
    int yielded = 0;
    FinishReason finish = FinishReason::stop;
    bool cancelled = false;
    bool stopped = false;
    std::vector<int32_t> emitted;
    emitted.reserve(static_cast<std::size_t>(cap));

    if (cancel.is_requested()) {
        finish = FinishReason::cancelled;
        cancelled = true;
    } else {
        int i = 0;
        while (i < cap) {
            if (!sleep_cancellable(config_.token_delay_s, cancel)) {
                finish = FinishReason::cancelled;
                cancelled = true;
                break;
            }
            const int end = std::min(cap, i + config_.chunk_tokens);
            int emit_end = end;
            bool hit_stop = false;
            for (int k = i; k < end; ++k) {
                if (stops.contains(output[static_cast<std::size_t>(k)])) {
                    emit_end = k + 1;
                    hit_stop = true;
                    break;
                }
            }
            const int count = emit_end - i;
            if (yielded == 0) {
                ttft_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }
            yielded += count;
            emitted.insert(emitted.end(), output.begin() + i, output.begin() + emit_end);
            {
                std::lock_guard lock(mu_);
                calls_[call_idx].yielded_tokens = yielded;
            }
            const bool more = on_tokens
                                  ? on_tokens(std::span<const int32_t>(output.data() + i,
                                                                       static_cast<std::size_t>(count)))
                                  : true;
            i = emit_end;
            if (cancel.is_requested()) {
                finish = FinishReason::cancelled;
                cancelled = true;
                break;
            }
            if (hit_stop) {
                finish = FinishReason::stop;
                stopped = true;
                break;
            }
            if (!more) {
                if (yielded >= requested) {
                    finish = FinishReason::length;
                } else {
                    finish = FinishReason::stop;
                    stopped = true;
                }
                break;
            }
        }
        if (!cancelled && !stopped && finish == FinishReason::stop && i >= cap) {
            if (cap == room && room < requested && room < static_cast<int>(output.size())) {
                finish = FinishReason::ctx_limit;
            } else if (cap == requested && requested < static_cast<int>(output.size())) {
                finish = FinishReason::length;
            }
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    GenerateStats st;
    st.prompt_tokens = prompt_tokens;
    st.reused_tokens = reused;
    st.generated_tokens = yielded;
    st.prefill_s = std::chrono::duration<double>(t_prefill_end - t0).count();
    st.decode_s = std::chrono::duration<double>(t_end - t_prefill_end).count();
    st.ttft_s = ttft_s > 0.0 ? ttft_s : st.prefill_s;
    st.reuse = reuse;
    st.finish = finish;

    {
        std::lock_guard lock(mu_);
        calls_[call_idx].finish = finish;
        calls_[call_idx].cancelled = cancelled;
        calls_[call_idx].done = true;

        last_seq_.assign(prompt.ids.begin(), prompt.ids.end());
        last_seq_.insert(last_seq_.end(), emitted.begin(), emitted.end());

        stats_.used_ctx_tokens = static_cast<int>(last_seq_.size());
        stats_.last_request = st;
    }
    return st;
}

}  // namespace seppia
