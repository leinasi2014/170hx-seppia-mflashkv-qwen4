#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

kernels::head::SamplingParams to_sampling_params(const Sampling& s) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = s.temperature;
    p.top_k = s.top_k.value_or(0);
    p.top_p = s.top_p;
    p.softcap = 0.0f;
    p.min_p = s.min_p;
    return p;
}

kernels::head::PenaltyParams to_penalty_params(const Sampling& s) noexcept {
    return kernels::head::PenaltyParams{s.presence_penalty, s.frequency_penalty,
                                        s.repetition_penalty};
}

void init_penalty_state(State& st, int vocab, const kernels::head::PenaltyParams& pen,
                        std::span<const int32_t> prompt_ids, Stream s) {
    if (!pen.active()) return;
    CUDA_CHECK(cudaMemsetAsync(st.dev_penalty_state, 0,
                               static_cast<std::size_t>(vocab) * sizeof(uint32_t), s));
    if (pen.repetition == 1.0f || prompt_ids.empty()) return;
    std::size_t off = 0;
    while (off < prompt_ids.size()) {
        const int n = static_cast<int>(
            std::min<std::size_t>(prompt_ids.size() - off, State::k_penalty_chunk));
        if (off > 0) cuda::sync_download(s);
        std::memcpy(st.host_penalty_tokens_pinned, prompt_ids.data() + off,
                    static_cast<std::size_t>(n) * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(st.dev_penalty_tokens, st.host_penalty_tokens_pinned,
                                   static_cast<std::size_t>(n) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, s));
        kernels::head::mark_prompt_tokens(st.dev_penalty_state, vocab, st.dev_penalty_tokens, n, s);
        off += static_cast<std::size_t>(n);
    }
}

void record_generated_tokens(State& st, int vocab, std::span<const int32_t> toks, Stream s) {
    if (toks.empty()) return;
    const int n = static_cast<int>(std::min<std::size_t>(toks.size(), State::k_penalty_chunk));
    std::memcpy(st.host_penalty_tokens_pinned, toks.data(),
                static_cast<std::size_t>(n) * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(st.dev_penalty_tokens, st.host_penalty_tokens_pinned,
                               static_cast<std::size_t>(n) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    kernels::head::add_generated_tokens(st.dev_penalty_state, vocab, st.dev_penalty_tokens, n, s);
}

const float* apply_single_row_penalty(State& st, int vocab, const float* logits_dev,
                                      const kernels::head::PenaltyParams& pen, Stream s) {
    if (!pen.active()) return logits_dev;
    if (logits_dev != st.dev_logits) {
        CUDA_CHECK(cudaMemcpyAsync(st.dev_logits, logits_dev,
                                   static_cast<std::size_t>(vocab) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s));
    }
    kernels::head::apply_penalties(st.dev_logits, 1, vocab, vocab, st.dev_penalty_state, nullptr,
                                   pen, s);
    return st.dev_logits;
}

}  // namespace

void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_decode_m, "qwen4::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx,
                 "qwen4::set_inputs: position exceeds max_ctx_tokens");

    for (int i = 0; i < m; ++i) {
        state_->last_set_tokens[static_cast<std::size_t>(i)] = tokens[static_cast<std::size_t>(i)];
        state_->host_tokens_pinned[i] = tokens[static_cast<std::size_t>(i)];
    }
    state_->host_pos_pinned[0] = static_cast<int64_t>(position);
    state_->host_pos_pinned[1] = static_cast<int64_t>(position) + state_->rope_pos_delta;
    state_->last_set_m = m;
    state_->cur_pos = position;

    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        if (st.front) {
            CUDA_CHECK(cudaMemcpyAsync(st.dev_tokens, state_->host_tokens_pinned,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st.stream.get()));
        }
        CUDA_CHECK(cudaMemcpyAsync(st.dev_pos, state_->host_pos_pinned, 2 * sizeof(int64_t),
                                   cudaMemcpyHostToDevice, st.stream.get()));
    }
}

const float* Qwen4Runtime::run_step(int m) { return run_decode_impl(m, true, false); }

const float* Qwen4Runtime::run_step_eager(int m) { return run_decode_impl(m, false, false); }

void Qwen4Runtime::run_greedy_step1() {
    if (make_lm_head().supports_argmax_fused(1)) {
        (void)run_decode_impl(1, true, false, true);
        return;
    }
    const float* logits = run_decode_impl(1, true, false, false);
    const cuda::ScopedDevice guard(state_->head().spec.device);
    nn::Ctx c = nn::Ctx::over(state_->head().decode_scratch.data(),
                              state_->head().decode_scratch.capacity_bytes(),
                              state_->head().stream.get());
    nn::Sampler sampler{};
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    sampler.argmax(c, {logits, 1, model_.vocab_size}, state_->dev_argmax, model_.vocab_size, hws);
}

void Qwen4Runtime::decode_argmax1(int32_t token, int position) {
    if (position < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    (void)run_decode_impl(1, true, false, true);
    state_->token_history.push_back(token);
    state_->cur_pos = position + 1;
}

const float* Qwen4Runtime::decode_logits(int32_t token, int position) {
    if (position < static_cast<int>(state_->token_history.size())) {
        state_->token_history.resize(static_cast<std::size_t>(position));
    }
    const std::array<int32_t, 1> tok{token};
    set_inputs(tok, position);
    const float* logits = run_step(1);
    state_->token_history.push_back(token);
    state_->cur_pos = position + 1;
    return logits;
}

void Qwen4Runtime::commit_verify_to(int accepted_idx) {
    SEPPIA_CHECK(accepted_idx >= 0 && accepted_idx < k_max_decode_m,
                 "qwen4: invalid verify commit index");
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        if (!st.gdn_layers.empty()) {
            kernels::gdn::commit_replay_ssm(st.gdn_replay_params, accepted_idx + 1, nullptr, s);
        }
        if (st.snap_copy_count > 0) {
            kernels_q4::commit_snap_states_batched(st.d_snap_copy_descs, st.snap_copy_count,
                                                   accepted_idx, nullptr, s);
        }
    }
}

SpecStats Qwen4Runtime::run_plain_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const cuda::ScopedDevice head_guard(state_->head().spec.device);
    const Stream hs = state_->head().stream.get();
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    const kernels::head::PenaltyParams pen = to_penalty_params(sampling);
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), 0ULL};
    init_penalty_state(*state_, model_.vocab_size, pen, prompt_ids, hs);

    auto select_token = [&](const float* logits_dev, int gen_idx) -> int32_t {
        if (static_cast<std::size_t>(gen_idx) < sampling.forced.size()) {
            if (pen.active()) cuda::sync_download(hs);
            return sampling.forced[static_cast<std::size_t>(gen_idx)];
        }
        const float* eff_logits =
            apply_single_row_penalty(*state_, model_.vocab_size, logits_dev, pen, hs);
        nn::Ctx c = nn::Ctx::over(state_->head().decode_scratch.data(),
                                  state_->head().decode_scratch.capacity_bytes(), hs);
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {eff_logits, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {eff_logits, 1, model_.vocab_size}, rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
        return *state_->host_out_token_pinned;
    };

    const bool use_fused_argmax = sampler.params.temperature <= 0.0f && !pen.active() &&
                                  sampling.forced.empty() &&
                                  make_lm_head().supports_argmax_fused(1);
    auto read_dev_argmax = [&]() -> int32_t {
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
        return *state_->host_out_token_pinned;
    };

    const float* logits = first_logits_dev;
    bool has_dev_argmax = false;
    int pos = start_pos;
    stats.finish = FinishReason::length;

    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int32_t tok = has_dev_argmax ? read_dev_argmax() : select_token(logits, step);
        ++stats.generated_tokens;
        ++stats.rounds;

        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            if (!on_tokens(emitted)) {
                stats.finish = FinishReason::cancelled;
                break;
            }
        }
        if (is_stop_token(tok, stop_ids)) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (step + 1 >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        if (pen.active()) {
            const std::array<int32_t, 1> rec{tok};
            record_generated_tokens(*state_, model_.vocab_size, rec, hs);
        }
        if (use_fused_argmax) {
            decode_argmax1(tok, pos);
            has_dev_argmax = true;
        } else {
            logits = decode_logits(tok, pos);
        }
        ++pos;
    }

    return stats;
}

SpecStats Qwen4Runtime::run_spec_decode(
    const float* first_logits_dev, int start_pos, int max_new_tokens, const Sampling& sampling,
    std::span<const int32_t> stop_ids, draft::Drafter& drafter,
    const std::function<bool(std::span<const int32_t>)>& on_tokens, CancelToken cancel,
    std::span<const int32_t> prompt_ids) {
    const bool has_snaps = std::any_of(
        state_->stages.begin(), state_->stages.end(),
        [](const StageState& st) { return static_cast<bool>(st.snap_arena); });
    if (!sampling.forced.empty() || !has_snaps) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids,
                                on_tokens, cancel, prompt_ids);
    }

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const cuda::ScopedDevice head_guard(state_->head().spec.device);
    const Stream hs = state_->head().stream.get();
    const kernels::head::Workspace hws{state_->head_scratch, state_->head_scratch_bytes,
                                       state_->head_counters, state_->head_counter_bytes};
    nn::Sampler sampler{to_sampling_params(sampling)};
    const kernels::head::PenaltyParams pen = to_penalty_params(sampling);
    kernels::head::SamplerRng rng{sampling.seed.value_or(1337ULL), 0ULL};
    const kernels::head::VerifyScratch vsc{state_->verify_probs, state_->verify_resid, nullptr,
                                           nullptr};
    init_penalty_state(*state_, model_.vocab_size, pen, prompt_ids, hs);

    auto sample_first = [&](const float* logits_dev) -> int32_t {
        const float* eff_logits =
            apply_single_row_penalty(*state_, model_.vocab_size, logits_dev, pen, hs);
        nn::Ctx c = nn::Ctx::over(state_->head().decode_scratch.data(),
                                  state_->head().decode_scratch.capacity_bytes(), hs);
        if (sampler.params.temperature <= 0.0f) {
            sampler.argmax(c, {eff_logits, 1, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
        } else {
            sampler.sample(c, {eff_logits, 1, model_.vocab_size}, rng, state_->dev_argmax,
                           model_.vocab_size, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                   sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        check_allreduce();
        return *state_->host_out_token_pinned;
    };

    int32_t anchor = sample_first(first_logits_dev);
    ++stats.generated_tokens;
    if (on_tokens) {
        const std::array<int32_t, 1> emitted{anchor};
        if (!on_tokens(emitted)) {
            stats.finish = FinishReason::cancelled;
            return stats;
        }
    }
    if (is_stop_token(anchor, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens) {
        stats.finish = FinishReason::length;
        return stats;
    }

    int pos = start_pos;
    if (pos >= state_->max_ctx) {
        stats.finish = FinishReason::ctx_limit;
        return stats;
    }
    if (pen.active()) {
        const std::array<int32_t, 1> rec{anchor};
        record_generated_tokens(*state_, model_.vocab_size, rec, hs);
    }

    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
    const uint16_t* const taps_dev =
        wants_raw_hc_ ? reinterpret_cast<const uint16_t*>(state_->dev_hc_mid)
                      : (drafter.has_taps() ? state_->dev_taps : nullptr);

    draft::Proposal prop = drafter.propose(anchor, pos, sampler.params.temperature,
                                           next_draft_seed(), state_->head().stream.get());
    std::array<int32_t, k_max_decode_m> batch_tokens{};
    std::array<int32_t, k_max_decode_m> committed{};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= state_->max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int rem_ctx = state_->max_ctx - pos;
        const int rem_gen = max_new_tokens - stats.generated_tokens;
        const int max_k = std::min({prop.max_tokens, k_max_decode_m - 1, rem_ctx - 1, rem_gen - 1});
        int k_draft = 0;
        if (max_k > 0 && prop.tokens_dev != nullptr) {
            if (prop.host_count >= 0) {
                k_draft = std::min(prop.host_count, max_k);
                if (k_draft > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        state_->host_draft_tokens_pinned, prop.tokens_dev,
                        static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, state_->head().stream.get()));
                    cuda::sync_download(state_->head().stream.get());
                }
            } else {
                if (prop.count_dev != nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_count_pinned, prop.count_dev,
                                               sizeof(int32_t), cudaMemcpyDeviceToHost,
                                               state_->head().stream.get()));
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    state_->host_draft_tokens_pinned, prop.tokens_dev,
                    static_cast<std::size_t>(max_k) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                    state_->head().stream.get()));
                cuda::sync_download(state_->head().stream.get());
                const int dev_k =
                    prop.count_dev != nullptr ? *state_->host_draft_count_pinned : max_k;
                k_draft = std::clamp(dev_k, 0, max_k);
            }
        }

        const int round_pos = pos;

        if (k_draft == 0) {
            int32_t next_tok = 0;
            if (sampler.params.temperature <= 0.0f && !pen.active() &&
                make_lm_head().supports_argmax_fused(1)) {
                decode_argmax1(anchor, round_pos);
                pos = round_pos + 1;
                CUDA_CHECK(cudaMemcpyAsync(state_->host_out_token_pinned, state_->dev_argmax,
                                           sizeof(int32_t), cudaMemcpyDeviceToHost, hs));
                cuda::sync_download(hs);
                check_allreduce();
                next_tok = *state_->host_out_token_pinned;
            } else {
                const float* logits = decode_logits(anchor, round_pos);
                pos = round_pos + 1;
                next_tok = sample_first(logits);
            }
            ++stats.generated_tokens;
            ++stats.rounds;
            bool hit_cancel = false;
            if (on_tokens) {
                const std::array<int32_t, 1> emitted{next_tok};
                if (!on_tokens(emitted)) hit_cancel = true;
            }
            const bool hit_stop = is_stop_token(next_tok, stop_ids);
            const bool hit_len = stats.generated_tokens >= max_new_tokens;
            const bool hit_ctx = pos >= state_->max_ctx;
            if (hit_cancel || hit_stop || hit_len || hit_ctx || cancel.is_requested()) {
                drafter.finish_round({}, nullptr, taps_dev, round_pos + 1, state_->head().stream.get());
                if (hit_cancel || cancel.is_requested()) stats.finish = FinishReason::cancelled;
                else if (hit_stop) stats.finish = FinishReason::stop;
                else if (hit_len) stats.finish = FinishReason::length;
                else stats.finish = FinishReason::ctx_limit;
                break;
            }
            const std::array<int32_t, 1> verified{next_tok};
            if (pen.active()) record_generated_tokens(*state_, model_.vocab_size, verified, hs);
            anchor = next_tok;
            prop = drafter.advance(verified, nullptr, taps_dev, round_pos + 1,
                                   sampler.params.temperature, next_draft_seed(), hs);
            continue;
        }

        const int m = k_draft + 1;
        batch_tokens[0] = anchor;
        for (int i = 0; i < k_draft; ++i) {
            batch_tokens[static_cast<std::size_t>(i + 1)] = state_->host_draft_tokens_pinned[i];
        }

        set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                   round_pos);
        const bool use_argmax_only = sampler.params.temperature <= 0.0f && !pen.active() &&
                                     make_lm_head().supports_argmax_fused(m);
        const float* logits = run_decode_impl(m, true, true, use_argmax_only);

        draft::Proposal clipped = prop;
        clipped.max_tokens = k_draft;
        clipped.host_count = k_draft;
        nn::Ctx c = nn::Ctx::over(state_->head().decode_scratch.data(),
                                  state_->head().decode_scratch.capacity_bytes(), hs);
        if (use_argmax_only) {
            sampler.verify_greedy_from_argmax(c, state_->dev_argmax, m, clipped, state_->dev_accept);
        } else {
            if (pen.active()) {
                kernels::head::apply_penalties(state_->dev_logits, m, model_.vocab_size,
                                               model_.vocab_size, state_->dev_penalty_state,
                                               clipped.tokens_dev, pen, hs);
            }
            sampler.verify(c, {logits, m, model_.vocab_size}, clipped, rng, state_->dev_accept,
                           model_.vocab_size, vsc, hws);
        }
        CUDA_CHECK(cudaMemcpyAsync(state_->host_accept_pinned, state_->dev_accept,
                                   sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                   hs));
        cuda::sync_download(hs);
        check_allreduce();

        const int accepted = std::clamp(state_->host_accept_pinned->accepted, 0, k_draft);
        const int32_t next_tok = state_->host_accept_pinned->next;

        for (int i = 0; i < accepted; ++i) {
            committed[static_cast<std::size_t>(i)] = state_->host_draft_tokens_pinned[i];
        }
        committed[static_cast<std::size_t>(accepted)] = next_tok;

        const int round_len = accepted + 1;
        bool hit_stop = false;
        int emit_n = 0;
        for (int i = 0; i < round_len; ++i) {
            if (stats.generated_tokens + emit_n >= max_new_tokens) break;
            ++emit_n;
            if (is_stop_token(committed[static_cast<std::size_t>(i)], stop_ids)) {
                hit_stop = true;
                break;
            }
        }
        stats.rounds += 1;
        stats.accepted_tokens += accepted;
        stats.generated_tokens += emit_n;

        const int keep_acc = std::max(0, emit_n - 1);
        commit_verify_to(keep_acc);
        for (int i = 0; i <= keep_acc; ++i) {
            state_->token_history.push_back(batch_tokens[static_cast<std::size_t>(i)]);
        }
        pos = round_pos + keep_acc + 1;
        state_->cur_pos = pos;

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        bool hit_cancel = cancel.is_requested();
        if (on_tokens && !emit_span.empty() && !on_tokens(emit_span)) {
            hit_cancel = true;
        }
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= state_->max_ctx;
        const bool terminal = hit_cancel || hit_stop || hit_len || hit_ctx;

        if (terminal) {
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, taps_dev, round_pos + 1, state_->head().stream.get());
            for (const StageState& st : state_->stages) {
                if (st.stage_idx == state_->head_stage_idx) continue;
                const cuda::ScopedDevice guard(st.spec.device);
                cuda::sync_download(st.stream.get());
            }
            if (hit_cancel) stats.finish = FinishReason::cancelled;
            else if (hit_stop) stats.finish = FinishReason::stop;
            else if (hit_len) stats.finish = FinishReason::length;
            else stats.finish = FinishReason::ctx_limit;
            break;
        }

        if (pen.active()) {
            record_generated_tokens(
                *state_, model_.vocab_size,
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
                hs);
        }
        anchor = next_tok;
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, taps_dev, round_pos + 1, sampler.params.temperature, next_draft_seed(), hs);
    }

    return stats;
}

}  // namespace seppia::models::qwen4
