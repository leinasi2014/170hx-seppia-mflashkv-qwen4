#pragma once

#include "core/cuda/graph.h"
#include "core/cuda/memory.h"
#include "core/cuda/stream.h"
#include "kernels/attn/attn.h"
#include "kernels/blas/blas.h"
#include "kernels/control/control.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "kernels/moe/moe.h"
#include "models/common/model.h"
#include "models/inkling2/arch.h"
#include "models/inkling2/dspark.h"
#include "models/inkling2/edit.h"
#include "models/inkling2/state.h"
#include "models/inkling2/vision.h"
#include "models/inkling2/weights.h"
#include "nn/ctx.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace seppia::models::inkling2 {

struct ChunkImageSpan {
    const PromptImage* img = nullptr;
    int local_row = 0;
    int token_count = 0;
};

struct DensePart {
    int begin;
    int end;
    int input;
};

struct TreeSpecRuntime {
    cuda::Graph verify_graph;
    cuda::Graph accept_graph;
    cuda::MappedHost record_host;
    cuda::DeviceBuffer dev_buf;
    bool verify_ready = false;
    bool accept_ready = false;
    const void* bound_prop = nullptr;

    int32_t* branch_dev() const noexcept { return static_cast<int32_t*>(dev_buf.data()); }
    int32_t* argmax_dev() const noexcept { return static_cast<int32_t*>(dev_buf.data()) + 4; }
    void* record_host_ptr() noexcept { return record_host.data(); }
    void* record_dev_ptr() const noexcept { return record_host.device_ptr(); }
    void reset_graphs() noexcept {
        verify_graph.reset();
        accept_graph.reset();
        verify_ready = false;
        accept_ready = false;
        bound_prop = nullptr;
    }
};

struct PrunedUnembed {
    cuda::DeviceBuffer index_buf;
    cuda::DeviceBuffer ws_buf;
    kernels::head::pruned::Index index{};
    kernels::head::pruned::Workspace ws{};
    weights::Dense unpadded_weights{};
    bool ready = false;

    void reset() noexcept {
        index_buf.reset();
        ws_buf.reset();
        index = {};
        ws = {};
        unpadded_weights = {};
        ready = false;
    }
};

inline kernels::dense::Mix make_mix_args(int m, const float* const* blocks, int nblocks,
                                         const float* base, const float* write,
                                         const edit::Visit& visit, float* partial_out,
                                         const float* queries, int q_count, const float* norm_w,
                                         void* out_bf16, float* out_f32) noexcept {
    kernels::dense::Mix p{};
    p.blocks = nblocks > 0 ? blocks : nullptr;
    p.nblocks = nblocks;
    p.base = base;
    p.write = write;
    p.visit = write != nullptr ? visit : edit::Visit{};
    p.partial_out = partial_out;
    p.queries = queries;
    p.queries_count = q_count;
    p.norm_w = norm_w;
    p.out_bf16 = out_bf16;
    p.out_f32 = out_f32;
    p.m = m;
    return p;
}

inline bool is_stop_token(int32_t tok, std::span<const int32_t> stop_ids) noexcept {
    for (int32_t s : stop_ids) {
        if (tok == s) return true;
    }
    return false;
}

inline kernels::head::SamplingParams make_sampling_params(const Sampling& sampling) noexcept {
    kernels::head::SamplingParams p{};
    p.temperature = sampling.temperature;
    p.top_k = sampling.top_k.value_or(0);
    p.top_p = sampling.top_p;
    p.softcap = 0.0f;
    p.min_p = sampling.min_p;
    return p;
}

inline kernels::head::PenaltyParams make_penalty_params(const Sampling& sampling) noexcept {
    return kernels::head::PenaltyParams{sampling.presence_penalty, sampling.frequency_penalty,
                                        sampling.repetition_penalty};
}

inline void hist_ptrs_for(const DecodeOut& out, const float* (&ptrs)[4]) noexcept {
    ptrs[0] = out.hist_k;
    ptrs[1] = out.hist_v;
    ptrs[2] = out.hist_attn;
    ptrs[3] = out.hist_mlp;
}

inline FinishReason finish_reason_of(bool cancel, bool stop, bool len) noexcept {
    return cancel ? FinishReason::cancelled
           : stop ? FinishReason::stop
           : len  ? FinishReason::length
                  : FinishReason::ctx_limit;
}

inline uint32_t* measure_counter_sentinel() noexcept {
    static uint32_t dummy = 0;
    return &dummy;
}

class Inkling2Runtime final : public ModelRuntime {
  public:
    Inkling2Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Inkling2Runtime() override;

    const ModelConfig& config() const noexcept override { return cfg_.model; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return resolved_policy_; }
    uint64_t model_hash() const noexcept override { return model_hash_; }
    std::string_view family_name() const noexcept override { return "inkling2"; }
    int vocab_size() const noexcept override { return k_vocab_unpadded; }
    int max_ctx_tokens() const noexcept override { return cfg_.max_ctx_tokens; }
    kv::Format kv_format() const noexcept override { return state_->kv_format; }
    bool has_vision() const noexcept override { return vision_ != nullptr; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override;
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }
    draft::SharedWeights shared_drafter_weights() const noexcept override;
    kernels::head::pruned::Handle pruned_unembed() const noexcept;
    void bind_drafter(draft::Drafter* drafter) override;
    void finalize_ctx_and_graphs(int fitted_ctx_tokens) override;
    void reset_state() override;
    void set_inputs(std::span<const int32_t> tokens, int position) override;

    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter) override;

    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel,
                               std::span<const int32_t> prompt_ids = {}) override;

    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel,
                              std::span<const int32_t> prompt_ids = {}) override;

    std::size_t checkpoint_bytes() const noexcept override;
    std::size_t full_rows_bytes(int tokens) const noexcept override;
    void save_device_checkpoint() override;
    void restore_device_checkpoint() override;
    std::vector<ConstDeviceSpan> park_read_spans(int tokens) const override;
    std::vector<DeviceSpan> park_write_spans(int tokens) override;
    const float* checkpoint_logits_dev() const noexcept override;
    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;

  private:
    void init_segments();
    void sample_one_row(const float* logits_dev, const kernels::head::SamplingParams& params,
                        kernels::head::SamplerRng& rng, int32_t* out_dev, Stream s);
    int32_t sample_host_token(const float* logits_dev, const kernels::head::SamplingParams& sp,
                              kernels::head::SamplerRng& rng, MappedControlBlock* host_blk,
                              MappedControlBlock* dev_blk, cuda::Event& done, Stream s);
    void verify_logits(const float* logits_dev, int m, const draft::Proposal& prop,
                       const kernels::head::SamplingParams& sp, kernels::head::SamplerRng& rng,
                       const int32_t* forced_target_dev, kernels::head::AcceptResult* out_dev,
                       Stream s);

    void run_dense_prefill(nn::Ctx& c, const weights::Dense& w, const uint16_t* x_bf16, int x_slots,
                           uint16_t* y_bf16, int ldy, int m, const DensePart* parts, int nparts,
                           bool multi_wproj_scale, void* blas_ws, std::size_t blas_ws_bytes);
    void prefill_gates(nn::Ctx& c, const kernels::dense::GateRows& rows, int num_gates, int t_len,
                       const uint16_t* down, const uint16_t* forget, const uint16_t* gain,
                       const float* norm_w, uint16_t* out, const nn::Workspace& blas_ws);
    void prefill_embed_chunk(nn::Ctx& c, int t_len, const ResidualBlocks& rb,
                             const std::vector<ChunkImageSpan>& chunk_imgs,
                             std::span<const int32_t> chunk_tokens, const gpu::Paths& no_pdl_paths);
    void prefill_visit_attn(nn::Ctx& c, int v, int l, int p, int t_len, int pos0, int kpos_rows,
                            const Layer& layer, const ResidualBlocks& rb, const BlockTables* bt,
                            const float* part, const float* y2, float* hid, const float* base,
                            const float* write, const edit::Visit& prev_mlp_edit, bool msgs,
                            bool record_taps, int& tap, uint16_t* taps, float* msgs_buf,
                            float* y, const nn::Workspace& blas_ws, const gpu::Paths& paths,
                            const gpu::Paths& no_pdl_paths);
    void prefill_visit_moe(nn::Ctx& c, int v, int t_len, const Layer& layer, const BlockTables* bt,
                           const float* hid, bool boundary, bool msgs, const float* msgs_buf,
                           const float* y, float* part, float* y2, const nn::Workspace& blas_ws,
                           const gpu::Paths& paths);
    void prefill_chunk(nn::Ctx& c, int max_chunk, int t_len, int pos0, bool record_taps,
                       const std::vector<ChunkImageSpan>& chunk_imgs,
                       std::span<const int32_t> chunk_tokens, draft::Drafter* drafter,
                       bool emit_last_logits);
    std::size_t measure_prefill_scratch(int max_chunk);

    void decode_visit_attn(nn::Ctx& c, int v, int l, int p, int m, const Layer& layer,
                           const ResidualBlocks& rb, const DecodeOut* out, const BlockTables* bt,
                           const float* part, const float* y2, float* hid, const float* base,
                           const float* write, const edit::Visit& prev_mlp_edit, bool msgs,
                           bool history, bool record_taps, int& tap, const int64_t* pos_dev,
                           const uint8_t* tree_mask_dev, const int8_t* pos_delta_dev,
                           const kernels::dense::WorkspaceBytes& dense_wb, float* msgs_buf,
                           float* proj_out, float* y);
    void decode_visit_moe(nn::Ctx& c, int v, int m, int r_rows, const Layer& layer,
                          const DecodeOut* out, const BlockTables* bt, const float* hid,
                          bool boundary, bool msgs, bool history, const uint8_t* tree_mask_dev,
                          const kernels::dense::WorkspaceBytes& dense_wb, const float* msgs_buf,
                          const float* proj_out, const float* y, float* part, float* y2);
    void decode_pass(nn::Ctx& c, int m, const DecodeOut* out, const BlockTables* bt,
                     const int64_t* pos_dev, bool history, bool record_taps,
                     const uint8_t* tree_mask_dev, const int8_t* pos_delta_dev, bool emit_logits);
    void run_decode(int m, const int64_t* pos_dev, bool history, bool record_taps, Stream s,
                    const uint8_t* tree_mask_dev = nullptr, const int8_t* pos_delta_dev = nullptr,
                    bool emit_logits = true);
    std::size_t measure_decode_scratch(int max_m);

    SpecStats run_plain_decode_forced(const float* first_logits_dev, int start_pos,
                                      int max_new_tokens, const Sampling& sampling,
                                      std::span<const int32_t> stop_ids,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                      CancelToken cancel, std::span<const int32_t> prompt_ids);
    void init_penalty_state(const kernels::head::PenaltyParams& pen,
                            std::span<const int32_t> prompt_ids, MappedControlBlock* host_blk,
                            MappedControlBlock* dev_blk, Stream s);
    void record_penalty_tokens(std::span<const int32_t> toks, MappedControlBlock* host_blk,
                               MappedControlBlock* dev_blk, Stream s);
    const float* apply_single_row_penalty(const float* logits_dev,
                                          const kernels::head::PenaltyParams& pen, Stream s);

    void emit_greedy_verify_branch(Stream cs, int m, const draft::Proposal& branch_prop,
                                   int32_t* argmax_dst, bool is_forced,
                                   MappedControlBlock* dev_blk);
    void prepare_spec_graphs(bool use_greedy_switch, bool use_tree_spec, bool forced,
                             const kernels::control::Widths& widths,
                             const draft::Proposal& fixed_prop, draft::Drafter& drafter,
                             draft::DeviceDrafter* dspark, MappedControlBlock* dev_blk, Stream s);

    RuntimeConfig cfg_;
    weights::Policy resolved_policy_;
    uint64_t model_hash_ = 0;
    cuda::OwnedStream stream_;
    cuda::OwnedStream capture_stream_;
    std::unique_ptr<Weights> weights_;
    edit::Plan edit_;
    std::unique_ptr<State> state_;
    std::unique_ptr<ScratchArena> scratch_;
    std::unique_ptr<VisionEncoder> vision_;
    draft::Drafter* drafter_ = nullptr;
    PrunedUnembed pruned_unembed_{};

    cuda::DeviceBuffer segments_buf_;
    const int* seg_sliding_single_ = nullptr;
    const int* seg_sliding_multi_ = nullptr;
    const int* seg_full_ = nullptr;
    TreeSpecRuntime tree_spec_{};

    cuda::MappedHost chain_host_;
    std::array<cuda::Event, 2> chain_done_;
    std::array<cuda::Graph, k_decode_widths.size()> step_graphs_;
    cuda::Graph greedy_step1_graph_;
    cuda::Graph verify_switch_graph_;
    bool has_verify_switch_ = false;
    std::array<bool, k_decode_widths.size()> width_enabled_{true, false, false, false, false};
    std::array<bool, k_decode_widths.size()> step_has_history_{false, true, true, true, true};
    std::vector<int> verify_widths_;
};

}  // namespace seppia::models::inkling2
