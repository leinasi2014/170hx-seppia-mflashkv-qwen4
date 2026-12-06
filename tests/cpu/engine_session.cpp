#include "engine/cuda/session.h"
#include "engine/host/options.h"
#include "test_support.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia;

class ContractDrafter final : public draft::Drafter {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::dflash2; }
    bool has_taps() const noexcept override { return true; }
    int max_tokens() const noexcept override { return 7; }
    uint64_t fingerprint_hash() const noexcept override { return 1; }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }

    void reset(Stream) override {
        live_tokens_.clear();
        ckpt_tokens_.clear();
        has_ckpt_ = false;
    }

    void note_prompt(std::span<const int32_t> tokens, const uint16_t*, int start_token_pos,
                     Stream) override {
        if (start_token_pos != static_cast<int>(live_tokens_.size())) {
            throw std::runtime_error("ContractDrafter::note_prompt: start_token_pos desync");
        }
        live_tokens_.insert(live_tokens_.end(), tokens.begin(), tokens.end());
    }

    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float,
                            uint64_t, Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int,
                      Stream) override {}

    void save_checkpoint(Stream) override {
        ckpt_tokens_ = live_tokens_;
        has_ckpt_ = true;
    }

    void restore_checkpoint(Stream) override {
        if (!has_ckpt_) throw std::runtime_error("ContractDrafter::restore: no checkpoint");
        live_tokens_ = ckpt_tokens_;
    }

    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return ckpt_tokens_; }
    void adopt_checkpoint(std::span<const int32_t>, Stream) override {}

    void advance_live(std::span<const int32_t> toks) {
        live_tokens_.insert(live_tokens_.end(), toks.begin(), toks.end());
    }

    const std::vector<int32_t>& live_tokens() const noexcept { return live_tokens_; }

  private:
    std::vector<int32_t> live_tokens_;
    std::vector<int32_t> ckpt_tokens_;
    bool has_ckpt_ = false;
};

class ContractRuntime final : public models::ModelRuntime {
  public:
    explicit ContractRuntime(int max_ctx = 128) : max_ctx_(max_ctx) {}

    const ModelConfig& config() const noexcept override { return cfg_; }
    const gpu::Facts& facts() const noexcept override { return facts_; }
    const gpu::Paths& paths() const noexcept override { return paths_; }
    Stream stream() const noexcept override { return nullptr; }
    const edit::Plan& edit_plan() const noexcept override { return edit_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return 42; }
    std::string_view family_name() const noexcept override { return "qwen4"; }
    int vocab_size() const noexcept override { return 1024; }
    int max_ctx_tokens() const noexcept override { return max_ctx_; }
    kv::Format kv_format() const noexcept override { return kv::Format::seal42; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_width(int m) const noexcept override { return m >= 1 && m <= 8; }
    std::span<const int> verify_widths() const noexcept override { return widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override { return {}; }
    void bind_drafter(draft::Drafter* d) override { drafter_ = d; }
    void finalize_ctx_and_graphs(int ctx) override { max_ctx_ = ctx; }

    void reset_state() override {
        live_tokens_.clear();
        ckpt_tokens_.clear();
        has_ckpt_ = false;
    }

    void set_inputs(std::span<const int32_t>, int) override {}
    const float* run_step(int) override { return &dummy_logits_; }
    const float* run_step_eager(int) override { return &dummy_logits_; }
    void run_greedy_step1() override {}
    const float* decode_logits(int32_t token, int position) override {
        if (position != static_cast<int>(live_tokens_.size())) {
            throw std::runtime_error("ContractRuntime::decode_logits: position desync");
        }
        live_tokens_.push_back(token);
        return &dummy_logits_;
    }

    models::PrefillResult prefill(const models::PrefillRequest& req,
                                  draft::Drafter* drafter) override {
        if (req.start_pos != static_cast<int>(live_tokens_.size())) {
            throw std::runtime_error(
                "ContractRuntime::prefill: start_pos does not match materialized GPU state");
        }
        last_prefill_start_ = req.start_pos;
        last_prefill_len_ = static_cast<int>(req.tokens.size());
        live_tokens_.insert(live_tokens_.end(), req.tokens.begin(), req.tokens.end());
        if (drafter != nullptr) {
            drafter->note_prompt(req.tokens, nullptr, req.start_pos, nullptr);
        }
        return models::PrefillResult{&dummy_logits_, static_cast<int>(req.tokens.size()), false};
    }

    models::SpecStats run_plain_decode(const float*, int, int, const Sampling&,
                                       std::span<const int32_t>,
                                       const std::function<bool(std::span<const int32_t>)>&,
                                       CancelToken, std::span<const int32_t>) override {
        return {};
    }

    models::SpecStats run_spec_decode(const float*, int, int, const Sampling&,
                                      std::span<const int32_t>, draft::Drafter&,
                                      const std::function<bool(std::span<const int32_t>)>&,
                                      CancelToken, std::span<const int32_t>) override {
        return {};
    }

    std::size_t checkpoint_bytes() const noexcept override { return 0; }
    std::size_t full_rows_bytes(int) const noexcept override { return 0; }

    void save_device_checkpoint() override {
        ckpt_tokens_ = live_tokens_;
        has_ckpt_ = true;
    }

    void restore_device_checkpoint() override {
        if (!has_ckpt_) throw std::runtime_error("ContractRuntime::restore: no checkpoint");
        live_tokens_ = ckpt_tokens_;
    }

    std::vector<ConstDeviceSpan> park_read_spans(int) const override { return {}; }
    std::vector<DeviceSpan> park_write_spans(int) override { return {}; }
    const float* checkpoint_logits_dev() const noexcept override { return &dummy_logits_; }
    void copy_logits_to_host(const float*, std::span<float>) const override {}

    const std::vector<int32_t>& live_tokens() const noexcept { return live_tokens_; }
    int last_prefill_start() const noexcept { return last_prefill_start_; }
    int last_prefill_len() const noexcept { return last_prefill_len_; }

  private:
    ModelConfig cfg_{};
    gpu::Facts facts_{};
    gpu::Paths paths_{};
    edit::Plan edit_{};
    weights::Policy policy_{};
    std::array<int, 8> widths_{1, 2, 3, 4, 5, 6, 7, 8};
    draft::Drafter* drafter_ = nullptr;
    int max_ctx_ = 128;
    float dummy_logits_ = 0.0f;
    std::vector<int32_t> live_tokens_;
    std::vector<int32_t> ckpt_tokens_;
    bool has_ckpt_ = false;
    int last_prefill_start_ = -1;
    int last_prefill_len_ = -1;
};

void test_cancel_after_decode_logits_accounting() {
    ContractRuntime rt(64);
    Session session(rt, nullptr, nullptr, 256);

    const std::vector<int32_t> p1_ids{10, 20, 30, 40};
    const Prompt p1{p1_ids, {}};
    const Session::PrefillOutcome o1 = session.prepare_and_prefill(p1, {});
    SEPPIA_TEST_CHECK(o1.reuse == ReuseMode::none);
    SEPPIA_TEST_EQ(session.used_ctx_tokens(), 4);

    rt.decode_logits(50, 4);
    const draft::Drafter* no_drafter = nullptr;
    models::SpecStats dec{};
    dec.generated_tokens = 1;
    dec.materialized_tokens = 1;
    dec.drafter_synced = false;
    dec.finish = FinishReason::cancelled;
    const std::vector<int32_t> generated{50};
    session.note_decoded(
        std::span<const int32_t>(generated.data(), static_cast<std::size_t>(dec.materialized_tokens)),
        (no_drafter == nullptr) || dec.drafter_synced);
    SEPPIA_TEST_EQ(session.used_ctx_tokens(), 5);
    SEPPIA_TEST_EQ(rt.live_tokens().size(), std::size_t{5});

    const std::vector<int32_t> p2_ids{10, 20, 30, 40, 50, 60, 70};
    const Prompt p2{p2_ids, {}};
    const Session::PrefillOutcome o2 = session.prepare_and_prefill(p2, {});
    SEPPIA_TEST_CHECK(o2.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(o2.reused_tokens, 5);
    SEPPIA_TEST_EQ(rt.last_prefill_start(), 5);
    SEPPIA_TEST_EQ(rt.last_prefill_len(), 2);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p2_ids);

    rt.decode_logits(80, 7);
    const std::vector<int32_t> gen2{80};
    session.note_decoded(gen2, true);
    const std::vector<int32_t> p3_ids{10, 20, 30, 40, 50, 60, 70, 99};
    const Prompt p3{p3_ids, {}};
    const Session::PrefillOutcome o3 = session.prepare_and_prefill(p3, {});
    SEPPIA_TEST_CHECK(o3.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(o3.reused_tokens, 7);
    SEPPIA_TEST_EQ(rt.last_prefill_start(), 7);
    SEPPIA_TEST_EQ(rt.last_prefill_len(), 1);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p3_ids);
}

void test_forced_fallback_drafter_sync_truth() {
    ContractRuntime rt(64);
    ContractDrafter drafter;
    rt.bind_drafter(&drafter);
    Session session(rt, &drafter, nullptr, 256);

    const std::vector<int32_t> p1_ids{1, 2, 3, 4};
    const Prompt p1{p1_ids, {}};
    const Session::PrefillOutcome o1 = session.prepare_and_prefill(p1, {});
    SEPPIA_TEST_CHECK(o1.reuse == ReuseMode::none);
    SEPPIA_TEST_CHECK(rt.live_tokens() == drafter.live_tokens());

    rt.decode_logits(10, 4);
    rt.decode_logits(11, 5);
    const std::vector<int32_t> forced_mat{10, 11};
    session.note_decoded(forced_mat, false);
    SEPPIA_TEST_EQ(session.used_ctx_tokens(), 6);
    SEPPIA_TEST_EQ(drafter.live_tokens().size(), std::size_t{4});

    const std::vector<int32_t> p2_ids{1, 2, 3, 4, 10, 11, 12};
    const Prompt p2{p2_ids, {}};
    const Session::PrefillOutcome o2 = session.prepare_and_prefill(p2, {});
    SEPPIA_TEST_CHECK(o2.reuse == ReuseMode::checkpoint);
    SEPPIA_TEST_EQ(o2.reused_tokens, 4);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p2_ids);
    SEPPIA_TEST_CHECK(drafter.live_tokens() == p2_ids);

    rt.decode_logits(13, 7);
    rt.decode_logits(14, 8);
    const std::vector<int32_t> spec_mat{13, 14};
    drafter.advance_live(spec_mat);
    session.note_decoded(spec_mat, true);

    const std::vector<int32_t> p3_ids{1, 2, 3, 4, 10, 11, 12, 13, 14, 15};
    const Prompt p3{p3_ids, {}};
    const Session::PrefillOutcome o3 = session.prepare_and_prefill(p3, {});
    SEPPIA_TEST_CHECK(o3.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(o3.reused_tokens, 9);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p3_ids);
    SEPPIA_TEST_CHECK(drafter.live_tokens() == p3_ids);

    session.note_decoded({}, true);
    const std::vector<int32_t> p4_ids{1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16};
    const Prompt p4{p4_ids, {}};
    const Session::PrefillOutcome o4 = session.prepare_and_prefill(p4, {});
    SEPPIA_TEST_CHECK(o4.reuse == ReuseMode::extend);
    SEPPIA_TEST_EQ(o4.reused_tokens, 10);
    SEPPIA_TEST_CHECK(rt.live_tokens() == p4_ids);
    SEPPIA_TEST_CHECK(drafter.live_tokens() == p4_ids);
}

}  // namespace

int main() {
    return seppia::test::run("engine_session", [] {
        test_cancel_after_decode_logits_accounting();
        test_forced_fallback_drafter_sync_truth();
    });
}
