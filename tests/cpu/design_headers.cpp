#include "core/host/perf.h"
#include "seppia/draft.h"
#include "seppia/edit.h"
#include "seppia/edit_visit.h"
#include "seppia/engine.h"
#include "seppia/gpu.h"
#include "seppia/gpu_facts.h"
#include "seppia/kv.h"
#include "seppia/model_config.h"
#include "seppia/tier.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "seppia/weights_policy.h"
#include "test_support.h"

#include <utility>

int main() {
    return seppia::test::run("design_headers", [] {
        using namespace seppia;

        static_assert(kv::visit_bytes(kv::Format::bf16, 1) == 8 * 512);
        static_assert(kv::visit_bytes(kv::Format::fp8, 1) == 8 * 256);
        static_assert(kv::total_bytes(kv::Format::int8, 16) == 16 * 16640);
        static_assert(kv::total_bytes(kv::Format::k8v4, 16) == 16 * 12416);
        static_assert(kv::total_bytes(kv::Format::fp4, 16) == 16 * 9216);
        static_assert(kv::total_bytes(kv::Format::int4, 16) == 16 * 8320);

        static_assert(weights::storage_bytes(weights::Storage::nvfp4_ggml, 64, 1) == 36);
        static_assert(weights::storage_bytes(weights::Storage::q4_k, 2304, 2304) == 9ULL * 144 * 2304);
        static_assert(!weights::storage_bytes(weights::Storage::q4_k, ModelConfig::inkling2_mini().inter_size, 128 * 2304).has_value());
        static_assert(weights::storage_bytes(weights::Storage::q4_k, 256, 0) == 0);
        static_assert(!weights::storage_bytes(weights::Storage::f32, std::numeric_limits<std::size_t>::max() / 2, 2).has_value());
        static_assert(!weights::storage_bytes(static_cast<weights::Storage>(255), 64, 1).has_value());
        static_assert(weights::storage_bytes(weights::Storage::q5_0, ModelConfig::inkling2_mini().inter_size, 1).has_value());
        static_assert(weights::storage_bytes(weights::Storage::q8_0, ModelConfig::inkling2_mini().inter_size, 1).has_value());

        static_assert(kv::parse("k8v4") == kv::Format::k8v4);
        static_assert(kv::name_of(kv::Format::k8v4) == "k8v4");
        static_assert(weights::parse_dense("int8") == weights::DenseFormat::int8);
        static_assert(weights::parse_expert("q4_k") == weights::ExpertFormat::q4_k);
        static_assert(gpu::parse("4090") == gpu::Preset::rtx_4090);
        static_assert(gpu::name_of(gpu::Preset::rtx_4090) == "4090");
        static_assert(draft::parse("mtp") == draft::Kind::mtp);
        static_assert(draft::parse("suffix") == draft::Kind::suffix);
        static_assert(draft::parse("hybrid") == draft::Kind::hybrid);
        static_assert(!draft::parse("ngram").has_value());
        static_assert(draft::name_of(draft::Kind::dspark) == "dspark");
        static_assert(draft::name_of(draft::Kind::mtp) == "mtp");
        static_assert(edit::name_of(edit::Kind::combined) == "combined");
        static_assert(name_of(ReuseMode::parked) == "parked");
        static_assert(name_of(FinishReason::cancelled) == "cancelled");

        DeviceSpan empty{};
        SEPPIA_TEST_CHECK(empty.rows == 0 && empty.packed_bytes() == 0);
        DeviceSpan rw{nullptr, 64, 0, 4};
        ConstDeviceSpan ro = rw;
        SEPPIA_TEST_CHECK(ro.effective_stride_bytes() == 64 && ro.packed_bytes() == 256);

        edit::Plan a{};
        a.kind = edit::Kind::steer;
        a.attn.resize(1);
        a.attn[0].steer_alpha = 1.0f;
        edit::Plan b = std::move(a);
        SEPPIA_TEST_CHECK(!a.is_active() && b.is_active() && a.attn.empty() &&
                          a.attn_at(0).steer_alpha == 0.0f && b.attn_at(0).steer_alpha == 1.0f);

        weights::Policy pol{};
        pol.wproj.push_back(weights::DenseFormat::q4_k);
        pol.wo.push_back(weights::DenseFormat::q6_k);
        SEPPIA_TEST_CHECK(pol.wproj[0] != pol.wo[0]);

        constexpr ModelConfig ink = ModelConfig::inkling2_mini();
        static_assert(ink.hidden == 2304 && ink.num_layers == 24 && ink.gqa() == 3);
        static_assert(ink.is_moe() && ink.is_looped());

        gpu::Paths paths{};
        SEPPIA_TEST_CHECK(paths.gates_router == gpu::GatesRouterPath::non_coop);

        draft::Proposal prop{};
        prop.logits_stride_elems = ModelConfig::inkling2_mini().vocab_padded;
        SEPPIA_TEST_CHECK(prop.logits_stride_elems % 4 == 0);

        perf::State ps{};
        ps.note(nullptr, nullptr);
        ps.decode_graph.hit(true);
        SEPPIA_TEST_CHECK(ps.decode_graph.seen && !ps.decode_graph.off);

        ps.reset();
        ps.decode_graph.hit(true);
        ps.note("seal_unpack_fallback", "context exceeded 512K");
        ps.note("seal_unpack_fallback", "context exceeded 512K");
        ps.note("alpha_fallback", "first reason");
        const perf::Summary sum{};
        const perf::EmitLines r1 = ps.take_emit(sum);
        SEPPIA_TEST_CHECK(r1.summary.find("[seppia:perf]") == 0);
        SEPPIA_TEST_EQ(r1.warning,
                       std::string("[seppia:perf:warn] alpha_fallback(x1: first reason); "
                                   "seal_unpack_fallback(x2: context exceeded 512K)"));

        const perf::EmitLines r2 = ps.take_emit(sum);
        SEPPIA_TEST_CHECK(r2.warning.empty());

        ps.note("seal_unpack_fallback", "context exceeded 512K");
        const perf::EmitLines r3 = ps.take_emit(sum);
        SEPPIA_TEST_EQ(r3.warning,
                       std::string("[seppia:perf:warn] seal_unpack_fallback(x1: context exceeded 512K)"));
        {
            std::lock_guard<std::mutex> lk(ps.notes_mu);
            SEPPIA_TEST_EQ(ps.notes.at("seal_unpack_fallback").first, std::size_t{3});
            SEPPIA_TEST_EQ(ps.notes.at("alpha_fallback").first, std::size_t{1});
        }

        ps.reset();
        ps.note("seal_unpack_fallback", "after reset");
        const perf::EmitLines r4 = ps.take_emit(sum);
        SEPPIA_TEST_EQ(r4.warning,
                       std::string("[seppia:perf:warn] seal_unpack_fallback(x1: after reset)"));

        Options opts{};
        SEPPIA_TEST_CHECK(opts.preset == gpu::Preset::auto_pick);
    });
}
