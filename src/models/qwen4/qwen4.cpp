#include "models/qwen4/qwen4.h"
#include "models/qwen4/mtp.h"
#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/cuda/peer.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "kernels/moe/moe.h"
#include "models/common/registry.h"
#include "models/qwen4/qwen4_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>

namespace seppia::models::qwen4 {
namespace {

constexpr std::size_t k_align = 256;
constexpr std::size_t k_max_ple_ring_bytes = std::size_t{8} << 20;

struct ArenaPack {
    std::size_t total_bytes = 0;

    std::size_t add(const char*, std::size_t bytes, std::size_t align) noexcept {
        total_bytes = math::align_up(total_bytes, align);
        const std::size_t off = total_bytes;
        total_bytes += bytes;
        return off;
    }

    std::size_t finish() const noexcept { return math::align_up(total_bytes, k_align); }
};

std::unique_ptr<ModelRuntime> create_qwen4(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Qwen4Runtime>(cfg, std::move(edit_plan));
}

int full_interval(const ModelConfig& m) noexcept {
    return m.full_attn_interval > 0 ? m.full_attn_interval : k_full_interval;
}

}  // namespace

void register_family() { register_factory(ArchFamily::qwen4, &create_qwen4); }

ModelConfig local_model_config(const ModelConfig& full, int tp_size) {
    if (tp_size <= 1) return full;
    SEPPIA_CHECK(tp_size == 2, "qwen4: only TP=2 is supported");
    const int gdn_k = full.gdn_k_heads > 0 ? full.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v = full.gdn_v_heads > 0 ? full.gdn_v_heads : k_gdn_v_heads;
    const int sh_inter = full.shared_inter_size > 0 ? full.shared_inter_size : k_shared_inter;
    SEPPIA_CHECK(full.q_heads >= 2 && (full.q_heads % 2) == 0 && full.kv_heads >= 2 &&
                     (full.kv_heads % 2) == 0 && (full.q_heads % full.kv_heads) == 0,
                 "qwen4: attention head counts incompatible with TP=2");
    SEPPIA_CHECK(gdn_k >= 2 && (gdn_k % 2) == 0 && gdn_v >= gdn_k && (gdn_v % gdn_k) == 0 &&
                     (gdn_v % 2) == 0,
                 "qwen4: GDN head counts incompatible with TP=2");
    SEPPIA_CHECK(full.inter_size >= 2 && (full.inter_size % 2) == 0 && sh_inter >= 2 &&
                     (sh_inter % 2) == 0 && (full.hidden % 8) == 0,
                 "qwen4: MLP dimensions incompatible with TP=2");
    ModelConfig loc = full;
    loc.q_heads = full.q_heads / 2;
    loc.kv_heads = full.kv_heads / 2;
    loc.gdn_k_heads = gdn_k / 2;
    loc.gdn_v_heads = gdn_v / 2;
    loc.inter_size = full.inter_size / 2;
    loc.shared_inter_size = sh_inter / 2;
    return loc;
}

void TpWorker::start() {
    if (thread.joinable()) return;
    stop = false;
    pending_seq = 0;
    done_seq = 0;
    thread = std::thread([this] {
        for (;;) {
            std::function<void()> fn;
            uint64_t seq = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || pending_seq != done_seq; });
                if (stop) return;
                seq = pending_seq;
                fn = std::move(task);
            }
            std::exception_ptr err;
            try {
                fn();
            } catch (...) {
                err = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                error = err;
                done_seq = seq;
            }
            done_cv.notify_one();
        }
    });
}

void TpWorker::shutdown() noexcept {
    {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
    }
    cv.notify_one();
    if (thread.joinable()) thread.join();
}

std::vector<StageSpec> plan_stages(const RuntimeConfig& cfg, const ModelConfig& model) {
    std::vector<int> devices = cfg.devices;
    if (devices.empty()) devices.push_back(cuda::current_device());
    if (cfg.parallel == ParallelMode::none) {
        SEPPIA_CHECK(devices.size() == 1, "qwen4: several devices require --parallel pp or tp");
        return {StageSpec{devices.front(), 0, model.num_layers, 0, 1, true, true}};
    }
    if (cfg.parallel == ParallelMode::tp) {
        SEPPIA_CHECK(devices.size() == 2, "qwen4: tensor parallelism requires exactly 2 devices");
        const ModelConfig loc = local_model_config(model, 2);
        const kernels::moe::Shape mshape = kernels::moe::Shape::from(loc);
        SEPPIA_CHECK(mshape.has_fast_tile(),
                     "qwen4: TP=2 local MoE shape has no supported tile kernel");
        return {
            StageSpec{devices[0], 0, model.num_layers, 0, 2, true, true},
            StageSpec{devices[1], 0, model.num_layers, 1, 2, true, false},
        };
    }
    const int stages = static_cast<int>(devices.size());
    SEPPIA_CHECK(stages >= 2 && stages <= k_max_stages,
                 "qwen4: pipeline parallelism needs 2.." + std::to_string(k_max_stages) +
                     " devices");
    const int iv = full_interval(model);
    SEPPIA_CHECK(model.num_layers % iv == 0,
                 "qwen4: num_layers must be a multiple of the full-attention interval");
    const int periods = model.num_layers / iv;
    SEPPIA_CHECK(periods >= stages, "qwen4: too few layer periods for the requested stages");
    std::vector<StageSpec> out;
    out.reserve(devices.size());
    for (int s = 0; s < stages; ++s) {
        out.push_back(StageSpec{devices[static_cast<std::size_t>(s)], periods * s / stages * iv,
                                periods * (s + 1) / stages * iv, 0, 1, s == 0, s + 1 == stages});
    }
    SEPPIA_CHECK(model.ple_layer_idx < 0 || model.ple_layer_idx < out.front().layer_end,
                 "qwen4: the PLE layer must live on the first pipeline stage");
    return out;
}

Qwen4Runtime::Qwen4Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model.hidden > 0 ? cfg.model : ModelConfig::qwen4_35b_a3b()),
      local_model_(local_model_config(model_, cfg.parallel == ParallelMode::tp ? 2 : 1)),
      edit_plan_(std::move(edit_plan)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    state_->kv_fmt = resolve_kv_format(cfg_.profile.precision.kv);
    state_->num_full = num_full_layers(model_);
    state_->num_gdn = num_gdn_layers(model_);
    verify_widths_ = {1, 2, 3, 4, 5, 6, 7, 8};
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);

    const std::vector<StageSpec> specs = plan_stages(cfg_, model_);
    const int iv = full_interval(model_);
    state_->stages.resize(specs.size());
    std::vector<Stream> streams;
    streams.reserve(specs.size());
    for (std::size_t s = 0; s < specs.size(); ++s) {
        StageState& st = state_->stages[s];
        st.stage_idx = static_cast<int>(s);
        st.spec = specs[s];
        st.front = specs[s].front;
        st.head = specs[s].head;
        if (st.head) state_->head_stage_idx = static_cast<int>(s);
        for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
            (is_full_attn(il, iv) ? st.full_layers : st.gdn_layers).push_back(il);
        }
        const cuda::ScopedDevice guard(st.spec.device);
        st.stream = cuda::OwnedStream::create(true);
        st.graphs = std::make_unique<model::GraphCache<GraphKey, std::monostate, 96>>();
        streams.push_back(st.stream.get());
    }

    if (is_tp()) {
        cuda::AllReduceOptions aro{};
        const int max_chunk = std::max(1, std::min(cfg_.profile.prefill_chunk_tokens, 2048));
        aro.max_rows = std::max(k_max_decode_m, max_chunk);
        aro.hidden = model_.hidden;
        if (cfg_.allreduce == AllReduceMode::bounce) {
            aro.backend = cuda::AllReduceBackend::host_bounce;
            aro.allow_fallback = false;
        } else if (cfg_.allreduce == AllReduceMode::direct) {
            aro.backend = cuda::AllReduceBackend::direct_p2p;
            aro.allow_fallback = false;
        } else {
            aro.backend = cuda::AllReduceBackend::direct_p2p;
            aro.allow_fallback = true;
        }
        ar_ = cuda::AllReduce2::create(specs[0].device, specs[1].device, aro);
        tp_worker_.start();
    } else {
        for (std::size_t s = 0; s + 1 < specs.size(); ++s) {
            links_.emplace_back(specs[s].device, specs[s + 1].device);
        }
    }

    weights_ = load_weights(cfg_, model_, specs, streams);
    state_->has_ple = weights_->has_ple_table && model_.ple_layer_idx >= 0 &&
                      model_.ple_layer_idx < model_.num_layers &&
                      weights_->stages[0].layers[static_cast<std::size_t>(model_.ple_layer_idx)]
                          .ple.valid();

    if (!cfg_.vision_disabled) {
        std::optional<std::filesystem::path> vpath = cfg_.vision_path;
        if (!vpath.has_value()) vpath = find_vision_weights(cfg_.model_path);
        if (vpath.has_value()) {
            const cuda::ScopedDevice guard(state_->front().spec.device);
            vision_ = std::make_unique<VisionEncoder>(*vpath, cfg_.facts,
                                                      cfg_.profile.precision.paths,
                                                      cfg_.profile.precision.vision,
                                                      state_->front().stream.get());
            if (is_tp()) {
                vision_link_.emplace(specs[0].device, specs[1].device);
            }
        }
    }
    plan_segments();

    const gpu::Paths& paths = cfg_.profile.precision.paths;
    auto& ps = perf::state();
    ps.decode_graph.hit(graphs_enabled_, "disabled by config", false);
    ps.l2_hints.hit(paths.l2_hints == gpu::L2HintMode::evict_first,
                    cfg_.facts.has_l2_evict_first ? "disabled by profile"
                                                  : "requires sm_80+ & CUDA 12.4/13.4+",
                    false);
    const LayerWeights& first_lw =
        weights_->stages[0].layers[static_cast<std::size_t>(state_->stages[0].spec.layer_begin)];
    auto is_ampere_int8_dense = [](const weights::Dense& w) noexcept {
        switch (w.format) {
            case weights::DenseFormat::int8:
            case weights::DenseFormat::q4_0:
            case weights::DenseFormat::q5_0:
            case weights::DenseFormat::q8_0:
            case weights::DenseFormat::iq4_nl:
            case weights::DenseFormat::mxfp4:
            case weights::DenseFormat::q4_k:
            case weights::DenseFormat::q5_k:
            case weights::DenseFormat::q6_k:
            case weights::DenseFormat::iq4_xs:
                return w.data != nullptr;
            default:
                return false;
        }
    };
    const weights::Dense& first_hc_down =
        first_lw.hc_attn.has_merged_down_inject() ? first_lw.hc_attn.down_inject
                                                  : first_lw.hc_attn.down;
    const bool ampere_int8_pin =
        (cfg_.facts.cc() == 80 || cfg_.facts.cc() == 86) && !cfg_.facts.has_fp8 &&
        (is_ampere_int8_dense(first_hc_down) || is_ampere_int8_dense(first_lw.gdn.out) ||
         is_ampere_int8_dense(first_lw.qsa.o));
    ps.prefill_gemm_pin.hit(paths.prefill_gemm == gpu::PrefillGemmPath::pinned_algo ||
                                ampere_int8_pin,
                            "heuristic cuBLASLt", false);
    const kernels::moe::Shape loc_shape = kernels::moe::Shape::from(local_model_);
    const bool q8_split_mma =
        first_lw.moe.experts.w13_format == weights::ExpertFormat::q8_0 &&
        first_lw.moe.experts.w13_scale != nullptr &&
        first_lw.moe.experts.w2_format == weights::ExpertFormat::q8_0 &&
        first_lw.moe.experts.w2_scale != nullptr &&
        kernels::moe::wgemm_q8_supported(first_lw.moe.experts.w13_format,
                                         first_lw.moe.experts.gate_up, true, cfg_.facts,
                                         loc_shape);
    ps.moe_mma.hit(paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a || q8_split_mma,
                   "bf16 dequant MMA", false);
}

void Qwen4Runtime::drain_all() noexcept {
    if (!state_) return;
    int prev = -1;
    (void)cudaGetDevice(&prev);
    for (StageState& st : state_->stages) {
        (void)cudaSetDevice(st.spec.device);
        if (st.ple_copy_stream) cuda::drain_teardown(st.ple_copy_stream.get());
        if (st.aux_stream) cuda::drain_teardown(st.aux_stream.get());
        if (st.stream) cuda::drain_teardown(st.stream.get());
    }
    if (prev >= 0) (void)cudaSetDevice(prev);
}

void Qwen4Runtime::clear_graphs() noexcept {
    if (!state_) return;
    int prev = -1;
    (void)cudaGetDevice(&prev);
    for (StageState& st : state_->stages) {
        if (!st.graphs) continue;
        (void)cudaSetDevice(st.spec.device);
        st.graphs->clear();
    }
    if (prev >= 0) (void)cudaSetDevice(prev);
}

void Qwen4Runtime::check_allreduce() const {
    if (ar_) ar_.check();
}

Qwen4Runtime::~Qwen4Runtime() noexcept {
    tp_worker_.shutdown();
    drain_all();
    clear_graphs();
    int prev = -1;
    (void)cudaGetDevice(&prev);
    if (state_ && !state_->stages.empty()) {
        (void)cudaSetDevice(state_->front().spec.device);
    }
    vision_.reset();
    if (prev >= 0) (void)cudaSetDevice(prev);
}

void Qwen4Runtime::plan_segments() {
    segments_.clear();
    ple_split_segment_ = -1;
    const int split = (state_->has_ple && model_.ple_layer_idx > 0) ? model_.ple_layer_idx : 0;
    const std::size_t n_seg_stages = is_tp() ? std::size_t{1} : state_->stages.size();
    for (std::size_t s = 0; s < n_seg_stages; ++s) {
        const StageSpec& sp = state_->stages[s].spec;
        const int stage = static_cast<int>(s);
        if (s == 0 && split > sp.layer_begin && split < sp.layer_end) {
            segments_.push_back(DecodeSegment{stage, sp.layer_begin, split, false, false});
            ple_split_segment_ = static_cast<int>(segments_.size()) - 1;
            segments_.push_back(DecodeSegment{stage, split, sp.layer_end, false, false});
        } else {
            segments_.push_back(DecodeSegment{stage, sp.layer_begin, sp.layer_end, false, false});
            if (s == 0 && split == sp.layer_end) {
                ple_split_segment_ = static_cast<int>(segments_.size()) - 1;
            }
        }
    }
    segments_.front().first = true;
    segments_.back().last = true;
}

std::vector<DeviceShare> Qwen4Runtime::device_shares() const {
    std::vector<DeviceShare> out;
    if (is_tp()) {
        for (const StageState& st : state_->stages) {
            out.push_back(DeviceShare{st.spec.device, 0.5});
        }
        return out;
    }
    const int total = std::max(1, state_->num_full);
    for (const StageState& st : state_->stages) {
        out.push_back(DeviceShare{st.spec.device,
                                  static_cast<double>(std::max(1, st.num_full())) /
                                      static_cast<double>(total)});
    }
    return out;
}

draft::SharedWeights Qwen4Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    if (weights_ != nullptr) {
        sw.embed = weights_->head_embed.data != nullptr ? weights_->head_embed : weights_->embed;
        sw.embed_norm_dev = nullptr;
        sw.unembed = weights_->lm_head;
        sw.valid_vocab_size = model_.vocab_size;
        sw.embed_on_host = weights_->embed_on_host;
    }
    return sw;
}

bool Qwen4Runtime::has_native_mtp() const noexcept {
    return weights_ != nullptr && weights_->has_mtp_tensors;
}

std::unique_ptr<draft::Drafter> Qwen4Runtime::make_native_drafter(
    draft::Kind kind, const draft::Settings& settings, int max_ctx_tokens) {
    if (!has_native_mtp()) return nullptr;
    const cuda::ScopedDevice guard(state_->head().spec.device);
    return make_mtp_drafter(*this, kind, settings, max_ctx_tokens);
}

void Qwen4Runtime::bind_drafter(draft::Drafter* drafter) {
    drafter_ = drafter;
    clear_graphs();
    tap_slot_.assign(static_cast<std::size_t>(model_.num_layers), -1);
    num_taps_ = 0;
    wants_raw_hc_ = false;
    if (drafter_ != nullptr && drafter_->has_taps()) {
        const std::span<const int> ids = drafter_->requested_tap_layers();
        if (ids.empty()) {
            wants_raw_hc_ = true;
            return;
        }
        const int head_begin = state_->head().spec.layer_begin;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const int layer_id = ids[i];
            SEPPIA_CHECK(layer_id >= 0 && layer_id < model_.num_layers,
                         "qwen4::bind_drafter: target tap layer out of range");
            SEPPIA_CHECK(tap_slot_[static_cast<std::size_t>(layer_id)] < 0,
                         "qwen4::bind_drafter: duplicate target tap layer");
            SEPPIA_CHECK(layer_id + 1 >= head_begin,
                         "qwen4::bind_drafter: tap layer is produced before the head stage");
            tap_slot_[static_cast<std::size_t>(layer_id)] = static_cast<int>(i);
        }
        num_taps_ = static_cast<int>(ids.size());
    }
}

void Qwen4Runtime::allocate_stage_state(StageState& st, int ctx_tokens) {
    const cuda::ScopedDevice guard(st.spec.device);
    for (std::size_t i = 0; i < st.input_h2d_done.size(); ++i) {
        if (st.input_h2d_in_flight[i] && st.input_h2d_done[i]) {
            st.input_h2d_done[i].sync();
        }
        st.input_h2d_done[i] = cuda::Event::create();
        st.input_h2d_in_flight[i] = false;
    }
    if (!st.aux_stream) st.aux_stream = cuda::OwnedStream::create(true);
    if (!st.aux_fork_event) st.aux_fork_event = cuda::Event::create();
    if (!st.aux_join_event) st.aux_join_event = cuda::Event::create();
    const int iv = full_interval(model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const kv::Format fmt = state_->kv_fmt;
    const bool sealed = kv::is_sealed(fmt);
    const std::size_t kb = kv::k_bytes(fmt, ctx_tokens, local_model_);
    const std::size_t vb = kv::v_bytes(fmt, ctx_tokens, local_model_);
    const std::size_t ab = kv::aux_bytes(fmt, ctx_tokens, local_model_);
    const std::size_t sb = sealed ? kv::seal_sink_visit_bytes(local_model_) : 0;
    const std::size_t wb = sealed ? kv::seal_win_visit_bytes(local_model_) : 0;
    st.kv_sink_bytes = sb;
    st.kv_win_bytes = wb;
    const std::size_t nf = st.full_layers.size();
    const std::size_t ng = st.gdn_layers.size();
    const bool spec_enabled = (drafter_ != nullptr);
    const auto num_gdn = static_cast<std::size_t>(state_->num_gdn);

    std::fill(std::begin(st.kv_k), std::end(st.kv_k), nullptr);
    std::fill(std::begin(st.kv_v), std::end(st.kv_v), nullptr);
    std::fill(std::begin(st.kv_aux), std::end(st.kv_aux), nullptr);
    std::fill(std::begin(st.kv_k_sink), std::end(st.kv_k_sink), nullptr);
    std::fill(std::begin(st.kv_v_sink), std::end(st.kv_v_sink), nullptr);
    std::fill(std::begin(st.kv_k_win), std::end(st.kv_k_win), nullptr);
    std::fill(std::begin(st.kv_v_win), std::end(st.kv_v_win), nullptr);
    std::fill(std::begin(st.qsa_k_tail), std::end(st.qsa_k_tail), nullptr);
    std::fill(std::begin(st.qsa_k_tail_snap), std::end(st.qsa_k_tail_snap), nullptr);
    std::fill(std::begin(st.qsa_k_pool), std::end(st.qsa_k_pool), nullptr);
    st.gdn_conv.assign(num_gdn, nullptr);
    st.gdn_rec.assign(num_gdn, nullptr);
    st.gdn_replay_params = {};
    st.d_snap_copy_descs = nullptr;
    st.snap_copy_count = 0;
    if (spec_enabled) {
        st.gdn_conv_snap.assign(num_gdn, nullptr);
        st.gdn_ver_conv_out.assign(num_gdn, nullptr);
        st.gdn_ver_ba.assign(num_gdn, nullptr);
    } else {
        st.gdn_conv_snap.clear();
        st.gdn_ver_conv_out.clear();
        st.gdn_ver_ba.clear();
    }
    st.ple_conv = nullptr;
    st.ple_conv_snap = nullptr;

    {
        ArenaPack b;
        std::vector<std::size_t> k_off(nf), v_off(nf), a_off(nf), ks_off(nf), vs_off(nf), kw_off(nf),
            vw_off(nf);
        for (std::size_t i = 0; i < nf; ++i) {
            k_off[i] = b.add("kv_k", kb, k_align);
            v_off[i] = b.add("kv_v", vb, k_align);
            a_off[i] = ab > 0 ? b.add("kv_aux", ab, k_align) : 0;
            ks_off[i] = sb > 0 ? b.add("kv_ksink", sb, k_align) : 0;
            vs_off[i] = sb > 0 ? b.add("kv_vsink", sb, k_align) : 0;
            kw_off[i] = wb > 0 ? b.add("kv_kwin", wb, k_align) : 0;
            vw_off[i] = wb > 0 ? b.add("kv_vwin", wb, k_align) : 0;
        }
        st.kv_arena.resize(b.finish());
        for (std::size_t i = 0; i < nf; ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            st.kv_k[f] = st.kv_arena.at(k_off[i]);
            st.kv_v[f] = st.kv_arena.at(v_off[i]);
            st.kv_aux[f] = ab > 0 ? st.kv_arena.at(a_off[i]) : nullptr;
            st.kv_k_sink[f] = sb > 0 ? st.kv_arena.at(ks_off[i]) : nullptr;
            st.kv_v_sink[f] = sb > 0 ? st.kv_arena.at(vs_off[i]) : nullptr;
            st.kv_k_win[f] = wb > 0 ? st.kv_arena.at(kw_off[i]) : nullptr;
            st.kv_v_win[f] = wb > 0 ? st.kv_arena.at(vw_off[i]) : nullptr;
        }
    }

    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    {
        const std::size_t pool_b =
            static_cast<std::size_t>(state_->max_qsa_blocks) * static_cast<std::size_t>(idx_hd);
        ArenaPack b;
        std::vector<std::size_t> t_off(nf), p_off(nf);
        for (std::size_t i = 0; i < nf; ++i) {
            t_off[i] = b.add("qsa_tail", tail_b, k_align);
            p_off[i] = b.add("qsa_pool", pool_b, k_align);
        }
        st.qsa_arena.resize(b.finish());
        for (std::size_t i = 0; i < nf; ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            st.qsa_k_tail[f] = reinterpret_cast<float*>(st.qsa_arena.at(t_off[i]));
            st.qsa_k_pool[f] = reinterpret_cast<uint8_t*>(st.qsa_arena.at(p_off[i]));
        }
    }

    {
        const std::size_t conv_b = gdn_conv_layer_elems(local_model_) * sizeof(float);
        const std::size_t rec_b = gdn_rec_layer_elems(local_model_) * sizeof(float);
        ArenaPack b;
        std::vector<std::size_t> c_off(ng), r_off(ng);
        for (std::size_t i = 0; i < ng; ++i) {
            c_off[i] = b.add("gdn_conv", conv_b, k_align);
            r_off[i] = b.add("gdn_rec", rec_b, k_align);
        }
        st.gdn_arena.resize(b.finish());
        for (std::size_t i = 0; i < ng; ++i) {
            const auto g = static_cast<std::size_t>(gdn_index(st.gdn_layers[i], iv));
            st.gdn_conv[g] = reinterpret_cast<float*>(st.gdn_arena.at(c_off[i]));
            st.gdn_rec[g] = reinterpret_cast<float*>(st.gdn_arena.at(r_off[i]));
        }
    }

    if (st.front && state_->has_ple) {
        const std::size_t ple_b = ple_conv_state_bytes(model_);
        st.ple_state_arena.resize(math::align_up(ple_b, k_align));
        st.ple_conv = reinterpret_cast<float*>(st.ple_state_arena.data());
    }

    if (spec_enabled) {
        const int gdn_kh = local_model_.gdn_k_heads > 0 ? local_model_.gdn_k_heads : k_gdn_k_heads;
        const int gdn_vh = local_model_.gdn_v_heads > 0 ? local_model_.gdn_v_heads : k_gdn_v_heads;
        const int gdn_hd =
            local_model_.gdn_head_dim > 0 ? local_model_.gdn_head_dim : k_gdn_head_dim;
        const int gdn_ck = local_model_.gdn_conv_k > 0 ? local_model_.gdn_conv_k : k_gdn_conv_k;
        const std::size_t qkv_dim =
            static_cast<std::size_t>(2 * gdn_kh * gdn_hd + gdn_vh * gdn_hd);
        const std::size_t conv_b = static_cast<std::size_t>(k_max_decode_m) *
                                   gdn_conv_layer_elems(local_model_) * sizeof(float);
        const std::size_t ver_conv_b =
            static_cast<std::size_t>(k_max_decode_m) * qkv_dim * sizeof(__nv_bfloat16);
        const std::size_t a_elem_off = gdn_ver_ba_a_offset(gdn_vh);
        const std::size_t ver_ba_b = 2 * a_elem_off * sizeof(__nv_bfloat16);
        const std::size_t qsa_snap_b = static_cast<std::size_t>(k_max_decode_m) * tail_b;
        const bool has_ple_stage = st.front && state_->has_ple;
        const std::size_t snap_copy_n = ng + nf + (has_ple_stage ? std::size_t{1} : std::size_t{0});

        ArenaPack b;
        std::vector<std::size_t> cs_off(ng), vc_off(ng), vb_off(ng), qs_off(nf);
        for (std::size_t i = 0; i < ng; ++i) {
            cs_off[i] = b.add("gdn_conv_snap", conv_b, k_align);
            vc_off[i] = b.add("gdn_ver_conv_out", ver_conv_b, k_align);
            vb_off[i] = b.add("gdn_ver_ba", ver_ba_b, k_align);
        }
        for (std::size_t i = 0; i < nf; ++i) {
            qs_off[i] = b.add("qsa_tail_snap", qsa_snap_b, k_align);
        }
        std::size_t ps_off = 0;
        if (has_ple_stage) {
            ps_off = b.add("ple_conv_snap",
                           static_cast<std::size_t>(k_max_decode_m) * ple_conv_state_bytes(model_),
                           k_align);
        }
        const std::size_t o_rec_ptrs =
            ng > 0 ? b.add("gdn_rec_ptrs", ng * sizeof(float*), k_align) : 0;
        const std::size_t o_vconv_ptrs =
            ng > 0 ? b.add("gdn_ver_conv_ptrs", ng * sizeof(const __nv_bfloat16*), k_align) : 0;
        const std::size_t o_va_ptrs =
            ng > 0 ? b.add("gdn_ver_a_ptrs", ng * sizeof(const __nv_bfloat16*), k_align) : 0;
        const std::size_t o_vb_ptrs =
            ng > 0 ? b.add("gdn_ver_b_ptrs", ng * sizeof(const __nv_bfloat16*), k_align) : 0;
        const std::size_t o_alog_ptrs =
            ng > 0 ? b.add("gdn_a_log_ptrs", ng * sizeof(const float*), k_align) : 0;
        const std::size_t o_dt_ptrs =
            ng > 0 ? b.add("gdn_dt_bias_ptrs", ng * sizeof(const float*), k_align) : 0;
        const std::size_t o_ba_strides =
            ng > 0 ? b.add("gdn_ba_strides", ng * sizeof(int32_t), k_align) : 0;
        const std::size_t o_descs =
            snap_copy_n > 0
                ? b.add("snap_copy_descs", snap_copy_n * sizeof(kernels_q4::SnapCopyDesc), k_align)
                : 0;
        st.snap_arena.resize(b.finish());

        for (std::size_t i = 0; i < ng; ++i) {
            const auto g = static_cast<std::size_t>(gdn_index(st.gdn_layers[i], iv));
            st.gdn_conv_snap[g] = reinterpret_cast<float*>(st.snap_arena.at(cs_off[i]));
            st.gdn_ver_conv_out[g] = reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(vc_off[i]));
            st.gdn_ver_ba[g] = reinterpret_cast<__nv_bfloat16*>(st.snap_arena.at(vb_off[i]));
        }
        for (std::size_t i = 0; i < nf; ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            st.qsa_k_tail_snap[f] = reinterpret_cast<float*>(st.snap_arena.at(qs_off[i]));
        }
        if (has_ple_stage) {
            st.ple_conv_snap = reinterpret_cast<float*>(st.snap_arena.at(ps_off));
        }

        const Stream s = st.stream.get();
        std::vector<float*> h_rec_ptrs;
        std::vector<const __nv_bfloat16*> h_conv_ptrs;
        std::vector<const __nv_bfloat16*> h_a_ptrs;
        std::vector<const __nv_bfloat16*> h_b_ptrs;
        std::vector<const float*> h_alog_ptrs;
        std::vector<const float*> h_dt_ptrs;
        std::vector<int32_t> h_ba_strides;
        if (ng > 0) {
            const StageWeights& sw = weights_->stages[static_cast<std::size_t>(st.stage_idx)];
            const LayerWeights& lw0 = sw.layers[static_cast<std::size_t>(st.gdn_layers[0])];
            const bool a_is_neg_exp = lw0.gdn.a_is_neg_exp;
            const kernels::gdn::HeadMap head_map = lw0.gdn.head_map;

            h_rec_ptrs.resize(ng);
            h_conv_ptrs.resize(ng);
            h_a_ptrs.resize(ng);
            h_b_ptrs.resize(ng);
            h_alog_ptrs.resize(ng);
            h_dt_ptrs.resize(ng);
            h_ba_strides.resize(ng);
            for (std::size_t i = 0; i < ng; ++i) {
                const int il = st.gdn_layers[i];
                const LayerWeights& lw = sw.layers[static_cast<std::size_t>(il)];
                SEPPIA_CHECK(lw.gdn.a_is_neg_exp == a_is_neg_exp && lw.gdn.head_map == head_map,
                             "qwen4: non-uniform GDN layer layout across stage");
                const bool layer_merged_ba = (lw.gdn.ba.data != nullptr);
                const auto g = static_cast<std::size_t>(gdn_index(il, iv));
                const __nv_bfloat16* const ba_base = st.gdn_ver_ba[g];
                h_rec_ptrs[i] = st.gdn_rec[g];
                h_conv_ptrs[i] = st.gdn_ver_conv_out[g];
                h_b_ptrs[i] = ba_base;
                h_a_ptrs[i] = layer_merged_ba ? (ba_base + gdn_vh) : (ba_base + a_elem_off);
                h_alog_ptrs[i] = lw.gdn.a_log;
                h_dt_ptrs[i] = lw.gdn.dt_bias;
                h_ba_strides[i] = layer_merged_ba ? (2 * gdn_vh) : gdn_vh;
            }

            auto* d_rec_ptrs = reinterpret_cast<float**>(st.snap_arena.at(o_rec_ptrs));
            auto* d_conv_ptrs =
                reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_vconv_ptrs));
            auto* d_a_ptrs = reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_va_ptrs));
            auto* d_b_ptrs = reinterpret_cast<const __nv_bfloat16**>(st.snap_arena.at(o_vb_ptrs));
            auto* d_alog_ptrs = reinterpret_cast<const float**>(st.snap_arena.at(o_alog_ptrs));
            auto* d_dt_ptrs = reinterpret_cast<const float**>(st.snap_arena.at(o_dt_ptrs));
            auto* d_ba_strides = reinterpret_cast<int32_t*>(st.snap_arena.at(o_ba_strides));

            CUDA_CHECK(cudaMemcpyAsync(d_rec_ptrs, h_rec_ptrs.data(), ng * sizeof(float*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_conv_ptrs, h_conv_ptrs.data(),
                                       ng * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(d_a_ptrs, h_a_ptrs.data(), ng * sizeof(const __nv_bfloat16*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_b_ptrs, h_b_ptrs.data(), ng * sizeof(const __nv_bfloat16*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_alog_ptrs, h_alog_ptrs.data(), ng * sizeof(const float*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_dt_ptrs, h_dt_ptrs.data(), ng * sizeof(const float*),
                                       cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_ba_strides, h_ba_strides.data(), ng * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));

            st.gdn_replay_params = kernels::gdn::ReplayCommitParams{
                .shape =
                    kernels::gdn::Shape{
                        .k_heads = gdn_kh,
                        .v_heads = gdn_vh,
                        .head_dim = gdn_hd,
                        .conv_k = gdn_ck,
                        .rms_eps = model_.rms_norm_eps,
                        .head_map = head_map,
                    },
                .num_layers = static_cast<int>(ng),
                .ba_stride = gdn_vh,
                .a_is_neg_exp = a_is_neg_exp,
                .states_dev = d_rec_ptrs,
                .conv_out_dev = d_conv_ptrs,
                .a_dev = d_a_ptrs,
                .b_dev = d_b_ptrs,
                .a_log_dev = d_alog_ptrs,
                .dt_bias_dev = d_dt_ptrs,
                .ba_stride_dev = d_ba_strides,
            };
        }

        std::vector<kernels_q4::SnapCopyDesc> h_descs;
        h_descs.reserve(snap_copy_n);
        const auto conv_elems = static_cast<uint32_t>(gdn_conv_layer_elems(local_model_));
        for (const int layer : st.gdn_layers) {
            const auto g = static_cast<std::size_t>(gdn_index(layer, iv));
            h_descs.push_back(
                kernels_q4::SnapCopyDesc{st.gdn_conv_snap[g], st.gdn_conv[g], conv_elems});
        }
        const auto qsa_tail_elems = static_cast<uint32_t>(
            static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd));
        for (const int layer : st.full_layers) {
            const auto f = static_cast<std::size_t>(full_attn_index(layer, iv));
            h_descs.push_back(
                kernels_q4::SnapCopyDesc{st.qsa_k_tail_snap[f], st.qsa_k_tail[f], qsa_tail_elems});
        }
        if (has_ple_stage) {
            const auto ple_elems = static_cast<uint32_t>(ple_conv_state_elems(model_));
            h_descs.push_back(kernels_q4::SnapCopyDesc{st.ple_conv_snap, st.ple_conv, ple_elems});
        }
        if (!h_descs.empty()) {
            st.d_snap_copy_descs =
                reinterpret_cast<kernels_q4::SnapCopyDesc*>(st.snap_arena.at(o_descs));
            st.snap_copy_count = static_cast<int>(h_descs.size());
            CUDA_CHECK(cudaMemcpyAsync(st.d_snap_copy_descs, h_descs.data(),
                                       h_descs.size() * sizeof(kernels_q4::SnapCopyDesc),
                                       cudaMemcpyHostToDevice, s));
        }
        if (ng > 0 || !h_descs.empty()) cuda::sync_setup(s);
    }

    {
        ArenaPack b;
        const std::size_t o_gdn = b.add("ckpt_gdn", st.gdn_arena.capacity_bytes(), k_align);
        const std::size_t o_ple =
            (st.front && state_->has_ple)
                ? b.add("ckpt_ple", st.ple_state_arena.capacity_bytes(), k_align)
                : 0;
        const std::size_t o_qsa = b.add("ckpt_qsa_tail", nf * tail_b, k_align);
        const std::size_t o_log =
            st.head ? b.add("ckpt_logits",
                            static_cast<std::size_t>(model_.vocab_size) * sizeof(float), k_align)
                    : 0;
        const std::size_t o_meta =
            st.head ? b.add("ckpt_meta", sizeof(CheckpointMeta), k_align) : 0;
        std::vector<std::size_t> cks_off, cvs_off, ckw_off, cvw_off;
        if (sealed) {
            cks_off.resize(nf);
            cvs_off.resize(nf);
            ckw_off.resize(nf);
            cvw_off.resize(nf);
            for (std::size_t i = 0; i < nf; ++i) {
                cks_off[i] = b.add("ckpt_ksink", sb, k_align);
                cvs_off[i] = b.add("ckpt_vsink", sb, k_align);
                ckw_off[i] = b.add("ckpt_kwin", wb, k_align);
                cvw_off[i] = b.add("ckpt_vwin", wb, k_align);
            }
        }
        const std::size_t pl = b.finish();
        st.checkpoint_arena.resize(pl);
        st.ckpt_gdn = st.checkpoint_arena.at(o_gdn);
        st.ckpt_ple = (st.front && state_->has_ple) ? st.checkpoint_arena.at(o_ple) : nullptr;
        st.ckpt_qsa_tail = st.checkpoint_arena.at(o_qsa);
        if (st.head) {
            state_->ckpt_logits = reinterpret_cast<float*>(st.checkpoint_arena.at(o_log));
            state_->ckpt_meta = reinterpret_cast<CheckpointMeta*>(st.checkpoint_arena.at(o_meta));
        }
        if (sealed) {
            const auto num_full = static_cast<std::size_t>(state_->num_full);
            st.ckpt_k_sink.assign(num_full, nullptr);
            st.ckpt_v_sink.assign(num_full, nullptr);
            st.ckpt_k_win.assign(num_full, nullptr);
            st.ckpt_v_win.assign(num_full, nullptr);
            for (std::size_t i = 0; i < nf; ++i) {
                const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
                st.ckpt_k_sink[f] = st.checkpoint_arena.at(cks_off[i]);
                st.ckpt_v_sink[f] = st.checkpoint_arena.at(cvs_off[i]);
                st.ckpt_k_win[f] = st.checkpoint_arena.at(ckw_off[i]);
                st.ckpt_v_win[f] = st.checkpoint_arena.at(cvw_off[i]);
            }
        } else {
            st.ckpt_k_sink.clear();
            st.ckpt_v_sink.clear();
            st.ckpt_k_win.clear();
            st.ckpt_v_win.clear();
        }
        st.ckpt_bytes = pl;
    }

    {
        const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
        const int hc_dim = hc_count * model_.hidden;
        const kernels::head::WorkspaceBytes hwb = kernels::head::workspace_bytes(k_max_decode_m);
        const kernels::moe::Shape loc_mshape = kernels::moe::Shape::from(local_model_);
        kernels::moe::WorkspaceBytes mwb = kernels::moe::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, 0, loc_mshape);
        if (st.head && is_tp()) {
            const kernels::moe::WorkspaceBytes full_mwb = kernels::moe::workspace_bytes(
                cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, 0,
                kernels::moe::Shape::from(model_));
            mwb.scratch_bytes = std::max(mwb.scratch_bytes, full_mwb.scratch_bytes);
            mwb.counter_bytes = std::max(mwb.counter_bytes, full_mwb.counter_bytes);
        }
        const kernels::dense::WorkspaceBytes rwb = kernels::dense::workspace_bytes(
            cfg_.facts, cfg_.profile.precision.paths, k_max_decode_m, loc_mshape.experts);
        const std::size_t taps_b =
            (st.head && num_taps_ > 0)
                ? static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(num_taps_) *
                      static_cast<std::size_t>(model_.hidden) * sizeof(uint16_t)
                : 0;

        ArenaPack b;
        const std::size_t o_tok =
            st.front ? b.add("tok", k_max_decode_m * sizeof(int32_t), k_align) : 0;
        const std::size_t o_pos = b.add("pos", 2 * sizeof(int64_t), k_align);
        const std::size_t o_emb =
            st.front ? b.add("emb_stage",
                             static_cast<std::size_t>(k_max_decode_m) * model_.hidden * 2, k_align)
                     : 0;
        const std::size_t o_hc =
            b.add("hc_mid", static_cast<std::size_t>(k_max_decode_m) * hc_dim * 2, k_align);
        const std::size_t o_log =
            st.head ? b.add("logits",
                            static_cast<std::size_t>(k_max_decode_m) * model_.vocab_size * 4,
                            k_align)
                    : 0;
        const std::size_t o_arg =
            st.head ? b.add("argmax", k_max_decode_m * sizeof(int32_t), k_align) : 0;
        const std::size_t o_acc =
            st.head ? b.add("accept", sizeof(kernels::head::AcceptResult), k_align) : 0;
        const std::size_t o_hws = st.head ? b.add("head_ws", hwb.scratch_bytes, k_align) : 0;
        const std::size_t o_hct = st.head ? b.add("head_cnt", hwb.counter_bytes, k_align) : 0;
        const std::size_t o_vp =
            (st.head && spec_enabled)
                ? b.add("v_probs",
                        kernels::head::verify_probs_bytes(k_max_decode_m, model_.vocab_size),
                        k_align)
                : 0;
        const std::size_t o_vr =
            (st.head && spec_enabled)
                ? b.add("v_resid", kernels::head::verify_resid_bytes(model_.vocab_size), k_align)
                : 0;
        const std::size_t o_ptok =
            st.head ? b.add("prop_tok", k_max_decode_m * sizeof(int32_t), k_align) : 0;
        const std::size_t o_pstate =
            st.head ? b.add("pen_state",
                            static_cast<std::size_t>(model_.vocab_size) * sizeof(uint32_t), k_align)
                    : 0;
        const std::size_t o_ptok_buf =
            st.head
                ? b.add("pen_tok", static_cast<std::size_t>(State::k_penalty_chunk) * sizeof(int32_t),
                        k_align)
                : 0;
        const std::size_t o_taps = taps_b > 0 ? b.add("taps", taps_b, k_align) : 0;
        const std::size_t o_mws =
            mwb.scratch_bytes > 0 ? b.add("moe_ws", mwb.scratch_bytes, k_align) : 0;
        const std::size_t o_mct =
            mwb.counter_bytes > 0 ? b.add("moe_cnt", mwb.counter_bytes, k_align) : 0;
        const std::size_t o_rws =
            rwb.scratch_bytes > 0 ? b.add("rtr_ws", rwb.scratch_bytes, k_align) : 0;
        const std::size_t o_rct =
            rwb.counter_bytes > 0 ? b.add("rtr_cnt", rwb.counter_bytes, k_align) : 0;
        constexpr std::size_t k_hc_split_partial_bytes =
            std::size_t{17} * 4 * 16 * k_max_decode_m * sizeof(float);
        constexpr std::size_t k_hc_split_done_bytes = std::size_t{32} * sizeof(uint32_t);
        constexpr std::size_t k_qsa_union_scratch_bytes = std::size_t{32} << 10;
        const std::size_t o_hcp = b.add("hc_sp", k_hc_split_partial_bytes, k_align);
        const std::size_t o_hcd = b.add("hc_sd", k_hc_split_done_bytes, k_align);
        const std::size_t o_qsa_u = b.add("qsa_union", k_qsa_union_scratch_bytes, k_align);

        st.fixed_io_arena.resize(b.finish());
        if (st.front) {
            st.dev_tokens = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_tok));
            st.dev_embed_stage = reinterpret_cast<__nv_bfloat16*>(st.fixed_io_arena.at(o_emb));
        }
        st.dev_pos = reinterpret_cast<int64_t*>(st.fixed_io_arena.at(o_pos));
        st.dev_hc_mid = reinterpret_cast<__nv_bfloat16*>(st.fixed_io_arena.at(o_hc));
        st.moe_scratch = mwb.scratch_bytes > 0 ? st.fixed_io_arena.at(o_mws) : nullptr;
        st.moe_scratch_bytes = mwb.scratch_bytes;
        st.moe_counters = mwb.counter_bytes > 0
                              ? reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_mct))
                              : nullptr;
        st.moe_counter_bytes = mwb.counter_bytes;
        if (st.moe_counters != nullptr && st.moe_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.moe_counters, 0, st.moe_counter_bytes, st.stream.get()));
        }
        st.router_scratch = rwb.scratch_bytes > 0 ? st.fixed_io_arena.at(o_rws) : nullptr;
        st.router_scratch_bytes = rwb.scratch_bytes;
        st.router_counters = rwb.counter_bytes > 0
                                 ? reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_rct))
                                 : nullptr;
        st.router_counter_bytes = rwb.counter_bytes;
        st.hc_split_partial = reinterpret_cast<float*>(st.fixed_io_arena.at(o_hcp));
        st.hc_split_done = reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_hcd));
        st.hc_split_done_bytes = k_hc_split_done_bytes;
        st.qsa_union_scratch = st.fixed_io_arena.at(o_qsa_u);
        st.qsa_union_scratch_bytes = k_qsa_union_scratch_bytes;
        if (st.head) {
            state_->dev_hc_mid = st.dev_hc_mid;
            state_->dev_logits = reinterpret_cast<float*>(st.fixed_io_arena.at(o_log));
            state_->dev_argmax = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_arg));
            state_->dev_accept =
                reinterpret_cast<kernels::head::AcceptResult*>(st.fixed_io_arena.at(o_acc));
            state_->head_scratch = st.fixed_io_arena.at(o_hws);
            state_->head_scratch_bytes = hwb.scratch_bytes;
            state_->head_counters = reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_hct));
            state_->head_counter_bytes = hwb.counter_bytes;
            state_->verify_probs =
                spec_enabled ? reinterpret_cast<float*>(st.fixed_io_arena.at(o_vp)) : nullptr;
            state_->verify_resid =
                spec_enabled ? reinterpret_cast<float*>(st.fixed_io_arena.at(o_vr)) : nullptr;
            state_->dev_prop_tokens = reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_ptok));
            state_->dev_penalty_state = reinterpret_cast<uint32_t*>(st.fixed_io_arena.at(o_pstate));
            state_->dev_penalty_tokens =
                reinterpret_cast<int32_t*>(st.fixed_io_arena.at(o_ptok_buf));
            state_->dev_taps =
                taps_b > 0 ? reinterpret_cast<uint16_t*>(st.fixed_io_arena.at(o_taps)) : nullptr;
        }
    }
}

void Qwen4Runtime::allocate_state(int ctx_tokens) {
    SEPPIA_CHECK(ctx_tokens >= 16, "qwen4: ctx_tokens must be >= 16");
    state_->max_ctx = ctx_tokens;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    state_->max_qsa_blocks = math::ceil_div(ctx_tokens, ratio);

    for (StageState& st : state_->stages) allocate_stage_state(st, ctx_tokens);

    {
        const cuda::ScopedDevice guard(state_->head().spec.device);
        constexpr std::size_t k_io_pinned_bytes = 8192;
        constexpr std::size_t k_input_ring_off = 1024;
        constexpr std::size_t k_penalty_off = 4096;
        static_assert(k_input_ring_off +
                          static_cast<std::size_t>(k_input_stage_slots) * sizeof(InputStageSlot) <=
                      k_penalty_off);
        static_assert(k_penalty_off +
                          static_cast<std::size_t>(State::k_penalty_chunk) * sizeof(int32_t) <=
                      k_io_pinned_bytes);
        auto pinned = cuda::try_pin(k_io_pinned_bytes);
        state_->io_pinned =
            pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(k_io_pinned_bytes);
        std::byte* p = state_->io_pinned.data();
        state_->host_out_token_pinned = reinterpret_cast<int32_t*>(p + 128);
        state_->host_accept_pinned = reinterpret_cast<kernels::head::AcceptResult*>(p + 192);
        state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + 256);
        state_->host_draft_tokens_pinned = reinterpret_cast<int32_t*>(p + 320);
        state_->host_ckpt_meta_pinned = reinterpret_cast<CheckpointMeta*>(p + 512);
        state_->host_input_ring_pinned = reinterpret_cast<InputStageSlot*>(p + k_input_ring_off);
        state_->input_ring_slot = 0;
        state_->host_penalty_tokens_pinned = reinterpret_cast<int32_t*>(p + k_penalty_off);
        state_->ckpt_meta_h2d_done = cuda::Event::create();
        state_->ckpt_meta_h2d_pending = false;
    }

    if (state_->has_ple) {
        state_->ple_row_bytes = weights_->ple_table.row_bytes();
        const int n_heads = weights_->ple_table.params().n_heads;
        const int chunk_cap =
            std::max(k_max_decode_m, std::min(cfg_.profile.prefill_chunk_tokens, 2048));
        const std::size_t per_tok_bytes =
            static_cast<std::size_t>(n_heads) * state_->ple_row_bytes;
        const std::size_t want_bytes =
            std::min(k_max_ple_ring_bytes, static_cast<std::size_t>(chunk_cap) * per_tok_bytes);
        const std::size_t stage_bytes = math::align_up(
            std::max(want_bytes, static_cast<std::size_t>(k_max_decode_m) * per_tok_bytes),
            k_align);
        state_->ple_max_stage_tokens = static_cast<int>(stage_bytes / per_tok_bytes);
        {
            const cuda::ScopedDevice guard(state_->front().spec.device);
            for (int s = 0; s < 2; ++s) {
                auto pinned = cuda::try_pin(stage_bytes);
                state_->ple_host_ring[static_cast<std::size_t>(s)] =
                    pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(stage_bytes);
            }
        }
        for (StageState& st : state_->stages) {
            if (!st.front) continue;
            const cuda::ScopedDevice guard(st.spec.device);
            st.ple_copy_stream = cuda::OwnedStream::create(false);
            st.ple_ready_event = cuda::Event::create();
            st.ple_consumed_event = cuda::Event::create();
            st.ple_host_done[0] = cuda::Event::create();
            st.ple_host_done[1] = cuda::Event::create();
            st.ple_host_in_flight = {false, false};
            st.ple_dev_in_use = false;
            st.ple_dev_raw = cuda::DeviceBuffer(stage_bytes);
        }
    }
}

void Qwen4Runtime::allocate_stage_scratch(StageState& st) {
    const cuda::ScopedDevice guard(st.spec.device);
    std::size_t decode_bytes = 0;
    for (std::size_t i = 0; i < segments_.size(); ++i) {
        if (!is_tp() && segments_[i].stage != st.stage_idx) continue;
        nn::Ctx m = nn::Ctx::measure();
        emit_decode_segment(m, st, segments_[i], k_max_decode_m, false, true, 0);
        decode_bytes = std::max(decode_bytes, m.total_bytes());
    }
    st.decode_scratch.resize(std::max(decode_bytes, std::size_t{4096}));

    const int chunk_cap = prefill_chunk_cap();
    const int hc_count = model_.hc_count > 0 ? model_.hc_count : k_hc_count;
    const int hc_dim = hc_count * model_.hidden;

    nn::Ctx mp = nn::Ctx::measure();
    auto hc_state = mp.alloc<__nv_bfloat16>(chunk_cap, hc_dim);
    auto hc_norm = mp.alloc<__nv_bfloat16>(chunk_cap, hc_dim);
    if (st.head && num_taps_ > 0) (void)mp.alloc<uint16_t>(chunk_cap, num_taps_ * model_.hidden);
    (void)mp.alloc<int32_t>(chunk_cap, 3);
    if (st.front) {
        auto sc = mp.scope();
        if (!weights_->embed_on_host) (void)mp.alloc<int32_t>(chunk_cap, 1);
        (void)mp.alloc<__nv_bfloat16>(chunk_cap, model_.hidden);
    }
    bool hc_norm_valid = false;
    bool hc_q8_valid = false;
    for (int il = st.spec.layer_begin; il < st.spec.layer_end; ++il) {
        run_layer(mp, st, il, hc_state, hc_norm, hc_norm_valid, hc_q8_valid,
                  next_layer_norm_w(st, il, st.spec.layer_end, false), false, 0, nullptr, nullptr,
                  true, false, false, nullptr);
    }
    if (st.head) {
        if (tap_slot_[static_cast<std::size_t>(model_.num_layers - 1)] >= 0) {
            bool dummy_q8 = false;
            (void)run_hc_mix(mp, weights_->hc_head, hc_state, {}, nullptr, false, false, nullptr,
                             0, -1, dummy_q8);
        }
        auto last_hc = mp.alloc<__nv_bfloat16>(1, hc_dim);
        bool dummy_q8 = false;
        auto final_h = run_hc_mix(mp, weights_->hc_head, last_hc, {}, nullptr, false, false,
                                  nullptr, 0, -1, dummy_q8);
        make_lm_head().forward(mp, final_h, {nullptr, 1, model_.vocab_size});
    }
    st.prefill_scratch.resize(std::max(mp.total_bytes(), std::size_t{4096}));
}

void Qwen4Runtime::allocate_scratch() {
    for (StageState& st : state_->stages) allocate_stage_scratch(st);
}

void Qwen4Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    clear_graphs();
    allocate_state(fitted_ctx_tokens);
    allocate_scratch();
    {
        const cuda::ScopedDevice guard(state_->head().spec.device);
        resize_mtp_drafter_ctx(drafter_, fitted_ctx_tokens);
    }
    reset_state();
    perf::state().decode_graph.hit(graphs_enabled_, "disabled by config", false);
    if (drafter_ != nullptr) {
        perf::state().spec_graph.hit(graphs_enabled_, "disabled by config", false);
    }
}

void Qwen4Runtime::reset_state() {
    if (ar_ && !ar_.poll().ok()) {
        for (StageState& st : state_->stages) {
            const cuda::ScopedDevice guard(st.spec.device);
            if (st.aux_stream) cuda::drain_teardown(st.aux_stream.get());
            cuda::drain_teardown(st.stream.get());
        }
        ar_.recover();
    }
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        if (st.gdn_arena) {
            CUDA_CHECK(cudaMemsetAsync(st.gdn_arena.data(), 0, st.gdn_arena.capacity_bytes(), s));
        }
        if (st.front && st.ple_state_arena) {
            CUDA_CHECK(cudaMemsetAsync(st.ple_state_arena.data(), 0,
                                       st.ple_state_arena.capacity_bytes(), s));
        }
        if (st.qsa_arena) {
            CUDA_CHECK(cudaMemsetAsync(st.qsa_arena.data(), 0, st.qsa_arena.capacity_bytes(), s));
        }
        if (st.head && state_->head_counters && state_->head_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(state_->head_counters, 0, state_->head_counter_bytes, s));
        }
        if (st.moe_counters && st.moe_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.moe_counters, 0, st.moe_counter_bytes, s));
        }
        if (st.router_counters && st.router_counter_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.router_counters, 0, st.router_counter_bytes, s));
        }
        if (st.hc_split_done && st.hc_split_done_bytes > 0) {
            CUDA_CHECK(cudaMemsetAsync(st.hc_split_done, 0, st.hc_split_done_bytes, s));
        }
        if (st.head && state_->ckpt_meta != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(state_->ckpt_meta, 0, sizeof(CheckpointMeta), s));
        }
    }
    state_->token_history.clear();
    state_->cur_pos = 0;
    state_->sealed_blocks = kv::k_seal_sink_tokens / kv::k_seal_block_tokens;
    state_->rope_pos_delta = 0;
    state_->ckpt_meta_dirty = false;
}

std::size_t Qwen4Runtime::full_rows_bytes(int tokens) const noexcept {
    if (tokens <= 0) return 0;
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t qsa_pool = static_cast<std::size_t>(state_->num_full) *
                                 static_cast<std::size_t>(math::ceil_div(tokens, ratio)) *
                                 static_cast<std::size_t>(idx_hd);
    return kv::total_bytes(state_->kv_fmt, tokens, model_) +
           qsa_pool * static_cast<std::size_t>(is_tp() ? 2 : 1);
}

void Qwen4Runtime::save_device_checkpoint() {
    const int iv = full_interval(model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    const bool sealed = kv::is_sealed(state_->kv_fmt);
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        if (st.gdn_arena) {
            CUDA_CHECK(cudaMemcpyAsync(st.ckpt_gdn, st.gdn_arena.data(),
                                       st.gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                       s));
        }
        if (st.front && state_->has_ple && st.ple_state_arena) {
            CUDA_CHECK(cudaMemcpyAsync(st.ckpt_ple, st.ple_state_arena.data(),
                                       st.ple_state_arena.capacity_bytes(),
                                       cudaMemcpyDeviceToDevice, s));
        }
        for (std::size_t i = 0; i < st.full_layers.size(); ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(st.ckpt_qsa_tail) + i * tail_b,
                                       st.qsa_k_tail[f], tail_b, cudaMemcpyDeviceToDevice, s));
            if (sealed) {
                CUDA_CHECK(cudaMemcpyAsync(st.ckpt_k_sink[f], st.kv_k_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(st.ckpt_v_sink[f], st.kv_v_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(st.ckpt_k_win[f], st.kv_k_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(st.ckpt_v_win[f], st.kv_v_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
        if (st.head) {
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_logits, state_->dev_logits,
                                       static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                                       cudaMemcpyDeviceToDevice, s));
            CheckpointMeta meta{};
            meta.rope_pos_delta = state_->rope_pos_delta;
            meta.pos = state_->cur_pos;
            const int hist_len = static_cast<int>(state_->token_history.size());
            const int keep = std::min(hist_len, k_max_ple_ngram);
            meta.tail_len = keep;
            for (int k = 0; k < keep; ++k) {
                meta.tail_tokens[k] =
                    state_->token_history[static_cast<std::size_t>(hist_len - keep + k)];
            }
            if (state_->ckpt_meta_h2d_pending) {
                state_->ckpt_meta_h2d_done.sync();
                state_->ckpt_meta_h2d_pending = false;
            }
            *state_->host_ckpt_meta_pinned = meta;
            CUDA_CHECK(cudaMemcpyAsync(state_->ckpt_meta, state_->host_ckpt_meta_pinned,
                                       sizeof(CheckpointMeta), cudaMemcpyHostToDevice, s));
            state_->ckpt_meta_h2d_done.record(s);
            state_->ckpt_meta_h2d_pending = true;
        }
    }
    state_->ckpt_token_history = state_->token_history;
    state_->ckpt_pos = state_->cur_pos;
    state_->ckpt_rope_pos_delta = state_->rope_pos_delta;
    state_->ckpt_meta_dirty = false;
}

void Qwen4Runtime::restore_device_checkpoint() {
    const int iv = full_interval(model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t tail_b =
        static_cast<std::size_t>(ratio) * static_cast<std::size_t>(idx_hd) * sizeof(float);
    const bool sealed = kv::is_sealed(state_->kv_fmt);
    for (StageState& st : state_->stages) {
        const cuda::ScopedDevice guard(st.spec.device);
        const Stream s = st.stream.get();
        if (st.gdn_arena) {
            CUDA_CHECK(cudaMemcpyAsync(st.gdn_arena.data(), st.ckpt_gdn,
                                       st.gdn_arena.capacity_bytes(), cudaMemcpyDeviceToDevice,
                                       s));
        }
        if (st.front && state_->has_ple && st.ple_state_arena) {
            CUDA_CHECK(cudaMemcpyAsync(st.ple_state_arena.data(), st.ckpt_ple,
                                       st.ple_state_arena.capacity_bytes(),
                                       cudaMemcpyDeviceToDevice, s));
        }
        for (std::size_t i = 0; i < st.full_layers.size(); ++i) {
            const auto f = static_cast<std::size_t>(full_attn_index(st.full_layers[i], iv));
            CUDA_CHECK(cudaMemcpyAsync(st.qsa_k_tail[f],
                                       static_cast<const std::byte*>(st.ckpt_qsa_tail) +
                                           i * tail_b,
                                       tail_b, cudaMemcpyDeviceToDevice, s));
            if (sealed) {
                CUDA_CHECK(cudaMemcpyAsync(st.kv_k_sink[f], st.ckpt_k_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(st.kv_v_sink[f], st.ckpt_v_sink[f], st.kv_sink_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(st.kv_k_win[f], st.ckpt_k_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(st.kv_v_win[f], st.ckpt_v_win[f], st.kv_win_bytes,
                                           cudaMemcpyDeviceToDevice, s));
            }
        }
    }
    if (state_->ckpt_meta_dirty && state_->ckpt_meta != nullptr) {
        const StageState& head = state_->head();
        const cuda::ScopedDevice guard(head.spec.device);
        const Stream hs = head.stream.get();
        CUDA_CHECK(cudaMemcpyAsync(state_->host_ckpt_meta_pinned, state_->ckpt_meta,
                                   sizeof(CheckpointMeta), cudaMemcpyDeviceToHost, hs));
        cuda::sync_download(hs);
        state_->ckpt_meta_h2d_pending = false;
        const CheckpointMeta meta = *state_->host_ckpt_meta_pinned;
        const int pos = std::clamp(meta.pos, 0, state_->max_ctx);
        const int tail = std::clamp(meta.tail_len, 0, std::min(pos, k_max_ple_ngram));
        state_->ckpt_token_history.assign(static_cast<std::size_t>(pos), 0);
        for (int k = 0; k < tail; ++k) {
            state_->ckpt_token_history[static_cast<std::size_t>(pos - tail + k)] =
                meta.tail_tokens[k];
        }
        state_->ckpt_pos = pos;
        state_->ckpt_rope_pos_delta = meta.rope_pos_delta;
        state_->ckpt_meta_dirty = false;
    }
    state_->token_history = state_->ckpt_token_history;
    state_->cur_pos = state_->ckpt_pos;
    state_->sealed_blocks = sealed_blocks_at(state_->cur_pos);
    state_->rope_pos_delta = state_->ckpt_rope_pos_delta;
}

std::vector<ConstDeviceSpan> Qwen4Runtime::park_read_spans(int tokens) const {
    std::vector<ConstDeviceSpan> out;
    const int iv = full_interval(model_);
    const kv::Format fmt = state_->kv_fmt;
    const std::size_t kb = kv::k_bytes(fmt, tokens, local_model_);
    const std::size_t vb = kv::v_bytes(fmt, tokens, local_model_);
    const std::size_t ab = kv::aux_bytes(fmt, tokens, local_model_);
    const int ratio =
        model_.indexer_compress_ratio > 0 ? model_.indexer_compress_ratio : k_idx_compress;
    const int idx_hd = model_.indexer_head_dim > 0 ? model_.indexer_head_dim : k_idx_head_dim;
    const std::size_t pb =
        static_cast<std::size_t>(math::ceil_div(tokens, ratio)) * static_cast<std::size_t>(idx_hd);

    for (const StageState& st : state_->stages) {
        if (st.checkpoint_arena) {
            out.push_back(ConstDeviceSpan{st.checkpoint_arena.data(), st.ckpt_bytes, 0, 1});
        }
        for (const int layer : st.full_layers) {
            const auto f = static_cast<std::size_t>(full_attn_index(layer, iv));
            out.push_back(ConstDeviceSpan{st.kv_k[f], kb, 0, 1});
            out.push_back(ConstDeviceSpan{st.kv_v[f], vb, 0, 1});
            if (ab > 0 && st.kv_aux[f]) {
                out.push_back(ConstDeviceSpan{st.kv_aux[f], ab, 0, 1});
            }
            out.push_back(ConstDeviceSpan{st.qsa_k_pool[f], pb, 0, 1});
        }
    }
    return out;
}

std::vector<DeviceSpan> Qwen4Runtime::park_write_spans(int tokens) {
    state_->ckpt_meta_dirty = true;
    const auto rd = park_read_spans(tokens);
    std::vector<DeviceSpan> out;
    out.reserve(rd.size());
    for (const auto& s : rd) {
        out.push_back(DeviceSpan{const_cast<void*>(s.ptr), s.row_bytes, s.stride_bytes, s.rows});
    }
    return out;
}

void Qwen4Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    SEPPIA_CHECK(logits_dev != nullptr &&
                     out_host.size() >= static_cast<std::size_t>(model_.vocab_size),
                 "qwen4::copy_logits_to_host: invalid buffer");
    const cuda::ScopedDevice guard(state_->head().spec.device);
    const Stream s = state_->head().stream.get();
    CUDA_CHECK(cudaMemcpyAsync(out_host.data(), logits_dev,
                               static_cast<std::size_t>(model_.vocab_size) * sizeof(float),
                               cudaMemcpyDeviceToHost, s));
    cuda::sync_download(s);
    check_allreduce();
}

}  // namespace seppia::models::qwen4
