#include "models/qwen4/mtp.h"
#include "models/qwen4/qwen4_internal.h"

#include "core/cuda/check.h"
#include "core/cuda/uploader.h"
#include "core/host/check.h"
#include "core/host/checkpoint.h"
#include "core/host/convert.h"
#include "core/host/math.h"
#include "kernels/dense/dense.h"
#include "models/common/host_stage.h"
#include "models/common/nvfp4_reorder.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace seppia::models::qwen4 {
namespace {

std::optional<weights::DenseFormat> storage_to_dense(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16:   return weights::DenseFormat::bf16;
        case weights::Storage::q4_0:   return weights::DenseFormat::q4_0;
        case weights::Storage::q5_0:   return weights::DenseFormat::q5_0;
        case weights::Storage::q8_0:   return weights::DenseFormat::q8_0;
        case weights::Storage::q4_k:   return weights::DenseFormat::q4_k;
        case weights::Storage::q5_k:   return weights::DenseFormat::q5_k;
        case weights::Storage::q6_k:   return weights::DenseFormat::q6_k;
        case weights::Storage::iq4_nl: return weights::DenseFormat::iq4_nl;
        case weights::Storage::iq4_xs: return weights::DenseFormat::iq4_xs;
        case weights::Storage::mxfp4:  return weights::DenseFormat::mxfp4;
        default:                       return std::nullopt;
    }
}

std::optional<weights::ExpertFormat> storage_to_expert(weights::Storage s) noexcept {
    switch (s) {
        case weights::Storage::bf16:   return weights::ExpertFormat::bf16;
        case weights::Storage::q4_0:   return weights::ExpertFormat::q4_0;
        case weights::Storage::q5_0:   return weights::ExpertFormat::q5_0;
        case weights::Storage::q8_0:   return weights::ExpertFormat::q8_0;
        case weights::Storage::q4_k:   return weights::ExpertFormat::q4_k;
        case weights::Storage::q5_k:   return weights::ExpertFormat::q5_k;
        case weights::Storage::q6_k:   return weights::ExpertFormat::q6_k;
        case weights::Storage::iq4_nl: return weights::ExpertFormat::iq4_nl;
        case weights::Storage::iq4_xs: return weights::ExpertFormat::iq4_xs;
        case weights::Storage::mxfp4:  return weights::ExpertFormat::mxfp4;
        default:                       return std::nullopt;
    }
}

bool is_float_storage(weights::Storage s) noexcept {
    return s == weights::Storage::bf16 || s == weights::Storage::f16 || s == weights::Storage::f32;
}

uint64_t fnv1a_bytes(uint64_t h, const void* data, std::size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

class Loader {
  public:
    Loader(const checkpoint::Bundle& bundle, cuda::Uploader& uploader, cuda::Heap& heap,
           Stream stream, weights::DenseFormat target_dense)
        : bundle_(bundle),
          uploader_(uploader),
          heap_(heap),
          stream_(stream),
          target_dense_(target_dense),
          is_gguf_(bundle.container() == weights::Container::gguf) {
        if (!is_gguf_) {
            if (bundle_.contains("model.language_model.embed_tokens.weight")) {
                hf_prefix_ = "model.language_model.";
            } else {
                hf_prefix_ = "model.";
            }
        }
    }

    bool is_gguf() const noexcept { return is_gguf_; }
    const std::string& hf_prefix() const noexcept { return hf_prefix_; }
    const checkpoint::Bundle& bundle() const noexcept { return bundle_; }

    ~Loader() noexcept {
        if (quant_stage_ || q8_stage_) cuda::drain_teardown(stream_);
    }

    void release_scratch() noexcept {
        quant_stage_.reset();
        q8_stage_.reset();
        q8_stage_used_ = 0;
        nvfp4_raw_.clear();
        nvfp4_raw_.shrink_to_fit();
    }

    void flush() {
        host_stage_.flush_to(pending_, uploader_, stream_);
        if (!pending_q8_.empty()) {
            const auto* base = static_cast<const std::byte*>(q8_stage_.data());
            for (const Q8SplitJob& j : pending_q8_) {
                kernels::dense::split_q8_0(base + j.src_off, j.num_blocks, j.dst_qs, j.dst_ds,
                                           stream_);
            }
            pending_q8_.clear();
            q8_stage_used_ = 0;
        }
    }

    void queue_slice(const checkpoint::TensorInfo& t, void* dst, std::size_t byte_off = 0,
                     std::size_t byte_len = 0) {
        const std::size_t n = byte_len == 0 ? (t.bytes - byte_off) : byte_len;
        SEPPIA_CHECK(byte_off <= t.bytes && n <= t.bytes - byte_off,
                     "qwen4 load: upload slice out of bounds");
        pending_.push_back(cuda::UploadSlice{
            t.mapped,
            t.file_offset + byte_off,
            n,
            dst,
            t.mapped ? nullptr : (t.data ? (t.data + byte_off) : nullptr),
        });
    }

    void* raw_upload(const checkpoint::TensorInfo& t) {
        void* d = heap_.alloc(t.bytes, 256);
        queue_slice(t, d);
        return d;
    }

    const float* upload_f32(std::span<const float> vals) {
        return host_stage_.upload_f32(vals, heap_, uploader_, stream_);
    }

    const __nv_bfloat16* upload_bf16_from_f32(std::span<const float> vals) {
        return host_stage_.upload_bf16_from_f32<__nv_bfloat16>(vals, heap_, uploader_, stream_);
    }

    const float* norm_f32(std::string_view name, std::size_t expect_numel, bool add_one_hf) {
        std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(expect_numel == 0 || vals.size() == expect_numel,
                     "qwen4 load: norm numel mismatch for " + std::string(name));
        if (add_one_hf && !is_gguf_) {
            for (float& v : vals) v += 1.0f;
        }
        return upload_f32(vals);
    }

    const __nv_bfloat16* bf16_matrix(std::string_view name, int rows, int cols) {
        const checkpoint::TensorInfo& t = bundle_.require(name);
        const std::size_t expect_elems = static_cast<std::size_t>(rows) * cols;
        if (t.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(t.bytes == expect_elems * sizeof(uint16_t),
                         "qwen4 load: bf16 matrix size mismatch for " + std::string(name));
            return static_cast<const __nv_bfloat16*>(raw_upload(t));
        }
        const std::vector<float> vals = bundle_.read_f32(name);
        SEPPIA_CHECK(vals.size() == expect_elems,
                     "qwen4 load: bf16 matrix numel mismatch for " + std::string(name));
        return upload_bf16_from_f32(vals);
    }

    weights::Dense dense(std::string_view name, int rows, int cols,
                         std::optional<weights::DenseFormat> force_fmt = std::nullopt) {
        const checkpoint::TensorInfo& t = bundle_.require(name);
        if (!is_float_storage(t.storage)) {
            const auto fmt = storage_to_dense(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "qwen4 load: unsupported quantized dense format for " + std::string(name));
            if (*fmt == weights::DenseFormat::q8_0) {
                const std::array<std::pair<const checkpoint::TensorInfo*, int>, 1> part{
                    std::pair{&t, rows}};
                if (const auto split = upload_q8_split(part, rows, cols, t.bytes)) {
                    return *split;
                }
            }
            void* d = raw_upload(t);
            return weights::Dense{d, nullptr, nullptr, nullptr, rows, cols, 0, *fmt};
        }

        const weights::DenseFormat req = force_fmt.value_or(target_dense_);
        const bool quantize =
            (req == weights::DenseFormat::fp8 || req == weights::DenseFormat::int8) && rows >= 32 &&
            (cols % 16) == 0;
        const std::size_t elems = static_cast<std::size_t>(rows) * cols;

        if (!quantize) {
            if (t.storage == weights::Storage::bf16) {
                SEPPIA_CHECK(t.bytes == elems * sizeof(uint16_t),
                             "qwen4 load: bf16 dense size mismatch for " + std::string(name));
                return weights::Dense{raw_upload(t), nullptr, nullptr, nullptr, rows, cols, 0,
                                      weights::DenseFormat::bf16};
            }
            const std::vector<float> vals = bundle_.read_f32(name);
            SEPPIA_CHECK(vals.size() == elems,
                         "qwen4 load: float dense numel mismatch for " + std::string(name));
            return weights::Dense{upload_bf16_from_f32(vals), nullptr, nullptr, nullptr, rows,
                                  cols, 0, weights::DenseFormat::bf16};
        }

        const std::size_t stage_bytes = elems * sizeof(uint16_t);
        auto upload_stage = [&](void* stage_ptr) {
            if (t.storage == weights::Storage::bf16) {
                const cuda::UploadSlice s{t.mapped, t.file_offset, t.bytes, stage_ptr,
                                          t.mapped ? nullptr : t.data};
                uploader_.upload(std::span<const cuda::UploadSlice>(&s, 1), stream_);
            } else {
                const std::vector<float> vals = bundle_.read_f32(name);
                SEPPIA_CHECK(vals.size() == elems,
                             "qwen4 load: quantize numel mismatch for " + std::string(name));
                host_stage_.upload_bf16_to(stage_ptr, vals, uploader_, stream_);
            }
        };

        void* q_dev = heap_.alloc(elems, 256);
        void* sc_dev = heap_.alloc(static_cast<std::size_t>(rows) * sizeof(float), 256);
        auto run_quant = [&](const void* stage_ptr) {
            if (req == weights::DenseFormat::int8) {
                kernels::dense::quantize_int8_rows(stage_ptr, rows, cols, q_dev,
                                                   static_cast<float*>(sc_dev), stream_);
            } else {
                kernels::dense::quantize_fp8_rows(stage_ptr, rows, cols, q_dev,
                                                  static_cast<float*>(sc_dev), stream_);
            }
        };

        if (stage_bytes <= k_quant_stage_retain_bytes) {
            if (quant_stage_.bytes() < stage_bytes) {
                if (quant_stage_) cuda::sync_setup(stream_);
                const std::size_t alloc_bytes = std::min(
                    k_quant_stage_retain_bytes, std::max(stage_bytes, std::size_t{32} << 20));
                quant_stage_ = cuda::DeviceBuffer(alloc_bytes);
            }
            upload_stage(quant_stage_.data());
            run_quant(quant_stage_.data());
        } else {
            cuda::DeviceBuffer temp_stage(stage_bytes);
            upload_stage(temp_stage.data());
            run_quant(temp_stage.data());
            cuda::sync_setup(stream_);
        }
        return weights::Dense{q_dev, sc_dev, nullptr, nullptr, rows, cols, 0, req};
    }

    std::optional<weights::Dense> upload_q8_split(
        std::span<const std::pair<const checkpoint::TensorInfo*, int>> parts, int total_rows,
        int cols, std::size_t total_bytes) {
        if (total_rows < 1 || (cols % 32) != 0) return std::nullopt;
        const std::size_t n_blk =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(cols / 32);
        if (total_bytes != n_blk * 34) return std::nullopt;
        for (const auto& [tp, rp] : parts) {
            if (tp == nullptr || (tp->mapped == nullptr && tp->data == nullptr) || rp < 0) {
                return std::nullopt;
            }
        }
        const std::size_t qs_bytes = static_cast<std::size_t>(total_rows) * cols;
        void* d = heap_.alloc(total_bytes, 256);
        auto* ds_dst = static_cast<uint8_t*>(d) + qs_bytes;
        const std::size_t aligned_need = math::align_up(total_bytes, std::size_t{256});

        if (aligned_need > k_q8_batch_bytes) {
            cuda::DeviceBuffer temp_stage(aligned_need);
            auto* dst_base = static_cast<std::byte*>(temp_stage.data());
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(parts.size());
            std::size_t part_off = 0;
            for (const auto& [tp, rp] : parts) {
                slices.push_back(cuda::UploadSlice{
                    tp->mapped,
                    tp->file_offset,
                    tp->bytes,
                    dst_base + part_off,
                    tp->mapped ? nullptr : tp->data,
                });
                part_off += tp->bytes;
            }
            uploader_.upload(slices, stream_);
            kernels::dense::split_q8_0(temp_stage.data(), n_blk, d, ds_dst, stream_);
            cuda::sync_setup(stream_);
            return weights::Dense{d, ds_dst, nullptr, nullptr, total_rows, cols, 0,
                                  weights::DenseFormat::q8_0};
        }

        if (!q8_stage_) {
            q8_stage_ = cuda::DeviceBuffer(k_q8_batch_bytes);
        } else if (q8_stage_used_ + aligned_need > q8_stage_.bytes()) {
            flush();
        }
        auto* dst_base = static_cast<std::byte*>(q8_stage_.data()) + q8_stage_used_;
        std::size_t part_off = 0;
        for (const auto& [tp, rp] : parts) {
            queue_slice(*tp, dst_base + part_off);
            part_off += tp->bytes;
        }
        pending_q8_.push_back(Q8SplitJob{q8_stage_used_, n_blk, d, ds_dst});
        q8_stage_used_ += aligned_need;
        return weights::Dense{d, ds_dst, nullptr, nullptr, total_rows, cols, 0,
                              weights::DenseFormat::q8_0};
    }

    weights::Dense dense_stacked_3(std::string_view n0, int r0, std::string_view n1, int r1,
                                   std::string_view n2, int r2, int cols) {
        const checkpoint::TensorInfo& t0 = bundle_.require(n0);
        const checkpoint::TensorInfo& t1 = bundle_.require(n1);
        const checkpoint::TensorInfo& t2 = bundle_.require(n2);
        if (is_float_storage(t0.storage) || t0.storage != t1.storage || t0.storage != t2.storage) {
            return {};
        }
        const auto fmt = storage_to_dense(t0.storage);
        if (!fmt.has_value()) return {};
        const int total_rows = r0 + r1 + r2;
        const std::size_t total_bytes = t0.bytes + t1.bytes + t2.bytes;
        if (*fmt == weights::DenseFormat::q8_0) {
            const std::array<std::pair<const checkpoint::TensorInfo*, int>, 3> parts{
                std::pair{&t0, r0}, std::pair{&t1, r1}, std::pair{&t2, r2}};
            if (const auto split = upload_q8_split(parts, total_rows, cols, total_bytes)) {
                return *split;
            }
        }
        auto* d = static_cast<std::byte*>(heap_.alloc(total_bytes, 256));
        queue_slice(t0, d);
        queue_slice(t1, d + t0.bytes);
        queue_slice(t2, d + t0.bytes + t1.bytes);
        return weights::Dense{d, nullptr, nullptr, nullptr, total_rows, cols, 0, *fmt};
    }

    weights::Expert experts_for_layer(int layer, int num_experts, int inter, int hidden,
                                      std::string_view hf_layer_prefix = {}) {
        weights::Expert ex{};
        ex.gate_up = weights::GateUpLayout::split;

        auto load_single_3d = [&](const checkpoint::TensorInfo& t, int rows_per_exp, int cols,
                                  bool is_gate_up, const void*& out_w, const void*& out_sc,
                                  const float*& out_fac, weights::ExpertFormat& out_fmt) {
            if (t.storage == weights::Storage::nvfp4_ggml) {
                const void* raw_ptr = model::read_cold_tensor(t, nvfp4_raw_, uploader_);
                std::vector<uint8_t> codes(static_cast<std::size_t>(num_experts) * rows_per_exp *
                                           (cols / 2));
                std::vector<uint8_t> scales(static_cast<std::size_t>(num_experts) * rows_per_exp *
                                            (cols / 16));
                if (is_gate_up) {
                    model::reorder_nvfp4_gate_up_experts(raw_ptr, num_experts, rows_per_exp / 2,
                                                         cols, codes.data(), scales.data());
                    ex.gate_up = weights::GateUpLayout::interleaved;
                } else {
                    model::reorder_nvfp4_down_experts(raw_ptr, num_experts, rows_per_exp, cols,
                                                      codes.data(), scales.data());
                }
                model::upload_pair(codes.data(), codes.size(), scales.data(), scales.size(), heap_,
                                   uploader_, stream_, out_w, out_sc);
                std::vector<float> gguf_sc;
                std::string sc_name = t.name;
                if (const std::size_t pos = sc_name.rfind(".weight"); pos != std::string::npos) {
                    sc_name.replace(pos, 7, ".scale");
                }
                if (bundle_.contains(sc_name)) gguf_sc = bundle_.read_f32(sc_name);
                std::vector<float> factors(static_cast<std::size_t>(num_experts));
                model::resolve_nvfp4_factors(gguf_sc, num_experts, factors);
                out_fac = upload_f32(factors);
                out_fmt = weights::ExpertFormat::nvfp4;
                return;
            }
            if (is_float_storage(t.storage) && t.storage != weights::Storage::bf16) {
                out_w = upload_bf16_from_f32(bundle_.read_f32(t.name));
                out_fmt = weights::ExpertFormat::bf16;
                return;
            }
            const auto fmt = storage_to_expert(t.storage);
            SEPPIA_CHECK(fmt.has_value(),
                         "qwen4 load: unsupported expert format for " + t.name);
            out_w = raw_upload(t);
            out_fmt = *fmt;
        };

        if (!is_gguf_) {
            const std::string pfx =
                hf_layer_prefix.empty()
                    ? (hf_prefix_ + "layers." + std::to_string(layer) + ".mlp.experts.")
                    : (std::string(hf_layer_prefix) + "mlp.experts.");
            const checkpoint::TensorInfo& w13 = bundle_.require(pfx + "gate_up_proj");
            const checkpoint::TensorInfo& w2 = bundle_.require(pfx + "down_proj");
            load_single_3d(w13, 2 * inter, hidden, true, ex.w13, ex.w13_scale, ex.w13_factor,
                           ex.w13_format);
            load_single_3d(w2, hidden, inter, false, ex.w2, ex.w2_scale, ex.w2_factor,
                           ex.w2_format);
            return ex;
        }

        const std::string pfx = "blk." + std::to_string(layer) + ".";
        if (const checkpoint::TensorInfo* merged = bundle_.find(pfx + "ffn_gate_up_exps.weight");
            merged != nullptr) {
            load_single_3d(*merged, 2 * inter, hidden, true, ex.w13, ex.w13_scale, ex.w13_factor,
                           ex.w13_format);
        } else {
            const checkpoint::TensorInfo& wg = bundle_.require(pfx + "ffn_gate_exps.weight");
            const checkpoint::TensorInfo& wu = bundle_.require(pfx + "ffn_up_exps.weight");
            SEPPIA_CHECK(wg.storage == wu.storage && wg.bytes == wu.bytes,
                         "qwen4 load: mismatched separate gate/up expert tensors");
            const auto fmt = storage_to_expert(wg.storage);
            SEPPIA_CHECK(fmt.has_value(), "qwen4 load: unsupported separate expert format");
            SEPPIA_CHECK((wg.bytes % static_cast<std::size_t>(num_experts)) == 0,
                         "qwen4 load: expert byte alignment mismatch");
            const std::size_t exp_bytes = wg.bytes / static_cast<std::size_t>(num_experts);
            auto* dst = static_cast<std::byte*>(heap_.alloc(wg.bytes + wu.bytes, 256));
            for (int e = 0; e < num_experts; ++e) {
                const std::size_t src_off = static_cast<std::size_t>(e) * exp_bytes;
                const std::size_t dst_off = static_cast<std::size_t>(e) * 2 * exp_bytes;
                queue_slice(wg, dst + dst_off, src_off, exp_bytes);
                queue_slice(wu, dst + dst_off + exp_bytes, src_off, exp_bytes);
            }
            ex.w13 = dst;
            ex.w13_format = *fmt;
        }

        const checkpoint::TensorInfo& w2 = bundle_.require(pfx + "ffn_down_exps.weight");
        load_single_3d(w2, hidden, inter, false, ex.w2, ex.w2_scale, ex.w2_factor, ex.w2_format);
        return ex;
    }

  private:
    const checkpoint::Bundle& bundle_;
    cuda::Uploader& uploader_;
    cuda::Heap& heap_;
    Stream stream_ = nullptr;
    weights::DenseFormat target_dense_ = weights::DenseFormat::bf16;
    bool is_gguf_ = false;
    std::string hf_prefix_;
    static constexpr std::size_t k_q8_batch_bytes = std::size_t{32} << 20;
    static constexpr std::size_t k_quant_stage_retain_bytes = std::size_t{64} << 20;

    struct Q8SplitJob {
        std::size_t src_off = 0;
        std::size_t num_blocks = 0;
        void* dst_qs = nullptr;
        void* dst_ds = nullptr;
    };

    std::vector<cuda::UploadSlice> pending_;
    model::HostStage host_stage_;
    cuda::DeviceBuffer quant_stage_;
    cuda::DeviceBuffer q8_stage_;
    std::size_t q8_stage_used_ = 0;
    std::vector<Q8SplitJob> pending_q8_;
    std::vector<std::byte> nvfp4_raw_;
};

HcWeights load_hc(Loader& ld, std::string_view gguf_prefix, std::string_view hf_prefix,
                  int hc_count, int hidden, int hc_lowrank, bool with_inject) {
    HcWeights hc{};
    const int hc_dim = hc_count * hidden;
    if (ld.is_gguf()) {
        const std::string p(gguf_prefix);
        hc.norm = ld.norm_f32(p + "_norm.weight", static_cast<std::size_t>(hc_dim), false);
        hc.up = ld.dense(p + "_up.weight", hc_dim, hc_lowrank);
        if (with_inject && ld.bundle().contains(p + "_down_inject.weight")) {
            hc.down_inject = ld.dense(p + "_down_inject.weight", hc_lowrank + hc_count, hc_dim);
        } else {
            hc.down = ld.dense(p + "_down.weight", hc_lowrank, hc_dim);
            if (with_inject) {
                hc.inject = ld.dense(p + "_inject.weight", hc_count, hc_dim,
                                     weights::DenseFormat::bf16);
            }
        }
    } else {
        const std::string p(hf_prefix);
        hc.norm = ld.norm_f32(p + "hc_norm.weight", static_cast<std::size_t>(hc_dim), true);
        hc.down = ld.dense(p + "input_mix_weight_down.weight", hc_lowrank, hc_dim);
        hc.up = ld.dense(p + "input_mix_weight_up.weight", hc_dim, hc_lowrank);
        if (with_inject) {
            hc.inject = ld.dense(p + "block_inject_weight.weight", hc_count, hc_dim,
                                 weights::DenseFormat::bf16);
        }
    }
    return hc;
}

}  // namespace

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                      std::span<const StageSpec> stages,
                                      std::span<const Stream> streams) {
    SEPPIA_CHECK(!stages.empty() && stages.size() == streams.size(),
                 "qwen4 load: stage and stream counts differ");
    std::vector<std::filesystem::path> extra;
    if (cfg.ple_path.has_value() && !cfg.ple_path->empty()) {
        extra.push_back(*cfg.ple_path);
    }
    checkpoint::Bundle bundle(cfg.model_path, extra);

    auto w = std::make_unique<Weights>();
    const std::size_t n_stages = stages.size();
    w->heaps.resize(n_stages);

    weights::DenseFormat dense_fmt = cfg.profile.precision.dense;
    if (dense_fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        dense_fmt = weights::DenseFormat::int8;
    }
    std::vector<std::unique_ptr<cuda::Uploader>> uploaders(n_stages);
    std::vector<std::unique_ptr<Loader>> loaders(n_stages);
    for (std::size_t s = 0; s < n_stages; ++s) {
        const cuda::ScopedDevice guard(stages[s].device);
        uploaders[s] = std::make_unique<cuda::Uploader>();
        w->heaps[s].ensure_reserved();
        loaders[s] = std::make_unique<Loader>(bundle, *uploaders[s], w->heaps[s], streams[s],
                                              dense_fmt);
    }
    const auto stage_of = [&](int layer) {
        for (std::size_t s = 0; s < n_stages; ++s) {
            if (layer >= stages[s].layer_begin && layer < stages[s].layer_end) return s;
        }
        throw std::out_of_range("qwen4 load: layer outside every pipeline stage");
    };
    const std::size_t front_stage = 0;
    const std::size_t head_stage = n_stages - 1;
    cuda::Uploader& uploader = *uploaders[front_stage];
    Loader& front_ld = *loaders[front_stage];
    Loader& head_ld = *loaders[head_stage];
    const cuda::ScopedDevice front_guard(stages[front_stage].device);

    const int hidden = model.hidden;
    const int vocab = model.vocab_size;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int gdn_k_heads = model.gdn_k_heads > 0 ? model.gdn_k_heads : k_gdn_k_heads;
    const int gdn_v_heads = model.gdn_v_heads > 0 ? model.gdn_v_heads : k_gdn_v_heads;
    const int gdn_hd = model.gdn_head_dim > 0 ? model.gdn_head_dim : k_gdn_head_dim;
    const int gdn_conv_k = model.gdn_conv_k > 0 ? model.gdn_conv_k : k_gdn_conv_k;
    const int gdn_key_dim = gdn_k_heads * gdn_hd;
    const int gdn_val_dim = gdn_v_heads * gdn_hd;
    const int gdn_qkv_dim = 2 * gdn_key_dim + gdn_val_dim;
    const int idx_q_heads = model.indexer_q_heads > 0 ? model.indexer_q_heads : k_idx_q_heads;
    const int idx_kv_heads = model.indexer_kv_heads > 0 ? model.indexer_kv_heads : k_idx_kv_heads;
    const int idx_hd = model.indexer_head_dim > 0 ? model.indexer_head_dim : k_idx_head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int full_iv = model.full_attn_interval > 0 ? model.full_attn_interval : k_full_interval;
    const int ple_embed_dim = model.ple_embed_dim > 0 ? model.ple_embed_dim : k_ple_embed_dim;
    const int ple_conv_k = model.ple_conv_k > 0 ? model.ple_conv_k : k_ple_conv_k;

    const std::string embed_name =
        front_ld.is_gguf() ? std::string("token_embd.weight") : (front_ld.hf_prefix() + "embed_tokens.weight");
    const std::string head_name =
        front_ld.is_gguf() ? (bundle.contains("output.weight") ? std::string("output.weight") : embed_name)
                     : (bundle.contains("lm_head.weight") ? std::string("lm_head.weight") : embed_name);

    const checkpoint::TensorInfo& embed_ti = bundle.require(embed_name);
    if (cfg.policy.is_embed_host) {
        const bool native_quant = !is_float_storage(embed_ti.storage);
        const weights::DenseFormat efmt =
            native_quant ? storage_to_dense(embed_ti.storage).value_or(weights::DenseFormat::bf16)
                         : weights::DenseFormat::bf16;
        const std::size_t host_bytes =
            native_quant ? embed_ti.bytes
                         : (static_cast<std::size_t>(vocab) * hidden * sizeof(uint16_t));
        auto copy_embed_host = [&](void* dst) {
            if (native_quant || embed_ti.storage == weights::Storage::bf16) {
                uploader.read_host(dst, embed_ti.mapped, embed_ti.file_offset, host_bytes,
                                   embed_ti.data);
            } else {
                const std::vector<float> vals = bundle.read_f32(embed_name);
                auto* bf = static_cast<uint16_t*>(dst);
                for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
            }
        };
        if (auto mapped = cuda::try_map(host_bytes)) {
            copy_embed_host(mapped->data());
            w->embed = weights::Dense{mapped->device_ptr(), nullptr, nullptr, nullptr, vocab,
                                      hidden, 0, efmt};
            w->embed_mapped = std::move(*mapped);
            w->embed_on_host = false;
        } else {
            const std::size_t bf_bytes =
                static_cast<std::size_t>(vocab) * hidden * sizeof(uint16_t);
            auto pinned = cuda::try_pin(bf_bytes);
            w->embed_pinned = pinned ? std::move(*pinned) : cuda::PinnedHost::unpinned(bf_bytes);
            if (embed_ti.storage == weights::Storage::bf16) {
                uploader.read_host(w->embed_pinned.data(), embed_ti.mapped, embed_ti.file_offset,
                                   bf_bytes, embed_ti.data);
            } else {
                const std::vector<float> vals = bundle.read_f32(embed_name);
                auto* bf = reinterpret_cast<uint16_t*>(w->embed_pinned.data());
                for (std::size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
            }
            w->embed = weights::Dense{w->embed_pinned.data(), nullptr, nullptr, nullptr, vocab,
                                      hidden, 0, weights::DenseFormat::bf16};
            w->embed_on_host = true;
        }
    } else {
        w->embed = front_ld.dense(embed_name, vocab, hidden, weights::DenseFormat::bf16);
        w->embed_on_host = false;
    }

    w->head_embed = w->embed;
    if (head_stage != front_stage && !w->embed_on_host && w->embed_mapped.data() == nullptr &&
        cfg.enable_spec) {
        const cuda::ScopedDevice head_guard(stages[head_stage].device);
        w->head_embed = head_ld.dense(embed_name, vocab, hidden, weights::DenseFormat::bf16);
    }
    {
        const cuda::ScopedDevice head_guard(stages[head_stage].device);
        w->hc_head = load_hc(head_ld, "output_hc", head_ld.hf_prefix() + "hyper_connection_mixer.",
                             hc_count, hidden, hc_lowrank, false);
        w->lm_head = head_ld.dense(head_name, vocab, hidden, cfg.policy.head);
    }

    w->layers.resize(static_cast<std::size_t>(model.num_layers));
    w->resolved_policy.wproj.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.wo.resize(static_cast<std::size_t>(model.num_layers), dense_fmt);
    w->resolved_policy.w13_expert.resize(static_cast<std::size_t>(model.num_layers),
                                         weights::ExpertFormat::bf16);
    w->resolved_policy.w2_expert.resize(static_cast<std::size_t>(model.num_layers),
                                        weights::ExpertFormat::bf16);
    w->resolved_policy.head = w->lm_head.format;
    w->resolved_policy.embed = w->embed.format;
    w->resolved_policy.is_embed_host = cfg.policy.is_embed_host;

    for (int il = 0; il < model.num_layers; ++il) {
        const std::size_t layer_stage = stage_of(il);
        const cuda::ScopedDevice layer_guard(stages[layer_stage].device);
        Loader& ld = *loaders[layer_stage];
        LayerWeights& lw = w->layers[static_cast<std::size_t>(il)];
        lw.idx = il;
        lw.full_attn = is_full_attn(il, full_iv);
        lw.has_ple = (il == model.ple_layer_idx);

        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = ld.hf_prefix() + "layers." + std::to_string(il) + ".";

        lw.hc_attn = load_hc(ld, gp + "hc_attn", hp + "attn_hyper_connection.", hc_count, hidden,
                             hc_lowrank, true);
        lw.hc_mlp = load_hc(ld, gp + "hc_ffn", hp + "mlp_hyper_connection.", hc_count, hidden,
                            hc_lowrank, true);

        if (lw.full_attn) {
            if (ld.is_gguf()) {
                if (bundle.contains(gp + "attn_qkv.weight")) {
                    const int total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
                    lw.qsa.qkv = ld.dense(gp + "attn_qkv.weight", total_qkv, hidden);
                } else {
                    lw.qsa.qkv = ld.dense_stacked_3(
                        gp + "attn_q.weight", q_heads * head_dim * 2, gp + "attn_k.weight",
                        kv_heads * head_dim, gp + "attn_v.weight", kv_heads * head_dim, hidden);
                    if (lw.qsa.qkv.data == nullptr) {
                        lw.qsa.q = ld.dense(gp + "attn_q.weight", q_heads * head_dim * 2, hidden);
                        lw.qsa.k = ld.dense(gp + "attn_k.weight", kv_heads * head_dim, hidden);
                        lw.qsa.v = ld.dense(gp + "attn_v.weight", kv_heads * head_dim, hidden);
                    }
                }
                lw.qsa.o = ld.dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
                lw.qsa.q_norm = ld.norm_f32(gp + "attn_q_norm.weight", head_dim, false);
                lw.qsa.k_norm = ld.norm_f32(gp + "attn_k_norm.weight", head_dim, false);
                lw.qsa.idx_q = ld.dense(gp + "indexer.q_proj.weight", idx_q_heads * idx_hd, hidden);
                lw.qsa.idx_k =
                    ld.dense(gp + "indexer.k_proj.weight", idx_kv_heads * idx_hd, hidden);
                lw.qsa.idx_q_norm = ld.norm_f32(gp + "indexer.q_norm.weight", idx_hd, false);
                lw.qsa.idx_k_norm = ld.norm_f32(gp + "indexer.k_norm.weight", idx_hd, false);
            } else {
                const std::string ap = hp + "self_attn.";
                lw.qsa.q = ld.dense(ap + "q_proj.weight", q_heads * head_dim * 2, hidden);
                lw.qsa.k = ld.dense(ap + "k_proj.weight", kv_heads * head_dim, hidden);
                lw.qsa.v = ld.dense(ap + "v_proj.weight", kv_heads * head_dim, hidden);
                lw.qsa.o = ld.dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
                lw.qsa.q_norm = ld.norm_f32(ap + "q_norm.weight", head_dim, true);
                lw.qsa.k_norm = ld.norm_f32(ap + "k_norm.weight", head_dim, true);
                lw.qsa.idx_qk = ld.dense(ap + "indexer.index_qk_proj.weight",
                                         (idx_q_heads + idx_kv_heads) * idx_hd, hidden);
                lw.qsa.idx_q_norm = ld.norm_f32(ap + "indexer.q_layernorm.weight", idx_hd, true);
                lw.qsa.idx_k_norm = ld.norm_f32(ap + "indexer.k_layernorm.weight", idx_hd, true);
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.qsa.qkv.data ? lw.qsa.qkv.format : lw.qsa.q.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.qsa.o.format;
        } else {
            if (ld.is_gguf()) {
                if (bundle.contains(gp + "attn_qkv_gate.weight")) {
                    lw.gdn.qkv_z =
                        ld.dense(gp + "attn_qkv_gate.weight", gdn_qkv_dim + gdn_val_dim, hidden);
                } else {
                    lw.gdn.qkv = ld.dense(gp + "attn_qkv.weight", gdn_qkv_dim, hidden);
                    lw.gdn.z = ld.dense(gp + "attn_gate.weight", gdn_val_dim, hidden);
                }
                if (bundle.contains(gp + "ssm_beta_alpha.weight")) {
                    lw.gdn.ba = ld.dense(gp + "ssm_beta_alpha.weight", 2 * gdn_v_heads, hidden,
                                         weights::DenseFormat::bf16);
                } else {
                    lw.gdn.b = ld.dense(gp + "ssm_beta.weight", gdn_v_heads, hidden,
                                        weights::DenseFormat::bf16);
                    lw.gdn.a = ld.dense(gp + "ssm_alpha.weight", gdn_v_heads, hidden,
                                        weights::DenseFormat::bf16);
                }
                lw.gdn.conv_w = ld.norm_f32(
                    gp + "ssm_conv1d.weight",
                    static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k, false);
                lw.gdn.a_log = ld.norm_f32(gp + "ssm_a", gdn_v_heads, false);
                lw.gdn.dt_bias = ld.norm_f32(gp + "ssm_dt.bias", gdn_v_heads, false);
                lw.gdn.norm_w = ld.norm_f32(gp + "ssm_norm.weight", gdn_hd, false);
                lw.gdn.out = ld.dense(gp + "ssm_out.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = true;
                lw.gdn.head_map = kernels::gdn::HeadMap::tiled;
            } else {
                const std::string lp = hp + "linear_attn.";
                lw.gdn.qkv = ld.dense(lp + "in_proj_qkv.weight", gdn_qkv_dim, hidden);
                lw.gdn.z = ld.dense(lp + "in_proj_z.weight", gdn_val_dim, hidden);
                lw.gdn.b = ld.dense(lp + "in_proj_b.weight", gdn_v_heads, hidden,
                                    weights::DenseFormat::bf16);
                lw.gdn.a = ld.dense(lp + "in_proj_a.weight", gdn_v_heads, hidden,
                                    weights::DenseFormat::bf16);
                lw.gdn.conv_w = ld.norm_f32(
                    lp + "conv1d.weight",
                    static_cast<std::size_t>(gdn_qkv_dim) * gdn_conv_k, false);
                lw.gdn.a_log = ld.norm_f32(lp + "A_log", gdn_v_heads, false);
                lw.gdn.dt_bias = ld.norm_f32(lp + "dt_bias", gdn_v_heads, false);
                lw.gdn.norm_w = ld.norm_f32(lp + "norm.weight", gdn_hd, false);
                lw.gdn.out = ld.dense(lp + "out_proj.weight", hidden, gdn_val_dim);
                lw.gdn.a_is_neg_exp = false;
                lw.gdn.head_map = kernels::gdn::HeadMap::grouped;
            }
            w->resolved_policy.wproj[static_cast<std::size_t>(il)] =
                lw.gdn.qkv_z.data ? lw.gdn.qkv_z.format : lw.gdn.qkv.format;
            w->resolved_policy.wo[static_cast<std::size_t>(il)] = lw.gdn.out.format;
        }

        if (lw.has_ple) {
            if (ld.is_gguf()) {
                if (bundle.contains(gp + "ple_key.weight")) {
                    lw.ple.key = ld.dense(gp + "ple_key.weight", hc_dim, ple_embed_dim);
                    lw.ple.value = ld.dense(gp + "ple_value.weight", hidden, ple_embed_dim);
                    lw.ple.norm_key = ld.norm_f32(gp + "ple_norm_key.weight", hc_dim, false);
                    lw.ple.norm_query = ld.norm_f32(gp + "ple_norm_query.weight", hc_dim, false);
                    lw.ple.norm_conv = ld.norm_f32(gp + "ple_norm_conv.weight", hc_dim, false);
                    lw.ple.conv_w = ld.norm_f32(
                        gp + "ple_conv1d.weight",
                        static_cast<std::size_t>(hc_dim) * ple_conv_k, false);
                }
            } else {
                const std::string pp = hp + "ple.";
                if (bundle.contains(pp + "key_proj.weight")) {
                    lw.ple.key = ld.dense(pp + "key_proj.weight", hc_dim, ple_embed_dim);
                    lw.ple.value = ld.dense(pp + "value_proj.weight", hidden, ple_embed_dim);
                    lw.ple.norm_key = ld.norm_f32(pp + "norm_key.weight", hc_dim, true);
                    lw.ple.norm_query = ld.norm_f32(pp + "norm_query.weight", hc_dim, true);
                    lw.ple.norm_conv = ld.norm_f32(pp + "norm_conv.weight", hc_dim, true);
                    lw.ple.conv_w = ld.norm_f32(
                        pp + "conv1d.weight",
                        static_cast<std::size_t>(hc_dim) * ple_conv_k, false);
                }
            }
        }

        if (ld.is_gguf()) {
            lw.moe.router_w = ld.bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden);
            lw.moe.experts = ld.experts_for_layer(il, experts, moe_inter, hidden);
            lw.moe.shared_gate = ld.dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
            lw.moe.shared_up = ld.dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
            lw.moe.shared_down = ld.dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
            lw.moe.shared_gate_inp =
                ld.dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, weights::DenseFormat::bf16);
        } else {
            const std::string mp = hp + "mlp.";
            lw.moe.router_w = ld.bf16_matrix(mp + "gate.weight", experts, hidden);
            lw.moe.experts = ld.experts_for_layer(il, experts, moe_inter, hidden);
            lw.moe.shared_gate = ld.dense(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
            lw.moe.shared_up = ld.dense(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
            lw.moe.shared_down = ld.dense(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
            lw.moe.shared_gate_inp = ld.dense(mp + "shared_expert_gate.weight", 1, hidden,
                                              weights::DenseFormat::bf16);
        }
        w->resolved_policy.w13_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w13_format;
        w->resolved_policy.w2_expert[static_cast<std::size_t>(il)] = lw.moe.experts.w2_format;
    }

    for (std::size_t s = 0; s < n_stages; ++s) {
        const cuda::ScopedDevice guard(stages[s].device);
        loaders[s]->flush();
        uploaders[s]->drain();
        w->heaps[s].trim();
        cuda::sync_setup(streams[s]);
        loaders[s]->release_scratch();
    }

    if (model.ple_layer_idx >= 0) {
        const PleParams ple_params = PleParams::from_bundle(model, bundle);
        w->has_ple_table = w->ple_table.load_from_bundle(ple_params, bundle);
        if (!w->has_ple_table) {
            std::fprintf(stderr,
                         "seppia[qwen4]: warning: PLE n-gram table not found in checkpoint; "
                         "running with PLE disabled (pass --ple-path to load external table)\n");
        }
    }

    if (front_ld.is_gguf()) {
        const std::string mtp_pfx = "blk." + std::to_string(model.num_layers) + ".";
        w->has_mtp_tensors = bundle.contains(mtp_pfx + "nextn.eh_proj.weight") &&
                             bundle.contains(mtp_pfx + "nextn.enorm.weight") &&
                             bundle.contains(mtp_pfx + "nextn.hnorm.weight");
    } else {
        w->has_mtp_tensors = bundle.contains("mtp.fc_embedding.weight") &&
                             bundle.contains("mtp.fc_hidden.weight") &&
                             bundle.contains("mtp.layers.0.self_attn.q_proj.weight");
    }

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, &model, sizeof(model));
    const std::string path_s = cfg.model_path.string();
    h = fnv1a_bytes(h, path_s.data(), path_s.size());
    w->hash = h;

    return w;
}

std::unique_ptr<MtpWeights> load_mtp_weights(const RuntimeConfig& cfg, const ModelConfig& model,
                                             Stream stream) {
    checkpoint::Bundle bundle(cfg.model_path);
    cuda::Uploader uploader;

    auto w = std::make_unique<MtpWeights>();
    w->heap.reserve(std::size_t{8} << 30);

    weights::DenseFormat dense_fmt = cfg.profile.precision.dense;
    if (dense_fmt == weights::DenseFormat::fp8 && !cfg.facts.has_fp8) {
        dense_fmt = weights::DenseFormat::int8;
    }
    Loader ld(bundle, uploader, w->heap, stream, dense_fmt);

    const int hidden = model.hidden;
    const int hc_count = model.hc_count > 0 ? model.hc_count : k_hc_count;
    const int hc_lowrank = model.hc_lowrank > 0 ? model.hc_lowrank : k_hc_lowrank;
    const int hc_dim = hc_count * hidden;
    const int q_heads = model.q_heads;
    const int kv_heads = model.kv_heads;
    const int head_dim = model.head_dim;
    const int experts = model.experts;
    const int moe_inter = model.inter_size;
    const int sh_inter = model.shared_inter_size > 0 ? model.shared_inter_size : k_shared_inter;
    const int mtp_idx = model.num_layers;

    LayerWeights& lw = w->layer;
    lw.idx = mtp_idx;
    lw.full_attn = true;
    lw.has_ple = false;

    if (ld.is_gguf()) {
        const std::string gp = "blk." + std::to_string(mtp_idx) + ".";
        w->enorm = ld.norm_f32(gp + "nextn.enorm.weight", static_cast<std::size_t>(hidden), false);
        w->hnorm = ld.norm_f32(gp + "nextn.hnorm.weight", static_cast<std::size_t>(hc_dim), false);
        w->eh_proj = ld.dense(gp + "nextn.eh_proj.weight", hidden, 2 * hidden);
        w->hc_head = load_hc(ld, gp + "nextn.hc_head", "", hc_count, hidden, hc_lowrank, false);

        lw.hc_attn = load_hc(ld, gp + "hc_attn", "", hc_count, hidden, hc_lowrank, true);
        lw.hc_mlp = load_hc(ld, gp + "hc_ffn", "", hc_count, hidden, hc_lowrank, true);

        if (bundle.contains(gp + "attn_qkv.weight")) {
            const int total_qkv = q_heads * head_dim * 2 + 2 * kv_heads * head_dim;
            lw.qsa.qkv = ld.dense(gp + "attn_qkv.weight", total_qkv, hidden);
        } else {
            lw.qsa.q = ld.dense(gp + "attn_q.weight", q_heads * head_dim * 2, hidden);
            lw.qsa.k = ld.dense(gp + "attn_k.weight", kv_heads * head_dim, hidden);
            lw.qsa.v = ld.dense(gp + "attn_v.weight", kv_heads * head_dim, hidden);
        }
        lw.qsa.o = ld.dense(gp + "attn_output.weight", hidden, q_heads * head_dim);
        lw.qsa.q_norm =
            ld.norm_f32(gp + "attn_q_norm.weight", static_cast<std::size_t>(head_dim), false);
        lw.qsa.k_norm =
            ld.norm_f32(gp + "attn_k_norm.weight", static_cast<std::size_t>(head_dim), false);

        lw.moe.router_w = ld.bf16_matrix(gp + "ffn_gate_inp.weight", experts, hidden);
        lw.moe.experts = ld.experts_for_layer(mtp_idx, experts, moe_inter, hidden);
        lw.moe.shared_gate = ld.dense(gp + "ffn_gate_shexp.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.dense(gp + "ffn_up_shexp.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.dense(gp + "ffn_down_shexp.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.dense(gp + "ffn_gate_inp_shexp.weight", 1, hidden, weights::DenseFormat::bf16);
    } else {
        const std::string lp = "mtp.layers.0.";
        w->enorm = ld.norm_f32("mtp.pre_fc_norm_embedding.weight",
                               static_cast<std::size_t>(hidden), true);
        w->hnorm = ld.norm_f32("mtp.pre_fc_norm_hidden.weight",
                               static_cast<std::size_t>(hc_dim), true);
        w->fc_embedding = ld.dense("mtp.fc_embedding.weight", hidden, hidden);
        w->fc_hidden = ld.dense("mtp.fc_hidden.weight", hidden, hidden);
        w->hc_head =
            load_hc(ld, "", "mtp.hyper_connection_mixer.", hc_count, hidden, hc_lowrank, false);

        lw.hc_attn = load_hc(ld, "", lp + "attn_hyper_connection.", hc_count, hidden, hc_lowrank,
                             true);
        lw.hc_mlp =
            load_hc(ld, "", lp + "mlp_hyper_connection.", hc_count, hidden, hc_lowrank, true);

        const std::string ap = lp + "self_attn.";
        lw.qsa.q = ld.dense(ap + "q_proj.weight", q_heads * head_dim * 2, hidden);
        lw.qsa.k = ld.dense(ap + "k_proj.weight", kv_heads * head_dim, hidden);
        lw.qsa.v = ld.dense(ap + "v_proj.weight", kv_heads * head_dim, hidden);
        lw.qsa.o = ld.dense(ap + "o_proj.weight", hidden, q_heads * head_dim);
        lw.qsa.q_norm =
            ld.norm_f32(ap + "q_norm.weight", static_cast<std::size_t>(head_dim), true);
        lw.qsa.k_norm =
            ld.norm_f32(ap + "k_norm.weight", static_cast<std::size_t>(head_dim), true);

        const std::string mp = lp + "mlp.";
        lw.moe.router_w = ld.bf16_matrix(mp + "gate.weight", experts, hidden);
        lw.moe.experts = ld.experts_for_layer(0, experts, moe_inter, hidden, lp);
        lw.moe.shared_gate = ld.dense(mp + "shared_expert.gate_proj.weight", sh_inter, hidden);
        lw.moe.shared_up = ld.dense(mp + "shared_expert.up_proj.weight", sh_inter, hidden);
        lw.moe.shared_down = ld.dense(mp + "shared_expert.down_proj.weight", hidden, sh_inter);
        lw.moe.shared_gate_inp =
            ld.dense(mp + "shared_expert_gate.weight", 1, hidden, weights::DenseFormat::bf16);
    }

    ld.flush();
    uploader.drain();
    w->heap.trim();
    cuda::sync_setup(stream);
    ld.release_scratch();

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_bytes(h, &model, sizeof(model));
    const std::string path_s = cfg.model_path.string();
    h = fnv1a_bytes(h, path_s.data(), path_s.size());
    h = fnv1a_bytes(h, &mtp_idx, sizeof(mtp_idx));
    w->hash = h;

    return w;
}

}  // namespace seppia::models::qwen4
