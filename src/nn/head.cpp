#include "nn/head.h"

#include "core/host/perf.h"
#include "nn/nn_internal.h"

#include <stdexcept>

namespace seppia::nn {

void LmHead::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> logits) const {
  if (x.rows != logits.rows || x.cols != in_features() || logits.cols != vocab_size())
    throw std::invalid_argument("LmHead::forward: shape mismatch");
  if (x.empty() || vocab_size() <= 0) return;

  const gpu::Facts& f = detail::resolve_facts(facts);
  const gpu::Paths& p = detail::resolve_paths(paths);

  if (x.rows <= kernels::dense::k_max_batched_decode_m &&
      in_features() == kernels::dense::k_head_hidden) {
    if (c.is_measuring()) return;
    kernels::dense::head(x.data, x.rows, w, logits.data, f, p, c.stream);
    return;
  }
  if (kernels::dense::supports_gemv(w, x.rows)) {
    if (c.is_measuring()) return;
    kernels::dense::gemv(x.data, x.rows, in_features(), w, logits.data, f, p, c.stream);
    return;
  }

  auto tmp = c.scope();
  const bool need_dequant = (w.format != weights::DenseFormat::bf16 || w.row_map != nullptr);
  auto w_dequant =
      need_dequant ? c.alloc<__nv_bfloat16>(vocab_size(), in_features()) : Tensor<__nv_bfloat16>{};
  auto blas_ws = c.alloc_ws(blas_workspace_bytes);
  if (c.is_measuring()) return;

  const void* w_bf16 = w.data;
  if (need_dequant) {
    if (!c.is_measuring() && x.rows <= kernels::dense::k_max_batched_decode_m) {
      perf::state().note("dequant_fallback",
                         "nn::LmHead fell back to BF16 dequant_rows for batched decode");
    }
    kernels::dense::dequant_rows(w, w_dequant.data, c.stream);
    w_bf16 = w_dequant.data;
  }
  kernels::blas::bf16_gemm(x.data, in_features(), w_bf16, in_features(), logits.data, vocab_size(),
                           true, x.rows, vocab_size(), in_features(), blas_ws.data, blas_ws.bytes,
                           c.stream, p.prefill_gemm, f.sms);
}

void LmHead::argmax_pruned(Ctx& c, Tensor<const __nv_bfloat16> x, std::int32_t* out,
                           kernels::head::pruned::Stats* stats_dev) const {
  if (x.empty()) return;
  if (!has_pruned_index() || x.cols != pruned_index.cols ||
      x.rows > kernels::head::pruned::k_max_rows)
    throw std::invalid_argument("LmHead::argmax_pruned: invalid shape or pruned index");

  auto tmp = c.scope();
  auto ws = c.alloc_ws(kernels::head::pruned::workspace_bytes(x.rows, pruned_index.rows));
  if (c.is_measuring()) return;
  kernels::head::pruned::argmax(x.data, x.rows, w, pruned_index, out,
                                kernels::head::pruned::Workspace{ws.data, ws.bytes}, c.stream,
                                stats_dev);
}

void Sampler::argmax(Ctx& c, Tensor<const float> logits, std::int32_t* out,
                     std::int64_t stride_elems, const kernels::head::Workspace& ws) const {
  if (logits.empty()) return;
  auto tmp = c.scope();
  auto hws = ws;
  if (!detail::bind_scratch(c, hws, kernels::head::workspace_bytes(logits.rows))) return;
  const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
  kernels::head::argmax(logits.data, logits.rows, logits.cols, stride, out, hws, c.stream);
}

void Sampler::sample(Ctx& c, Tensor<const float> logits, kernels::head::SamplerRng& rng,
                     std::int32_t* out, std::int64_t stride_elems,
                     const kernels::head::Workspace& ws) const {
  if (logits.empty()) return;
  auto tmp = c.scope();
  auto hws = ws;
  if (!detail::bind_scratch(c, hws, kernels::head::workspace_bytes(logits.rows))) return;
  const std::int64_t stride = stride_elems > 0 ? stride_elems : logits.cols;
  kernels::head::sample(logits.data, logits.rows, logits.cols, stride, params, rng, out, hws,
                        c.stream);
}

void Sampler::verify(Ctx& c, Tensor<const float> target_logits, const draft::Proposal& proposal,
                     kernels::head::SamplerRng& rng, kernels::head::AcceptResult* out,
                     std::int64_t stride_elems,
                     const kernels::head::VerifyScratch& verify_scratch,
                     const kernels::head::Workspace& ws) const {
  if (target_logits.empty()) return;
  auto tmp = c.scope();
  auto hws = ws;
  const bool live = detail::bind_scratch(c, hws, kernels::head::workspace_bytes(target_logits.rows));
  kernels::head::VerifyScratch vsc = verify_scratch;
  if (vsc.probs_f32 == nullptr && params.temperature > 0.0f) {
    auto probs_ws = c.alloc_ws(kernels::head::verify_probs_bytes(target_logits.rows, target_logits.cols));
    auto resid_ws = c.alloc_ws(kernels::head::verify_resid_bytes(target_logits.cols));
    vsc.probs_f32 = static_cast<float*>(probs_ws.data);
    vsc.resid_f32 = static_cast<float*>(resid_ws.data);
  }
  if (!live) return;
  const std::int64_t stride = stride_elems > 0 ? stride_elems : target_logits.cols;
  kernels::head::verify_accept(target_logits.data, target_logits.rows, target_logits.cols, stride,
                               proposal, params, rng, vsc, out, hws, c.stream);
}

}
