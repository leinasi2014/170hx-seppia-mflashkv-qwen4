#include "nn/head.h"

#include "nn/nn_internal.h"

#include <algorithm>
#include <stdexcept>

namespace seppia::nn {

void LmHead::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> logits) const {
  if (x.rows != logits.rows || x.cols != in_features() || logits.cols != vocab_size())
    throw std::invalid_argument("LmHead::forward: shape mismatch");
  if (x.empty() || vocab_size() <= 0) return;

  const gpu::Facts& f = detail::resolve_facts(facts);
  const gpu::Paths& p = detail::resolve_paths(paths);

  if (x.rows <= kernels::dense::k_max_decode_m && in_features() == kernels::dense::k_head_hidden) {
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

bool LmHead::supports_argmax_fused(int m) const noexcept {
  return kernels::dense::supports_gemv_topk(w, m, 1);
}

bool LmHead::argmax_fused(Ctx& c, Tensor<const __nv_bfloat16> x, std::int32_t* out_ids,
                          int valid_vocab) const {
  if (x.cols != in_features()) {
    throw std::invalid_argument("LmHead::argmax_fused: shape mismatch");
  }
  if (!supports_argmax_fused(x.rows)) return false;
  if (x.empty() || vocab_size() <= 0) return true;
  if (valid_vocab < 0 || valid_vocab > vocab_size()) {
    throw std::invalid_argument("LmHead::argmax_fused: invalid valid_vocab");
  }
  const int eff_valid = (valid_vocab > 0) ? valid_vocab : vocab_size();

  const gpu::Facts& f = detail::resolve_facts(facts);
  const gpu::Paths& p = detail::resolve_paths(paths);
  const int n_blocks = kernels::dense::gemv_topk_blocks(w, eff_valid, f);

  auto tmp = c.scope();
  auto stage_vals = c.alloc<float>(x.rows, n_blocks);
  auto stage_ids = c.alloc<std::int32_t>(x.rows, n_blocks);
  if (c.is_measuring()) return true;

  if (out_ids == nullptr) {
    throw std::invalid_argument("LmHead::argmax_fused: null out_ids");
  }
  kernels::dense::gemv_topk(x.data, x.rows, in_features(), w, eff_valid, 1, stage_vals.data,
                            stage_ids.data, f, p, c.stream);
  kernels::dense::gemv_topk_merge(stage_vals.data, stage_ids.data, x.rows, n_blocks, 1, out_ids,
                                  nullptr, c.stream);
  return true;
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

void Sampler::verify_greedy_from_argmax(Ctx& c, const std::int32_t* target_argmax,
                                        const std::int32_t* draft_tokens, int m,
                                        kernels::head::AcceptResult* out,
                                        const std::int32_t* count_dev) const {
  if (m <= 0 || c.is_measuring()) return;
  kernels::head::verify_greedy_from_argmax(target_argmax, draft_tokens, m, out, c.stream,
                                           count_dev);
}

void Sampler::verify_greedy_from_argmax(Ctx& c, const std::int32_t* target_argmax, int m,
                                        const draft::Proposal& proposal,
                                        kernels::head::AcceptResult* out) const {
  if (m <= 0 || c.is_measuring()) return;
  if (m > kernels::head::k_fast_max_rows) {
    throw std::invalid_argument("Sampler::verify_greedy_from_argmax: m must be in 1..8");
  }
  const int n_cap =
      proposal.max_tokens > 0 ? std::min(m - 1, proposal.max_tokens) : (m - 1);
  kernels::head::verify_greedy_from_argmax(target_argmax, proposal.tokens_dev, n_cap + 1, out,
                                           c.stream, proposal.count_dev);
}

}
