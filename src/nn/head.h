#pragma once

#include "kernels/blas/blas.h"
#include "kernels/head/head.h"
#include "kernels/head/pruned_unembed.h"
#include "nn/ctx.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

struct LmHead {
  weights::Dense w{};
  const gpu::Facts* facts = nullptr;
  const gpu::Paths* paths = nullptr;
  kernels::head::pruned::Index pruned_index{};
  std::size_t blas_workspace_bytes = kernels::blas::k_default_workspace_bytes;

  constexpr int vocab_size() const noexcept { return w.rows; }
  constexpr int in_features() const noexcept { return w.cols; }
  constexpr bool has_pruned_index() const noexcept {
    return pruned_index.plane01 != nullptr && pruned_index.rows > 0;
  }

  Tensor<float> operator()(Ctx& c, Tensor<const __nv_bfloat16> x) const {
    auto logits = c.alloc<float>(x.rows, vocab_size());
    forward(c, x, logits);
    return logits;
  }
  void forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<float> logits) const;

  void argmax_pruned(Ctx& c, Tensor<const __nv_bfloat16> x, std::int32_t* out,
                     kernels::head::pruned::Stats* stats_dev = nullptr) const;

  bool supports_argmax_fused(int m) const noexcept;
  bool argmax_fused(Ctx& c, Tensor<const __nv_bfloat16> x, std::int32_t* out_ids,
                    int valid_vocab = 0) const;
};

struct Sampler {
  kernels::head::SamplingParams params{};

  static constexpr kernels::head::WorkspaceBytes workspace_bytes(int max_m) noexcept {
    return kernels::head::workspace_bytes(max_m);
  }

  void argmax(Ctx& c, Tensor<const float> logits, std::int32_t* out,
              std::int64_t stride_elems = 0, const kernels::head::Workspace& ws = {}) const;

  void sample(Ctx& c, Tensor<const float> logits, kernels::head::SamplerRng& rng,
              std::int32_t* out, std::int64_t stride_elems = 0,
              const kernels::head::Workspace& ws = {}) const;

  void verify(Ctx& c, Tensor<const float> target_logits, const draft::Proposal& proposal,
              kernels::head::SamplerRng& rng, kernels::head::AcceptResult* out,
              std::int64_t stride_elems = 0,
              const kernels::head::VerifyScratch& verify_scratch = {},
              const kernels::head::Workspace& ws = {}) const;

  void verify_greedy_from_argmax(Ctx& c, const std::int32_t* target_argmax,
                                 const std::int32_t* draft_tokens, int m,
                                 kernels::head::AcceptResult* out,
                                 const std::int32_t* count_dev = nullptr) const;

  void verify_greedy_from_argmax(Ctx& c, const std::int32_t* target_argmax, int m,
                                 const draft::Proposal& proposal,
                                 kernels::head::AcceptResult* out) const;
};

static_assert(std::is_trivially_copyable_v<LmHead>);
static_assert(!std::is_polymorphic_v<LmHead>);
static_assert(std::is_trivially_copyable_v<Sampler>);
static_assert(!std::is_polymorphic_v<Sampler>);

}
