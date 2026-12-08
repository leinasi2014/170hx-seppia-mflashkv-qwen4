#include "nn/linear.h"

#include "core/host/perf.h"
#include "kernels/norm/norm.h"
#include "nn/nn_internal.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace seppia::nn {
namespace {

enum class NormKind : std::uint8_t { none, rms_bf16, rms_f32 };
enum class OutKind : std::uint8_t { write_y, add_h };

struct LinearCall {
  NormKind norm = NormKind::none;
  const RmsNorm<__nv_bfloat16>* rms_bf16 = nullptr;
  const RmsNorm<__nv_bfloat16, float>* rms_f32 = nullptr;
  Tensor<const __nv_bfloat16> x{};
  OutKind out = OutKind::write_y;
  Tensor<__nv_bfloat16> y{};
  Tensor<__nv_bfloat16> h{};
};

int effective_chunk(int rows, int chunk_rows) noexcept {
  return (chunk_rows > 0 && chunk_rows < rows) ? chunk_rows : rows;
}

void run_linear(const Linear& lin, Ctx& c, const LinearCall& call) {
  const int rows = call.x.rows;
  const int in_cols = lin.in_features();
  const int out_cols = lin.out_features();
  if (call.x.cols != in_cols) throw std::invalid_argument("Linear: input cols mismatch");
  if (call.out == OutKind::write_y && (call.y.rows != rows || call.y.cols != out_cols))
    throw std::invalid_argument("Linear::forward: output shape mismatch");
  if (call.out == OutKind::add_h && (call.h.rows != rows || call.h.cols != out_cols))
    throw std::invalid_argument("Linear::add_to: hidden shape mismatch");
  if (rows <= 0 || in_cols <= 0 || out_cols <= 0) return;

  const gpu::Facts& facts = detail::resolve_facts(lin.facts);
  const gpu::Paths& paths = detail::resolve_paths(lin.paths);

  const int step = effective_chunk(rows, lin.chunk_rows);
  const bool need_norm = call.norm != NormKind::none;
  const bool use_gemv = kernels::dense::supports_gemv(lin.w, step);
  const bool need_dequant =
      !use_gemv && (lin.w.format != weights::DenseFormat::bf16 || lin.w.row_map != nullptr);
  const bool need_y_tmp = call.out == OutKind::add_h && (!use_gemv || lin.has_bias());

  auto outer = c.scope();
  auto w_dequant = need_dequant ? c.alloc<__nv_bfloat16>(out_cols, in_cols) : Tensor<__nv_bfloat16>{};
  auto blas_ws = !use_gemv ? c.alloc_ws(lin.blas_workspace_bytes) : Workspace{};
  const void* w_bf16 = lin.w.data;
  if (need_dequant && !c.is_measuring()) {
    if (rows <= kernels::dense::k_max_batched_decode_m) {
      perf::state().note("dequant_fallback",
                         "nn::Linear fell back to BF16 dequant_rows for batched decode");
    }
    kernels::dense::dequant_rows(lin.w, w_dequant.data, c.stream);
    w_bf16 = w_dequant.data;
  }

  for (int r0 = 0; r0 < rows; r0 += step) {
    auto tmp = c.scope();
    const int n = std::min(step, rows - r0);
    auto norm_tmp = need_norm ? c.alloc<__nv_bfloat16>(n, in_cols) : Tensor<__nv_bfloat16>{};
    auto y_f32 = use_gemv ? c.alloc<float>(n, out_cols) : Tensor<float>{};
    auto y_tmp = need_y_tmp ? c.alloc<__nv_bfloat16>(n, out_cols) : Tensor<__nv_bfloat16>{};
    if (c.is_measuring()) continue;

    Tensor<const __nv_bfloat16> in = call.x.slice(r0, n);
    if (call.norm == NormKind::rms_bf16) {
      call.rms_bf16->forward(c, in, norm_tmp);
      in = norm_tmp;
    } else if (call.norm == NormKind::rms_f32) {
      call.rms_f32->forward(c, in, norm_tmp);
      in = norm_tmp;
    }

    if (use_gemv) {
      kernels::dense::gemv(in.data, n, in_cols, lin.w, y_f32.data, facts, paths, c.stream);
      if (call.out == OutKind::write_y) {
        auto dst = call.y.slice(r0, n);
        kernels::norm::f32_to_bf16(y_f32.data, dst.data, y_f32.numel(), c.stream);
        if (lin.has_bias()) kernels::norm::add_bias(dst.data, lin.bias, n, out_cols, c.stream);
      } else if (lin.has_bias()) {
        kernels::norm::f32_to_bf16(y_f32.data, y_tmp.data, y_f32.numel(), c.stream);
        kernels::norm::add_bias(y_tmp.data, lin.bias, n, out_cols, c.stream);
        add_inplace(c, call.h.slice(r0, n), y_tmp);
      } else {
        kernels::norm::add_f32_to_bf16(call.h.slice(r0, n).data, y_f32.data, y_f32.numel(), c.stream);
      }
      continue;
    }

    Tensor<__nv_bfloat16> dst = (call.out == OutKind::write_y) ? call.y.slice(r0, n) : y_tmp;
    kernels::blas::bf16_gemm(in.data, in_cols, w_bf16, in_cols, dst.data, out_cols, false, n,
                             out_cols, in_cols, blas_ws.data, blas_ws.bytes, c.stream,
                             paths.prefill_gemm, facts.sms);
    if (lin.has_bias()) kernels::norm::add_bias(dst.data, lin.bias, n, out_cols, c.stream);
    if (call.out == OutKind::add_h) add_inplace(c, call.h.slice(r0, n), y_tmp);
  }
}

}

void Linear::forward(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
  run_linear(*this, c, {.x = x, .out = OutKind::write_y, .y = y});
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                     Tensor<__nv_bfloat16> y) const {
  run_linear(*this, c,
             {.norm = NormKind::rms_bf16, .rms_bf16 = &norm, .x = x, .out = OutKind::write_y, .y = y});
}

void Linear::forward(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                     Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> y) const {
  run_linear(*this, c,
             {.norm = NormKind::rms_f32, .rms_f32 = &norm, .x = x, .out = OutKind::write_y, .y = y});
}

void Linear::add_to(Ctx& c, Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
  run_linear(*this, c, {.x = x, .out = OutKind::add_h, .h = h});
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16>& norm, Tensor<const __nv_bfloat16> x,
                    Tensor<__nv_bfloat16> h) const {
  run_linear(*this, c,
             {.norm = NormKind::rms_bf16, .rms_bf16 = &norm, .x = x, .out = OutKind::add_h, .h = h});
}

void Linear::add_to(Ctx& c, const RmsNorm<__nv_bfloat16, float>& norm,
                    Tensor<const __nv_bfloat16> x, Tensor<__nv_bfloat16> h) const {
  run_linear(*this, c,
             {.norm = NormKind::rms_f32, .rms_f32 = &norm, .x = x, .out = OutKind::add_h, .h = h});
}

}
