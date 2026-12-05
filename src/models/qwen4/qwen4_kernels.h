#pragma once

#include "seppia/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::models::qwen4::kernels_q4 {

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream);

void grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream);

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_down_inject_silu_int8(const weights::Dense& w, const __nv_bfloat16* xn,
                              __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                              int hc_count, bool merged_inject, bool evict_first,
                              float* split_partial, uint32_t* split_done, cudaStream_t stream);

bool hc_down_inject_silu_q8_split(const weights::Dense& w, const __nv_bfloat16* xn,
                                  __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                                  int hc_count, bool merged_inject, bool evict_first,
                                  float* split_partial, uint32_t* split_done, cudaStream_t stream,
                                  const int32_t* x_q8_qs = nullptr,
                                  const float* x_q8_ds = nullptr);

bool hc_up_pre_mix_int8(const weights::Dense& w_up, const __nv_bfloat16* lo,
                        const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens, int hidden,
                        int hc_count, bool evict_first, cudaStream_t stream,
                        uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
                        int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_up_pre_mix_q8_split(const weights::Dense& w_up, const __nv_bfloat16* lo,
                            const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens, int hidden,
                            int hc_count, bool evict_first, cudaStream_t stream,
                            uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
                            int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps = nullptr, int num_taps = 0, int tap_slot = -1,
                int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs = nullptr, float* q8_ds = nullptr);

void add_gated_shared_bf16(const float* moe_f32, const __nv_bfloat16* moe_bf16,
                           const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate_logit,
                           __nv_bfloat16* out_bf16, int tokens, int hidden, cudaStream_t stream);

void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                       std::size_t count, cudaStream_t stream);

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream);

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream);

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream);

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope,
                       cudaStream_t stream);

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream);

void gdn_conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                             const float* state_in, float* state_out, __nv_bfloat16* out,
                             int tokens, int channels, int conv_k, cudaStream_t stream,
                             float* state_snapshots = nullptr, int commit_tokens = -1);

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp = false);

void gdn_rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                        int z_row_stride, const float* weight, int tokens,
                                        int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                        cudaStream_t stream);

bool gdn_rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                           int z_row_stride, const float* weight, int tokens,
                                           int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                           int32_t* q8_qs, float* q8_ds, cudaStream_t stream);

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream);

void scale_i32_to_bf16_unpad(const int32_t* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                             const float* row_scales, const float* col_scales, int rows, int cols,
                             cudaStream_t stream);

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream);

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream,
                                 float* state_snapshots = nullptr, int commit_tokens = -1);

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream);

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream);

void copy_f32_device(const float* src, float* dst, std::size_t elems, cudaStream_t stream);

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream);

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream);

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream);

}  // namespace seppia::models::qwen4::kernels_q4
