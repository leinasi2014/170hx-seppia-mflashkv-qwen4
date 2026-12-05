#include "models/common/dflash2.h"

#include "core/cuda/check.h"
#include "core/cuda/device_cache.h"
#include "core/cuda/memory.h"
#include "core/host/check.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/common/topk.cuh"
#include "kernels/dense/dense.h"
#include "kernels/dense/weight_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace seppia::dflash2::kernels {
namespace {

struct DraftTokenPack {
    int32_t tokens[k_max_block_size];
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

// 0x4300|q encodes exact bf16 (128+q) for q in [0..15]; subtracting 136 (0x4308) yields exact (q-8).
__device__ __forceinline__ uint32_t i4_pair_to_bf16x2(uint32_t byte_pair) {
    const uint32_t packed =
        (byte_pair & 0x000Fu) | ((byte_pair & 0x00F0u) << 12) | 0x43004300u;
    const uint32_t bias_bits = 0x43084308u;
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&bias_bits);
    const __nv_bfloat162 r = __hsub2(v, b);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ void apply_neox_rope_pair(float x0, float x1, int pair, int64_t pos,
                                                     float neg_2_log_theta_over_d,
                                                     __nv_bfloat16& out0, __nv_bfloat16& out1) {
    // Cody-Waite 2*pi reduction before hardware __sincosf avoids libm local-memory stack spills.
    constexpr float k_inv_two_pi = 0.15915494309189533577f;
    constexpr float k_two_pi_hi = 6.28318500518798828125f;
    constexpr float k_two_pi_lo = 3.019915982909033e-7f;
    const float inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    const float angle = static_cast<float>(pos) * inv_freq;
    const float turns = rintf(angle * k_inv_two_pi);
    const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
    float s = 0.0f;
    float c = 0.0f;
    __sincosf(rem, &s, &c);
    out0 = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    out1 = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

__global__ void __launch_bounds__(32)
set_params_kernel(DeviceParams* __restrict__ params, int32_t anchor_token,
                  const int32_t* __restrict__ anchor_dev, int32_t mask_token_id, int block_size,
                  int64_t prefix_len, float temperature, uint64_t seed) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < block_size) {
        const int32_t a = anchor_dev != nullptr ? *anchor_dev : anchor_token;
        params->block_ids[tid] = (tid == 0) ? a : mask_token_id;
    }
    if (tid == 0) {
        params->prefix_len = prefix_len;
        params->temperature = temperature;
        params->seed = seed;
        params->draft_count = block_size - 1;
    }
}

__global__ void __launch_bounds__(32)
set_commit_pos_kernel(DeviceParams* __restrict__ params, int64_t commit_start_pos) {
    if (threadIdx.x == 0) params->commit_start_pos = commit_start_pos;
}

__global__ void __launch_bounds__(32)
set_advance_params_kernel(DeviceParams* __restrict__ params, int32_t anchor_token,
                          const int32_t* __restrict__ anchor_dev, int32_t mask_token_id,
                          int block_size, int64_t commit_start_pos, int64_t prefix_len,
                          float temperature, uint64_t seed) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < block_size) {
        const int32_t a = anchor_dev != nullptr ? *anchor_dev : anchor_token;
        params->block_ids[tid] = (tid == 0) ? a : mask_token_id;
    }
    if (tid == 0) {
        params->commit_start_pos = commit_start_pos;
        params->prefix_len = prefix_len;
        params->temperature = temperature;
        params->seed = seed;
        params->draft_count = block_size - 1;
    }
}

__global__ void __launch_bounds__(32)
override_draft_tokens_kernel(DeviceParams* __restrict__ params, DraftTokenPack pack, int count) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < count) {
        params->draft_tokens[tid] = pack.tokens[tid];
        params->draft_confidences[tid] = 1.0f;
    }
    if (tid == 0) params->draft_count = count;
}

__global__ void __launch_bounds__(128)
quantize_int4_g128_kernel(const __nv_bfloat16* __restrict__ w_bf16, int rows, int cols,
                          uint32_t* __restrict__ out_qwords,
                          uint16_t* __restrict__ out_scales_f16) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int num_groups = cols >> 7;
    const int gidx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total_groups = rows * num_groups;
    if (gidx >= total_groups) return;
    const int row = gidx / num_groups;
    const int grp = gidx - row * num_groups;
    const __nv_bfloat16* src = w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                               static_cast<std::size_t>(grp) * 128u + static_cast<std::size_t>(lane) * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float local_max = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    const float amax = warp_max(local_max);
    const __half s_h = __float2half_rn(amax * (1.0f / 7.0f));
    const float s_q = __half2float(s_h);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.x * inv_s) + 8)));
    const uint32_t q1 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f0.y * inv_s) + 8)));
    const uint32_t q2 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.x * inv_s) + 8)));
    const uint32_t q3 = static_cast<uint32_t>(max(0, min(15, __float2int_rn(f1.y * inv_s) + 8)));
    const uint32_t lo16 = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
    const uint32_t hi16 = __shfl_down_sync(0xFFFFFFFFu, lo16, 1);
    if ((lane & 1) == 0) {
        const std::size_t out_w =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(cols >> 3) +
            static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(lane >> 1);
        out_qwords[out_w] = lo16 | (hi16 << 16);
    }
    if (lane == 0) {
        out_scales_f16[gidx] = __half_as_ushort(s_h);
    }
}

template <int SplitK, bool AddToOut>
__global__ void __launch_bounds__(SplitK * 32)
int4_gemv_bf16_kernel(const __nv_bfloat16* __restrict__ x, int m,
                      const uint32_t* __restrict__ qwords,
                      const uint16_t* __restrict__ scales_f16, int rows, int cols,
                      __nv_bfloat16* __restrict__ out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool valid_a = ra < rows;
    const bool valid_b = rb < rows;
    const bool lx = g < m;
    const int num_groups = cols >> 7;
    const std::size_t row_words = static_cast<std::size_t>(cols >> 3);
    const uint32_t* qa_base = qwords + static_cast<std::size_t>(valid_a ? ra : 0) * row_words;
    const uint32_t* qb_base = qwords + static_cast<std::size_t>(valid_b ? rb : 0) * row_words;
    const uint16_t* sa_base = scales_f16 + static_cast<std::size_t>(valid_a ? ra : 0) * num_groups;
    const uint16_t* sb_base = scales_f16 + static_cast<std::size_t>(valid_b ? rb : 0) * num_groups;
    const __nv_bfloat16* x_row = x + static_cast<std::size_t>(lx ? g : 0) * static_cast<std::size_t>(cols);
    const uint64_t wpol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int grp = warp; grp < num_groups; grp += SplitK) {
        const std::size_t w_off = static_cast<std::size_t>(grp) * 16u + static_cast<std::size_t>(t) * 4u;
        const uint4 av = valid_a ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(qa_base + w_off, wpol)
                                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        const uint4 bv = valid_b ? seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(qb_base + w_off, wpol)
                                 : make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
        const float sa = valid_a ? __half2float(__ushort_as_half(__ldg(sa_base + grp))) : 0.0f;
        const float sb = valid_b ? __half2float(__ushort_as_half(__ldg(sb_base + grp))) : 0.0f;
        const uint32_t aw[4] = {av.x, av.y, av.z, av.w};
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
        const __nv_bfloat16* x_grp =
            x_row + static_cast<std::size_t>(grp) * 128u + static_cast<std::size_t>(t) * 32u;

        float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 xv = lx ? __ldg(reinterpret_cast<const uint4*>(x_grp + s * 8))
                                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t af0[4] = {
                i4_pair_to_bf16x2(aw[s]), i4_pair_to_bf16x2(bw[s]),
                i4_pair_to_bf16x2(aw[s] >> 8), i4_pair_to_bf16x2(bw[s] >> 8),
            };
            seppia::kernels::mma_m16n8k16_bf16(gacc, af0, xv.x, xv.y);
            const uint32_t af1[4] = {
                i4_pair_to_bf16x2(aw[s] >> 16), i4_pair_to_bf16x2(bw[s] >> 16),
                i4_pair_to_bf16x2(aw[s] >> 24), i4_pair_to_bf16x2(bw[s] >> 24),
            };
            seppia::kernels::mma_m16n8k16_bf16(gacc, af1, xv.z, xv.w);
        }
        if (valid_a) {
            acc[0] = fmaf(gacc[0], sa, acc[0]);
            acc[1] = fmaf(gacc[1], sa, acc[1]);
        }
        if (valid_b) {
            acc[2] = fmaf(gacc[2], sb, acc[2]);
            acc[3] = fmaf(gacc[3], sb, acc[3]);
        }
    }

    __shared__ float cs[SplitK][8][16];
    cs[warp][2 * t][g] = acc[0];
    cs[warp][2 * t + 1][g] = acc[1];
    cs[warp][2 * t][g + 8] = acc[2];
    cs[warp][2 * t + 1][g + 8] = acc[3];
    __syncthreads();

    if (tid < m * 16) {
        const int mi = tid >> 4;
        const int ri = tid & 15;
        const int out_row = r0 + ri;
        if (out_row < rows) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < SplitK; ++w) sum += cs[w][mi][ri];
            __nv_bfloat16* dst =
                out + static_cast<std::size_t>(mi) * static_cast<std::size_t>(rows) +
                static_cast<std::size_t>(out_row);
            if constexpr (AddToOut) {
                *dst = __float2bfloat16_rn(__bfloat162float(*dst) + sum);
            } else {
                *dst = __float2bfloat16_rn(sum);
            }
        }
    }
}

__global__ void __launch_bounds__(128)
quantize_x_q8_1_dflash2_kernel(const __nv_bfloat16* __restrict__ x, int m, int cols, int nblocks,
                               int32_t* __restrict__ q8_qs, float* __restrict__ q8_d) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = static_cast<int>(blockIdx.x) * 4 + warp;
    const int total = m * nblocks;
    if (idx >= total) return;
    const int mi = idx / nblocks;
    const int b = idx - mi * nblocks;
    const float xf = __bfloat162float(
        x[static_cast<std::size_t>(mi) * static_cast<std::size_t>(cols) +
          static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(lane)]);
    const float amax = warp_max(fabsf(xf));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        q8_qs[static_cast<std::size_t>(idx) * 8u + static_cast<std::size_t>(lane >> 2)] =
            static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) q8_d[idx] = d;
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
q6k_topk_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 8;
    __shared__ float sm_vals[k_warps][M][k_max_top_k];
    __shared__ int32_t sm_ids[k_warps][M][k_max_top_k];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < k_warps * M * top_k; i += 256) {
        const int w_idx = i / (M * top_k);
        const int rem = i - w_idx * (M * top_k);
        const int pm = rem / top_k;
        const int pk = rem - pm * top_k;
        sm_vals[w_idx][pm][pk] = -INFINITY;
        sm_ids[w_idx][pm][pk] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const int half128 = lane >> 4;
    const int odd_quad = (lane >> 3) & 1;
    const int g = lane & 7;
    const int is = g >> 2;
    const int sc_lo_idx = half128 * 8 + is + 2 * odd_quad;
    const int sc_shift = 8 * (sc_lo_idx & 3);
    const int sb_lo = half128 * 4 + odd_quad;
    const int sb_hi = half128 * 4 + odd_quad + 2;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    float kth_val[M];
    int32_t kth_id[M];
#pragma unroll
    for (int mi = 0; mi < M; ++mi) {
        kth_val[mi] = -INFINITY;
        kth_id[mi] = 0x7FFFFFFF;
    }

    const int stride = static_cast<int>(gridDim.x) * k_warps;
    for (int row = static_cast<int>(blockIdx.x) * k_warps + warp; row < valid_vocab;
         row += stride) {
        float acc[M];
#pragma unroll
        for (int mi = 0; mi < M; ++mi) acc[mi] = 0.0f;

        const int phys_row = (row_map != nullptr) ? __ldg(row_map + row) : row;
        const std::size_t row_blk0 =
            static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(nchunks);
        for (int c = 0; c < nchunks; ++c) {
            const std::size_t global_blk = row_blk0 + static_cast<std::size_t>(c);
            uint32_t u0 = 0u, u1 = 0u;
            bool odd = false;
            seppia::kernels::dense::load_q6k_raw_warp<Evict>(w_data, global_blk, wpol, lane, u0,
                                                             u1, odd);
            const uint32_t u0_next = __shfl_down_sync(0xFFFFFFFFu, u0, 1);
            const uint32_t u1_lane0 = __shfl_sync(0xFFFFFFFFu, u1, 0);
            const uint32_t u1_next = __shfl_down_sync(0xFFFFFFFFu, u1, 1);
            const uint32_t u1_lane20 = __shfl_sync(0xFFFFFFFFu, u1, 20);
            const uint32_t vl =
                odd ? __byte_perm(u0, (lane == 31) ? u1_lane0 : u0_next, 0x5432u) : u0;
            const uint32_t u1a = odd ? __byte_perm(u1, u1_next, 0x5432u) : u1;
            const float d = seppia::kernels::quant_f16_to_f32(
                static_cast<uint16_t>(odd ? (u1_lane20 >> 16) : (u1_lane20 & 0xFFFFu)));
            const uint32_t vh = __shfl_sync(0xFFFFFFFFu, u1a, half128 * 8 + g);
            const uint32_t hi2_lo = (odd_quad == 0 ? (vh << 4) : (vh << 2)) & 0x30303030u;
            const uint32_t hi2_hi = (odd_quad == 0 ? vh : (vh >> 2)) & 0x30303030u;
            const int32_t q_lo =
                static_cast<int32_t>(seppia::kernels::dense::q6_sub32_u32((vl & 0x0F0F0F0Fu) | hi2_lo));
            const int32_t q_hi =
                static_cast<int32_t>(seppia::kernels::dense::q6_sub32_u32(((vl >> 4) & 0x0F0F0F0Fu) | hi2_hi));
            const uint32_t sc_lo_w = __shfl_sync(0xFFFFFFFFu, u1a, 16 + (sc_lo_idx >> 2));
            const uint32_t sc_hi_w = __shfl_sync(0xFFFFFFFFu, u1a, 17 + (sc_lo_idx >> 2));
            const float ds_lo =
                d * static_cast<float>(static_cast<int8_t>((sc_lo_w >> sc_shift) & 0xFFu));
            const float ds_hi =
                d * static_cast<float>(static_cast<int8_t>((sc_hi_w >> sc_shift) & 0xFFu));
            const int blk_base = c << 3;
#pragma unroll
            for (int mi = 0; mi < M; ++mi) {
                const std::size_t b_lo =
                    static_cast<std::size_t>(mi) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + sb_lo);
                const std::size_t b_hi =
                    static_cast<std::size_t>(mi) * static_cast<std::size_t>(nblocks) +
                    static_cast<std::size_t>(blk_base + sb_hi);
                const int32_t dp_lo = __dp4a(q_lo, __ldg(q8_qs + b_lo * 8u + g), 0);
                const int32_t dp_hi = __dp4a(q_hi, __ldg(q8_qs + b_hi * 8u + g), 0);
                acc[mi] = fmaf(ds_lo * __ldg(q8_d + b_lo), static_cast<float>(dp_lo), acc[mi]);
                acc[mi] = fmaf(ds_hi * __ldg(q8_d + b_hi), static_cast<float>(dp_hi), acc[mi]);
            }
        }
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {
            const float v = seppia::kernels::common::sanitize_topk_logit(
                __bfloat162float(__float2bfloat16_rn(warp_sum(acc[mi]))));
            if (lane == 0 && seppia::kernels::common::topk_better(v, row, kth_val[mi], kth_id[mi])) {
                seppia::kernels::common::insert_topk_smem(sm_vals[warp][mi], sm_ids[warp][mi],
                                                          top_k, v, row);
                kth_val[mi] = sm_vals[warp][mi][top_k - 1];
                kth_id[mi] = sm_ids[warp][mi][top_k - 1];
            }
        }
    }

    __syncthreads();
    if (tid < M) {
        for (int w_idx = 1; w_idx < k_warps; ++w_idx) {
            for (int pk = 0; pk < top_k; ++pk) {
                const float v = sm_vals[w_idx][tid][pk];
                const int32_t id = sm_ids[w_idx][tid][pk];
                if (seppia::kernels::common::topk_better(v, id, sm_vals[0][tid][top_k - 1],
                                                         sm_ids[0][tid][top_k - 1])) {
                    seppia::kernels::common::insert_topk_smem(sm_vals[0][tid], sm_ids[0][tid],
                                                              top_k, v, id);
                }
            }
        }
    }
    __syncthreads();

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < M * top_k; i += 256) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[0][pm][pk];
        stage_ids[out_idx] = sm_ids[0][pm][pk];
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(128, 8)
q6k_topk_mma_kernel(const uint8_t* __restrict__ w_data, const int32_t* __restrict__ row_map,
                    int cols, int valid_vocab, int top_k, const int32_t* __restrict__ q8_qs,
                    const float* __restrict__ q8_d, float* __restrict__ stage_vals,
                    int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 4;
    constexpr int k_tile_rows = 16;
    // Row stride 68 (4 mod 32) avoids 8-way SMEM bank conflicts across rg=0..7, t=0..3.
    union TileSmem {
        struct {
            uint32_t w[k_tile_rows][68];
            float ds[k_tile_rows][17];
        } q;
        float red[k_warps][M][17];
    };
    __shared__ TileSmem sm;
    __shared__ float sm_vals[M][k_max_top_k];
    __shared__ int32_t sm_ids[M][k_max_top_k];
    __shared__ float sm_kth_val[M];
    __shared__ int32_t sm_kth_id[M];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < M * top_k; i += 128) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        sm_vals[pm][pk] = -INFINITY;
        sm_ids[pm][pk] = 0x7FFFFFFF;
    }
    if (tid < M) {
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int nblocks = cols >> 5;
    const int nchunks = cols >> 8;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int stride = static_cast<int>(gridDim.x) * k_tile_rows;
    for (int r0 = static_cast<int>(blockIdx.x) * k_tile_rows; r0 < valid_vocab; r0 += stride) {
        int phys_rows[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int row = r0 + warp * 4 + k;
            phys_rows[k] = (row < valid_vocab)
                               ? ((row_map != nullptr) ? __ldg(row_map + row) : row)
                               : 0;
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int c = 0; c < nchunks; ++c) {
            uint32_t u0_r[4];
            uint32_t u1_r[4];
            bool odd_r[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const std::size_t global_blk =
                    static_cast<std::size_t>(phys_rows[k]) * static_cast<std::size_t>(nchunks) +
                    static_cast<std::size_t>(c);
                seppia::kernels::dense::load_q6k_raw_warp<Evict>(
                    w_data, global_blk, wpol, lane, u0_r[k], u1_r[k], odd_r[k]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r_local = warp * 4 + k;
                seppia::kernels::dense::unpack_q6k_to_smem(u0_r[k], u1_r[k], odd_r[k], lane,
                                                           sm.q.w[r_local], sm.q.ds[r_local]);
            }
            __syncthreads();

            const int blk_base = c << 3;
#pragma unroll
            for (int ws = 0; ws < 2; ++ws) {
                const int sb = warp * 2 + ws;
                const float xd0 =
                    (2 * t < M) ? __ldg(q8_d + (2 * t) * nblocks + blk_base + sb) : 0.0f;
                const float xd1 =
                    (2 * t + 1 < M) ? __ldg(q8_d + (2 * t + 1) * nblocks + blk_base + sb) : 0.0f;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const uint32_t qa = sm.q.w[rg][sb * 8 + p * 4 + t];
                    const uint32_t qb = sm.q.w[rg + 8][sb * 8 + p * 4 + t];
                    const uint32_t bx =
                        (rg < M)
                            ? static_cast<uint32_t>(__ldg(
                                  q8_qs + (rg * nblocks + blk_base + sb) * 8 + p * 4 + t))
                            : 0u;
                    int32_t d_int[4] = {0, 0, 0, 0};
                    const uint32_t a_op[4] = {qa, qb, 0u, 0u};
                    seppia::kernels::mma_m16n8k32_s8(d_int, a_op, bx, 0u);
                    const float ds_a = sm.q.ds[rg][2 * sb + p];
                    const float ds_b = sm.q.ds[rg + 8][2 * sb + p];
                    acc[0] = fmaf(ds_a * xd0, static_cast<float>(d_int[0]), acc[0]);
                    acc[1] = fmaf(ds_a * xd1, static_cast<float>(d_int[1]), acc[1]);
                    acc[2] = fmaf(ds_b * xd0, static_cast<float>(d_int[2]), acc[2]);
                    acc[3] = fmaf(ds_b * xd1, static_cast<float>(d_int[3]), acc[3]);
                }
            }
            __syncthreads();
        }

        const int m0 = 2 * t;
        const int m1 = 2 * t + 1;
        if (m0 < M) {
            sm.red[warp][m0][rg] = acc[0];
            sm.red[warp][m0][rg + 8] = acc[2];
        }
        if (m1 < M) {
            sm.red[warp][m1][rg] = acc[1];
            sm.red[warp][m1][rg + 8] = acc[3];
        }
        __syncthreads();

        const int pm = tid >> 4;
        const int pr = tid & 15;
        float v = -INFINITY;
        bool pass = false;
        if (pm < M && (r0 + pr) < valid_vocab) {
            const float sum = sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                              sm.red[3][pm][pr];
            v = seppia::kernels::common::sanitize_topk_logit(
                __bfloat162float(__float2bfloat16_rn(sum)));
            pass = seppia::kernels::common::topk_better(v, r0 + pr, sm_kth_val[pm], sm_kth_id[pm]);
        }
        const uint32_t warp_mask = __ballot_sync(0xFFFFFFFFu, pass);
        if (warp_mask != 0u) {
            if (pm < M) sm.red[0][pm][pr] = v;
            __syncwarp();
            if (pr == 0 && pm < M) {
                uint32_t mm = (lane == 0) ? (warp_mask & 0xFFFFu) : (warp_mask >> 16);
                while (mm != 0u) {
                    const int ri = __ffs(static_cast<int>(mm)) - 1;
                    mm &= (mm - 1u);
                    const float cv = sm.red[0][pm][ri];
                    const int cid = r0 + ri;
                    if (seppia::kernels::common::topk_better(cv, cid, sm_kth_val[pm],
                                                             sm_kth_id[pm])) {
                        seppia::kernels::common::insert_topk_smem(sm_vals[pm], sm_ids[pm], top_k,
                                                                  cv, cid);
                        sm_kth_val[pm] = sm_vals[pm][top_k - 1];
                        sm_kth_id[pm] = sm_ids[pm][top_k - 1];
                    }
                }
            }
        }
        __syncthreads();
    }

    const int n_blocks = static_cast<int>(gridDim.x);
    const int blk = static_cast<int>(blockIdx.x);
    for (int i = tid; i < M * top_k; i += 128) {
        const int pm = i / top_k;
        const int pk = i - pm * top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(pm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[pm][pk];
        stage_ids[out_idx] = sm_ids[pm][pk];
    }
}

__global__ void __launch_bounds__(128)
quantize_q8_split_to_int4_g32_kernel(const uint32_t* __restrict__ qs_u32,
                                     const uint16_t* __restrict__ ds_u16, std::size_t total_blocks,
                                     uint32_t* __restrict__ out_qwords,
                                     uint16_t* __restrict__ out_scales_f16) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blk_in_warp = lane >> 2;
    const int t = lane & 3;
    const std::size_t blk = static_cast<std::size_t>(blockIdx.x) * 32u +
                            static_cast<std::size_t>(warp * 8 + blk_in_warp);
    const bool valid = blk < total_blocks;

    uint32_t w_lo = 0u;
    uint32_t w_hi = 0u;
    if (valid) {
        const std::size_t base = blk * 8u + static_cast<std::size_t>(t);
        w_lo = __ldg(qs_u32 + base);
        w_hi = __ldg(qs_u32 + base + 4u);
    }

    int32_t am = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t vl = static_cast<int32_t>(static_cast<int8_t>((w_lo >> (8 * b)) & 0xFFu));
        const int32_t vh = static_cast<int32_t>(static_cast<int8_t>((w_hi >> (8 * b)) & 0xFFu));
        const int32_t al = (vl < 0) ? -vl : vl;
        const int32_t ah = (vh < 0) ? -vh : vh;
        am = max(am, max(al, ah));
    }
    am = max(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = max(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    if (!valid) return;

    const float d_q8 = seppia::kernels::quant_f16_to_f32(__ldg(ds_u16 + blk));
    const __half d_q4_h = __float2half_rn(d_q8 * (static_cast<float>(am) * (1.0f / 7.0f)));
    const float d_q4_q = __half2float(d_q4_h);
    const float inv_ratio =
        (am > 0 && isfinite(d_q4_q) && d_q4_q != 0.0f) ? (d_q8 / d_q4_q) : 0.0f;

    uint32_t packed = 0u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int32_t vl = static_cast<int32_t>(static_cast<int8_t>((w_lo >> (8 * b)) & 0xFFu));
        const int32_t vh = static_cast<int32_t>(static_cast<int8_t>((w_hi >> (8 * b)) & 0xFFu));
        const uint32_t ul = static_cast<uint32_t>(
            max(-7, min(7, __float2int_rn(static_cast<float>(vl) * inv_ratio))) + 8);
        const uint32_t uh = static_cast<uint32_t>(
            max(-7, min(7, __float2int_rn(static_cast<float>(vh) * inv_ratio))) + 8);
        packed |= (ul | (uh << 4)) << (8 * b);
    }
    out_qwords[blk * 4u + static_cast<std::size_t>(t)] = packed;
    if (t == 0) out_scales_f16[blk] = __half_as_ushort(d_q4_h);
}

// w stride 68 (4 mod 32, 16B aligned) and d stride 24 (12 banks mod 32, 16B aligned) avoid SMEM bank conflicts.
struct alignas(16) MmaI4TileStage {
    uint32_t w[16][68];
    uint16_t d[16][24];
};

static_assert(sizeof(MmaI4TileStage) == 5120);
static_assert(alignof(MmaI4TileStage) == 16);
static_assert((offsetof(MmaI4TileStage, d) & 15u) == 0u);

template <int M>
union MmaI4TileSmem {
    MmaI4TileStage q[2];
    float red[4][M][17];
};

template <seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ void mma_i4_cp_stage(MmaI4TileStage& st,
                                                const uint4* __restrict__ q4_u4,
                                                const uint4* __restrict__ d4_u4, int phys_w0,
                                                int phys_w1, int phys_d, int c, int nchunks512,
                                                int warp, int lane, uint64_t wpol) {
    const int sub_r = lane >> 4;
    const int u4_col = lane & 15;
    const std::size_t gb0 =
        static_cast<std::size_t>(phys_w0) * static_cast<std::size_t>(nchunks512) +
        static_cast<std::size_t>(c);
    const std::size_t gb1 =
        static_cast<std::size_t>(phys_w1) * static_cast<std::size_t>(nchunks512) +
        static_cast<std::size_t>(c);
    seppia::kernels::l2::cp_async16<Evict>(
        st.w[warp * 4 + sub_r] + u4_col * 4, q4_u4 + gb0 * 16u + static_cast<std::size_t>(u4_col),
        wpol);
    seppia::kernels::l2::cp_async16<Evict>(
        st.w[warp * 4 + 2 + sub_r] + u4_col * 4,
        q4_u4 + gb1 * 16u + static_cast<std::size_t>(u4_col), wpol);
    if (lane < 8) {
        const int dk = lane >> 1;
        const int dhalf = lane & 1;
        const std::size_t gbd =
            static_cast<std::size_t>(phys_d) * static_cast<std::size_t>(nchunks512) +
            static_cast<std::size_t>(c);
        seppia::kernels::l2::cp_async16<Evict>(&st.d[warp * 4 + dk][dhalf * 8],
                                               d4_u4 + gbd * 2u + static_cast<std::size_t>(dhalf),
                                               wpol);
    }
}

template <int M>
__device__ __forceinline__ void mma_i4_accum_stage(const MmaI4TileStage& st, int blk_base,
                                                   int nblocks, const int32_t* __restrict__ q8_qs,
                                                   const float2* __restrict__ q8_ds, int warp,
                                                   int rg, int t, float (&acc)[4]) {
#pragma unroll
    for (int ws = 0; ws < 4; ++ws) {
        const int sb = warp * 4 + ws;
        const uint32_t raw_a = st.w[rg][sb * 4 + t];
        const uint32_t raw_b = st.w[rg + 8][sb * 4 + t];
        const uint32_t a_op[4] = {
            raw_a & 0x0F0F0F0Fu,
            raw_b & 0x0F0F0F0Fu,
            (raw_a >> 4) & 0x0F0F0F0Fu,
            (raw_b >> 4) & 0x0F0F0F0Fu,
        };
        uint32_t b0 = 0u;
        uint32_t b1 = 0u;
        if (rg < M) {
            const int qoff = (rg * nblocks + blk_base + sb) * 8 + t;
            b0 = static_cast<uint32_t>(__ldg(q8_qs + qoff));
            b1 = static_cast<uint32_t>(__ldg(q8_qs + qoff + 4));
        }
        int32_t d_int[4] = {0, 0, 0, 0};
        seppia::kernels::mma_m16n8k32_s8(d_int, a_op, b0, b1);
        const float d_a = seppia::kernels::quant_f16_to_f32(st.d[rg][sb]);
        const float d_b = seppia::kernels::quant_f16_to_f32(st.d[rg + 8][sb]);
        const float2 xd0 = (2 * t < M) ? __ldg(q8_ds + (2 * t) * nblocks + blk_base + sb)
                                       : make_float2(0.0f, 0.0f);
        const float2 xd1 = (2 * t + 1 < M) ? __ldg(q8_ds + (2 * t + 1) * nblocks + blk_base + sb)
                                           : make_float2(0.0f, 0.0f);
        acc[0] =
            fmaf(d_a * xd0.x, static_cast<float>(d_int[0]), fmaf(-8.0f * d_a, xd0.y, acc[0]));
        acc[1] =
            fmaf(d_a * xd1.x, static_cast<float>(d_int[1]), fmaf(-8.0f * d_a, xd1.y, acc[1]));
        acc[2] =
            fmaf(d_b * xd0.x, static_cast<float>(d_int[2]), fmaf(-8.0f * d_b, xd0.y, acc[2]));
        acc[3] =
            fmaf(d_b * xd1.x, static_cast<float>(d_int[3]), fmaf(-8.0f * d_b, xd1.y, acc[3]));
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
int4_g32_lm_head_topk_kernel(const uint4* __restrict__ q4_u4, const uint4* __restrict__ d4_u4,
                             int cols, int valid_vocab, int top_k,
                             const int32_t* __restrict__ q8_qs, const float2* __restrict__ q8_ds,
                             float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    constexpr int k_tile_rows = 16;

    __shared__ MmaI4TileSmem<M> sm;
    __shared__ float sm_vals[M][k_max_top_k];
    __shared__ int32_t sm_ids[M][k_max_top_k];
    __shared__ float sm_kth_val[M];
    __shared__ int32_t sm_kth_id[M];

    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < M * top_k; i += 128) {
        const int rm = i / top_k;
        const int pk = i - rm * top_k;
        sm_vals[rm][pk] = -INFINITY;
        sm_ids[rm][pk] = 0x7FFFFFFF;
    }
    if (tid < M) {
        sm_kth_val[tid] = -INFINITY;
        sm_kth_id[tid] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int pm = tid >> 4;
    const int pr = tid & 15;
    const int sub_r = lane >> 4;
    const int dk = lane >> 1;
    const int blk = static_cast<int>(blockIdx.x);
    const int n_blocks = static_cast<int>(gridDim.x);
    const int stride = n_blocks * k_tile_rows;
    const int nblocks = cols >> 5;
    const int nchunks512 = cols >> 9;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    for (int r0 = blk * k_tile_rows; r0 < valid_vocab; r0 += stride) {
        const int rw0 = r0 + warp * 4 + sub_r;
        const int rw1 = r0 + warp * 4 + 2 + sub_r;
        const int rd = r0 + warp * 4 + dk;
        const int phys_w0 = (rw0 < valid_vocab) ? rw0 : 0;
        const int phys_w1 = (rw1 < valid_vocab) ? rw1 : 0;
        const int phys_d = (lane < 8 && rd < valid_vocab) ? rd : 0;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        // 2-stage cp.async pipeline keeps up to two 512-K INT4 chunks in flight across sm.q[0..1].
        if (0 < nchunks512) {
            mma_i4_cp_stage<Evict>(sm.q[0], q4_u4, d4_u4, phys_w0, phys_w1, phys_d, 0, nchunks512,
                                   warp, lane, wpol);
            seppia::kernels::cp_async_commit();
            if (1 < nchunks512) {
                mma_i4_cp_stage<Evict>(sm.q[1], q4_u4, d4_u4, phys_w0, phys_w1, phys_d, 1,
                                       nchunks512, warp, lane, wpol);
                seppia::kernels::cp_async_commit();
            }
        }

        int stage = 0;
#pragma unroll 1
        for (int c = 0; c < nchunks512; ++c) {
            if (c + 1 < nchunks512) {
                seppia::kernels::cp_async_wait<1>();
            } else {
                seppia::kernels::cp_async_wait<0>();
            }
            __syncthreads();
            mma_i4_accum_stage<M>(sm.q[stage], c << 4, nblocks, q8_qs, q8_ds, warp, rg, t, acc);
            const int prefetch_c = c + 2;
            if (prefetch_c < nchunks512) {
                __syncthreads();
                mma_i4_cp_stage<Evict>(sm.q[stage], q4_u4, d4_u4, phys_w0, phys_w1, phys_d,
                                       prefetch_c, nchunks512, warp, lane, wpol);
                seppia::kernels::cp_async_commit();
            }
            stage ^= 1;
        }
        __syncthreads();

        const int m0 = 2 * t;
        const int m1 = 2 * t + 1;
        if (m0 < M) {
            sm.red[warp][m0][rg] = acc[0];
            sm.red[warp][m0][rg + 8] = acc[2];
        }
        if (m1 < M) {
            sm.red[warp][m1][rg] = acc[1];
            sm.red[warp][m1][rg + 8] = acc[3];
        }
        __syncthreads();

        float v = -INFINITY;
        bool pass = false;
        if (pm < M && (r0 + pr) < valid_vocab) {
            const float sum = sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] +
                              sm.red[3][pm][pr];
            v = seppia::kernels::common::sanitize_topk_logit(
                __bfloat162float(__float2bfloat16_rn(sum)));
            pass = seppia::kernels::common::topk_better(v, r0 + pr, sm_kth_val[pm], sm_kth_id[pm]);
        }
        const uint32_t warp_mask = __ballot_sync(0xFFFFFFFFu, pass);
        if (warp_mask != 0u) {
            if (pm < M) sm.red[0][pm][pr] = v;
            __syncwarp();
            if (pr == 0 && pm < M) {
                uint32_t mm = (lane == 0) ? (warp_mask & 0xFFFFu) : (warp_mask >> 16);
                while (mm != 0u) {
                    const int ri = __ffs(static_cast<int>(mm)) - 1;
                    mm &= (mm - 1u);
                    const float cv = sm.red[0][pm][ri];
                    const int32_t cid = r0 + ri;
                    if (seppia::kernels::common::topk_better(cv, cid, sm_kth_val[pm],
                                                             sm_kth_id[pm])) {
                        seppia::kernels::common::insert_topk_smem(sm_vals[pm], sm_ids[pm], top_k,
                                                                  cv, cid);
                        sm_kth_val[pm] = sm_vals[pm][top_k - 1];
                        sm_kth_id[pm] = sm_ids[pm][top_k - 1];
                    }
                }
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < M * top_k; i += 128) {
        const int rm = i / top_k;
        const int pk = i - rm * top_k;
        const std::size_t out_idx =
            (static_cast<std::size_t>(rm) * static_cast<std::size_t>(n_blocks) +
             static_cast<std::size_t>(blk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(pk);
        stage_vals[out_idx] = sm_vals[rm][pk];
        stage_ids[out_idx] = sm_ids[rm][pk];
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
void launch_int4_g32_lm_head_topk_m(const uint4* q4_u4, const uint4* d4_u4, int cols,
                                    int valid_vocab, int top_k, int n_blocks,
                                    const int32_t* q8_qs, const float2* q8_ds, float* stage_vals,
                                    int32_t* stage_ids, Stream stream) {
    auto* fn = int4_g32_lm_head_topk_kernel<M, Evict>;
    static cuda::DeviceCache<bool> carveout;
    (void)carveout.get([fn] {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        cudaSharedmemCarveoutMaxShared));
        return true;
    });
    fn<<<static_cast<unsigned>(n_blocks), 128, 0, stream>>>(
        q4_u4, d4_u4, cols, valid_vocab, top_k, q8_qs, q8_ds, stage_vals, stage_ids);
    CUDA_CHECK(cudaGetLastError());
}

template <seppia::kernels::l2::Evict Evict>
void dispatch_int4_g32_lm_head_topk_m(int m, const uint4* q4_u4, const uint4* d4_u4, int cols,
                                      int valid_vocab, int top_k, int n_blocks,
                                      const int32_t* q8_qs, const float2* q8_ds, float* stage_vals,
                                      int32_t* stage_ids, Stream stream) {
    switch (m) {
        case 1:
            launch_int4_g32_lm_head_topk_m<1, Evict>(q4_u4, d4_u4, cols, valid_vocab, top_k,
                                                     n_blocks, q8_qs, q8_ds, stage_vals, stage_ids,
                                                     stream);
            break;
        case 2:
            launch_int4_g32_lm_head_topk_m<2, Evict>(q4_u4, d4_u4, cols, valid_vocab, top_k,
                                                     n_blocks, q8_qs, q8_ds, stage_vals, stage_ids,
                                                     stream);
            break;
        case 3:
            launch_int4_g32_lm_head_topk_m<3, Evict>(q4_u4, d4_u4, cols, valid_vocab, top_k,
                                                     n_blocks, q8_qs, q8_ds, stage_vals, stage_ids,
                                                     stream);
            break;
        case 4:
            launch_int4_g32_lm_head_topk_m<4, Evict>(q4_u4, d4_u4, cols, valid_vocab, top_k,
                                                     n_blocks, q8_qs, q8_ds, stage_vals, stage_ids,
                                                     stream);
            break;
        case 5:
            launch_int4_g32_lm_head_topk_m<5, Evict>(q4_u4, d4_u4, cols, valid_vocab, top_k,
                                                     n_blocks, q8_qs, q8_ds, stage_vals, stage_ids,
                                                     stream);
            break;
        case 6:
            launch_int4_g32_lm_head_topk_m<6, Evict>(q4_u4, d4_u4, cols, valid_vocab, top_k,
                                                     n_blocks, q8_qs, q8_ds, stage_vals, stage_ids,
                                                     stream);
            break;
        case 7:
            launch_int4_g32_lm_head_topk_m<7, Evict>(q4_u4, d4_u4, cols, valid_vocab, top_k,
                                                     n_blocks, q8_qs, q8_ds, stage_vals, stage_ids,
                                                     stream);
            break;
        case 8:
            launch_int4_g32_lm_head_topk_m<8, Evict>(q4_u4, d4_u4, cols, valid_vocab, top_k,
                                                     n_blocks, q8_qs, q8_ds, stage_vals, stage_ids,
                                                     stream);
            break;
        default:
            SEPPIA_CHECK(false, "dflash2::int4_g32_lm_head_topk: m must be in 1..8");
    }
}

__device__ __forceinline__ float fast_tanh_f32(float x) {
    const float ax = fabsf(x);
    const float e = expf(-2.0f * ax);
    return copysignf((1.0f - e) / (1.0f + e), x);
}

__global__ void __launch_bounds__(256)
grouped_conv_add_norm_kernel(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ delta,
                             const __nv_bfloat16* __restrict__ base,
                             const __nv_bfloat16* __restrict__ norm_w,
                             __nv_bfloat16* __restrict__ residual,
                             __nv_bfloat16* __restrict__ h_out, int hidden, int block_size,
                             int taps, int group_size, int num_groups, int delta_row_stride,
                             int delta_side_offset, float rms_norm_eps) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset;

    __shared__ float sm_red[8];

    if (hidden <= 2048 && (hidden & 7) == 0 && (group_size & 7) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(base) |
          reinterpret_cast<std::uintptr_t>(norm_w) | reinterpret_cast<std::uintptr_t>(residual) |
          reinterpret_cast<std::uintptr_t>(h_out)) &
         15u) == 0u) {
        const int col0 = tid * 8;
        float rf[8];
        float ss = 0.0f;
        if (col0 < hidden) {
            const int g = col0 / group_size;
            const auto unpack8 = [](uint4 u, float (&f)[8]) {
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
                f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
                f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
            };
            float bv[8], xv[8], acc[8];
            unpack8(*reinterpret_cast<const uint4*>(base + col0), bv);
            unpack8(*reinterpret_cast<const uint4*>(x + row_off + col0), xv);
            const float d0 = __bfloat162float(d_row[g]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = (bv[i] + d0) * xv[i];
            for (int tap = 1; tap < taps; ++tap) {
                if (pos_in_block >= tap) {
                    const std::size_t prev_off =
                        static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
                    unpack8(*reinterpret_cast<const uint4*>(
                                base + static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                col0),
                            bv);
                    unpack8(*reinterpret_cast<const uint4*>(x + prev_off + col0), xv);
                    const float dt = __bfloat162float(d_row[tap * num_groups + g]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = fmaf(bv[i] + dt, xv[i], acc[i]);
                }
            }
            float cur[8];
            unpack8(*reinterpret_cast<const uint4*>(residual + row_off + col0), cur);
            __nv_bfloat162 out_p[4];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float fin = __bfloat162float(__float2bfloat16_rn(acc[i]));
                const __nv_bfloat16 upd = __float2bfloat16_rn(cur[i] + fin);
                rf[i] = __bfloat162float(upd);
                ss = fmaf(rf[i], rf[i], ss);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                out_p[p] = __floats2bfloat162_rn(rf[2 * p], rf[2 * p + 1]);
            }
            *reinterpret_cast<uint4*>(residual + row_off + col0) =
                *reinterpret_cast<const uint4*>(out_p);
        }
        ss = warp_sum(ss);
        if (lane == 0) sm_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? sm_red[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
            if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(hidden) + rms_norm_eps);
        }
        __syncthreads();
        const float inv = sm_red[0];
        if (col0 < hidden) {
            const uint4 nwu = *reinterpret_cast<const uint4*>(norm_w + col0);
            const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.x));
            const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.y));
            const float2 nw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.z));
            const float2 nw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nwu.w));
            __nv_bfloat162 hp[4];
            hp[0] = __floats2bfloat162_rn(rf[0] * inv * nw0.x, rf[1] * inv * nw0.y);
            hp[1] = __floats2bfloat162_rn(rf[2] * inv * nw1.x, rf[3] * inv * nw1.y);
            hp[2] = __floats2bfloat162_rn(rf[4] * inv * nw2.x, rf[5] * inv * nw2.y);
            hp[3] = __floats2bfloat162_rn(rf[6] * inv * nw3.x, rf[7] * inv * nw3.y);
            *reinterpret_cast<uint4*>(h_out + row_off + col0) = *reinterpret_cast<const uint4*>(hp);
        }
        return;
    }

    float ss = 0.0f;
    for (int col = tid; col < hidden; col += 256) {
        const int g = col / group_size;
        const float coef = __bfloat162float(base[col]) + __bfloat162float(d_row[g]);
        float acc = coef * __bfloat162float(x[row_off + static_cast<std::size_t>(col)]);
        for (int tap = 1; tap < taps; ++tap) {
            if (pos_in_block >= tap) {
                const float c_tap =
                    __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                          static_cast<std::size_t>(col)]) +
                    __bfloat162float(d_row[tap * num_groups + g]);
                const std::size_t prev_off =
                    static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
                acc = fmaf(c_tap, __bfloat162float(x[prev_off + static_cast<std::size_t>(col)]), acc);
            }
        }
        const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
        const float cur = __bfloat162float(residual[row_off + static_cast<std::size_t>(col)]);
        const __nv_bfloat16 updated = __float2bfloat16_rn(cur + __bfloat162float(fin));
        residual[row_off + static_cast<std::size_t>(col)] = updated;
        const float rf = __bfloat162float(updated);
        ss = fmaf(rf, rf, ss);
    }

    ss = warp_sum(ss);
    if (lane == 0) sm_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? sm_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        if (lane == 0) sm_red[0] = rsqrtf(tot / static_cast<float>(hidden) + rms_norm_eps);
    }
    __syncthreads();
    const float inv = sm_red[0];

    for (int col = tid; col < hidden; col += 256) {
        const float rf = __bfloat162float(residual[row_off + static_cast<std::size_t>(col)]);
        const float nw = __bfloat162float(norm_w[col]);
        h_out[row_off + static_cast<std::size_t>(col)] = __float2bfloat16_rn(rf * inv * nw);
    }
}

template <int HeadDim>
__global__ void __launch_bounds__(32)
fused_qkv_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkv,
                           const __nv_bfloat16* __restrict__ q_norm_w,
                           const __nv_bfloat16* __restrict__ k_norm_w,
                           __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                           __nv_bfloat16* __restrict__ v, int q_heads, int kv_heads,
                           float rms_norm_eps, float neg_2_log_theta_over_d,
                           const int64_t* __restrict__ prefix_len_dev, int64_t prefix_len_scalar) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int q_dim = q_heads * HeadDim;
    const int kv_dim = kv_heads * HeadDim;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const __nv_bfloat16* src_row =
        qkv + static_cast<std::size_t>(token) * static_cast<std::size_t>(qkv_stride);

    if (h_idx >= q_heads + kv_heads) {
        const int vh = h_idx - q_heads - kv_heads;
        const __nv_bfloat16* v_src = src_row + q_dim + kv_dim + vh * HeadDim;
        __nv_bfloat16* v_dst =
            v + static_cast<std::size_t>(token) * static_cast<std::size_t>(kv_dim) + vh * HeadDim;
        if constexpr (HeadDim == 128) {
            reinterpret_cast<uint2*>(v_dst)[lane] = reinterpret_cast<const uint2*>(v_src)[lane];
        } else {
            reinterpret_cast<uint32_t*>(v_dst)[lane] =
                reinterpret_cast<const uint32_t*>(v_src)[lane];
        }
        return;
    }

    const bool is_q = h_idx < q_heads;
    const int head = is_q ? h_idx : (h_idx - q_heads);
    const __nv_bfloat16* src = src_row + (is_q ? 0 : q_dim) + head * HeadDim;
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* dst = is_q
        ? (q + static_cast<std::size_t>(token) * static_cast<std::size_t>(q_dim) + head * HeadDim)
        : (k + static_cast<std::size_t>(token) * static_cast<std::size_t>(kv_dim) + head * HeadDim);
    const int64_t pos = (prefix_len_dev != nullptr ? *prefix_len_dev : prefix_len_scalar) +
                        static_cast<int64_t>(token);

    if constexpr (HeadDim == 128) {
        const float a0 = __bfloat162float(src[lane]);
        const float a1 = __bfloat162float(src[lane + 64]);
        const float b0 = __bfloat162float(src[lane + 32]);
        const float b1 = __bfloat162float(src[lane + 96]);
        const float ss = warp_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1))));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(nw[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(nw[lane + 64])));
        const float nb0 = __bfloat162float(__float2bfloat16_rn(b0 * inv * __bfloat162float(nw[lane + 32])));
        const float nb1 = __bfloat162float(__float2bfloat16_rn(b1 * inv * __bfloat162float(nw[lane + 96])));
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 64]);
        apply_neox_rope_pair(nb0, nb1, lane + 32, pos, neg_2_log_theta_over_d, dst[lane + 32],
                             dst[lane + 96]);
    } else {
        const float a0 = __bfloat162float(src[lane]);
        const float a1 = __bfloat162float(src[lane + 32]);
        const float ss = warp_sum(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(nw[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(nw[lane + 32])));
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 32]);
    }
}

template <int HeadDim>
__global__ void __launch_bounds__(32)
fused_kv_norm_rope_store_kernel(const __nv_bfloat16* __restrict__ kv,
                                const __nv_bfloat16* __restrict__ k_norm_w,
                                __nv_bfloat16* __restrict__ k_ring,
                                __nv_bfloat16* __restrict__ v_ring, int kv_heads,
                                float rms_norm_eps, float neg_2_log_theta_over_d,
                                const int64_t* __restrict__ start_pos_dev,
                                int64_t start_pos_scalar, int ring_slots) {
    const int token = static_cast<int>(blockIdx.x);
    const int h_idx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int kv_dim = kv_heads * HeadDim;
    const int64_t pos = (start_pos_dev != nullptr ? *start_pos_dev : start_pos_scalar) +
                        static_cast<int64_t>(token);
    const int64_t slot = pos % static_cast<int64_t>(ring_slots);
    const __nv_bfloat16* src_row =
        kv + static_cast<std::size_t>(token) * static_cast<std::size_t>(2 * kv_dim);

    if (h_idx >= kv_heads) {
        const int vh = h_idx - kv_heads;
        const __nv_bfloat16* v_src = src_row + kv_dim + vh * HeadDim;
        __nv_bfloat16* v_dst =
            v_ring + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) + vh * HeadDim;
        if constexpr (HeadDim == 128) {
            reinterpret_cast<uint2*>(v_dst)[lane] = reinterpret_cast<const uint2*>(v_src)[lane];
        } else {
            reinterpret_cast<uint32_t*>(v_dst)[lane] =
                reinterpret_cast<const uint32_t*>(v_src)[lane];
        }
        return;
    }

    const __nv_bfloat16* src = src_row + h_idx * HeadDim;
    __nv_bfloat16* dst =
        k_ring + static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) + h_idx * HeadDim;
    if constexpr (HeadDim == 128) {
        const float a0 = __bfloat162float(src[lane]);
        const float a1 = __bfloat162float(src[lane + 64]);
        const float b0 = __bfloat162float(src[lane + 32]);
        const float b1 = __bfloat162float(src[lane + 96]);
        const float ss = warp_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(b0, b0, b1 * b1))));
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(k_norm_w[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(k_norm_w[lane + 64])));
        const float nb0 = __bfloat162float(__float2bfloat16_rn(b0 * inv * __bfloat162float(k_norm_w[lane + 32])));
        const float nb1 = __bfloat162float(__float2bfloat16_rn(b1 * inv * __bfloat162float(k_norm_w[lane + 96])));
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 64]);
        apply_neox_rope_pair(nb0, nb1, lane + 32, pos, neg_2_log_theta_over_d, dst[lane + 32],
                             dst[lane + 96]);
    } else {
        const float a0 = __bfloat162float(src[lane]);
        const float a1 = __bfloat162float(src[lane + 32]);
        const float ss = warp_sum(fmaf(a0, a0, a1 * a1));
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_norm_eps);
        const float na0 = __bfloat162float(__float2bfloat16_rn(a0 * inv * __bfloat162float(k_norm_w[lane])));
        const float na1 = __bfloat162float(__float2bfloat16_rn(a1 * inv * __bfloat162float(k_norm_w[lane + 32])));
        apply_neox_rope_pair(na0, na1, lane, pos, neg_2_log_theta_over_d, dst[lane], dst[lane + 32]);
    }
}

__global__ void __launch_bounds__(256)
grouped_conv_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
                    const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out,
                    int hidden, int block_size, int taps, int group_size, int num_groups,
                    int delta_row_stride, int delta_side_offset, bool add_to_out) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= hidden) return;

    const int g = col / group_size;
    const int pos_in_block = row % block_size;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden);
    const __nv_bfloat16* d_row =
        delta + static_cast<std::size_t>(row) * static_cast<std::size_t>(delta_row_stride) +
        delta_side_offset + g;

    float coef = __bfloat162float(base[col]) + __bfloat162float(d_row[0]);
    float acc = coef * __bfloat162float(x[row_off + static_cast<std::size_t>(col)]);

    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float c_tap =
                __bfloat162float(base[static_cast<std::size_t>(tap) * static_cast<std::size_t>(hidden) +
                                      static_cast<std::size_t>(col)]) +
                __bfloat162float(d_row[tap * num_groups]);
            const std::size_t prev_off =
                static_cast<std::size_t>(row - tap) * static_cast<std::size_t>(hidden);
            acc = fmaf(c_tap, __bfloat162float(x[prev_off + static_cast<std::size_t>(col)]), acc);
        }
    }

    const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
    if (add_to_out) {
        const float cur = __bfloat162float(out[row_off + static_cast<std::size_t>(col)]);
        out[row_off + static_cast<std::size_t>(col)] =
            __float2bfloat16_rn(cur + __bfloat162float(fin));
    } else {
        out[row_off + static_cast<std::size_t>(col)] = fin;
    }
}

__global__ void __launch_bounds__(256)
split_qkv_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ q,
                 __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, int q_dim,
                 int kv_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int total = q_dim + 2 * kv_dim;
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= total) return;

    const __nv_bfloat16 val =
        qkv[static_cast<std::size_t>(row) * static_cast<std::size_t>(total) +
            static_cast<std::size_t>(col)];
    if (col < q_dim) {
        q[static_cast<std::size_t>(row) * static_cast<std::size_t>(q_dim) +
          static_cast<std::size_t>(col)] = val;
    } else if (col < q_dim + kv_dim) {
        k[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(col - q_dim)] = val;
    } else {
        v[static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
          static_cast<std::size_t>(col - q_dim - kv_dim)] = val;
    }
}

__global__ void __launch_bounds__(256)
store_ring_kv_kernel(const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
                     __nv_bfloat16* __restrict__ k_ring, __nv_bfloat16* __restrict__ v_ring,
                     int64_t start_pos, int ring_slots, int kv_dim) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= kv_dim) return;

    const int64_t slot = (start_pos + static_cast<int64_t>(row)) % static_cast<int64_t>(ring_slots);
    const std::size_t src =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(kv_dim) +
        static_cast<std::size_t>(col);
    const std::size_t dst =
        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
        static_cast<std::size_t>(col);
    k_ring[dst] = k[src];
    v_ring[dst] = v[src];
}

constexpr int k_attn_tile = 16;
constexpr int k_attn_max_splits = 64;
constexpr int k_attn_max_partial_slots = 8192;

struct AttnScratchDev {
    float* ws_o = nullptr;
    float* ws_ml = nullptr;
};

int current_device_sms() {
    thread_local int cache[16] = {};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 0 && dev < 16 && cache[dev] > 0) return cache[dev];
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    if (dev >= 0 && dev < 16) cache[dev] = sms;
    return sms;
}

AttnScratchDev attn_scratch_for_current_device() {
    constexpr std::size_t k_o_bytes =
        static_cast<std::size_t>(k_attn_max_partial_slots) * 128u * sizeof(float);
    constexpr std::size_t k_ml_bytes =
        static_cast<std::size_t>(k_attn_max_partial_slots) * 2u * sizeof(float);
    static std::mutex mu;
    static std::array<cuda::DeviceBuffer, 16> bufs;
    static std::array<std::atomic<std::byte*>, 16> ptrs{};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    SEPPIA_CHECK(dev >= 0 && dev < static_cast<int>(bufs.size()), "dflash2: invalid CUDA device");
    const auto d = static_cast<std::size_t>(dev);
    std::byte* base = ptrs[d].load(std::memory_order_acquire);
    if (base == nullptr) {
        std::lock_guard<std::mutex> lock(mu);
        base = ptrs[d].load(std::memory_order_relaxed);
        if (base == nullptr) {
            cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
            struct RestoreCaptureMode {
                cudaStreamCaptureMode mode;
                bool active;
                ~RestoreCaptureMode() noexcept {
                    if (active) (void)cudaThreadExchangeStreamCaptureMode(&mode);
                }
            } restore{prev_mode, swapped};
            bufs[d] = cuda::DeviceBuffer(k_o_bytes + k_ml_bytes);
            base = static_cast<std::byte*>(bufs[d].data());
            ptrs[d].store(base, std::memory_order_release);
        }
    }
    return AttnScratchDev{reinterpret_cast<float*>(base),
                          reinterpret_cast<float*>(base + k_o_bytes)};
}

template <int HeadDim, int Warps, bool DirectOut>
__global__ void __launch_bounds__(Warps * 32)
block_attention_mma_kernel(const __nv_bfloat16* __restrict__ q,
                           const __nv_bfloat16* __restrict__ k_blk,
                           const __nv_bfloat16* __restrict__ v_blk,
                           const __nv_bfloat16* __restrict__ k_ring,
                           const __nv_bfloat16* __restrict__ v_ring,
                           __nv_bfloat16* __restrict__ out, float* __restrict__ ws_o,
                           float* __restrict__ ws_ml, int block_size, int q_heads, int kv_heads,
                           const int64_t* __restrict__ prefix_len_dev, int64_t prefix_len_scalar,
                           int ring_slots, int sliding_window, bool is_causal) {
    static_assert(HeadDim == 64 || HeadDim == 128);
    static_assert(Warps == 4 || Warps == 8);
    constexpr int k_threads = Warps * 32;
    constexpr int k_q_tile = Warps * 8;
    constexpr int k_chunks8 = HeadDim / 8;
    constexpr int k_d16 = HeadDim / 16;
    constexpr int k_kv_u4 = k_attn_tile * k_chunks8;
    constexpr float k_scale_log2e = (HeadDim == 128) ? (0.08838834764831845f * 1.4426950408889634f)
                                                     : (0.125f * 1.4426950408889634f);

    union AttnSmem {
        uint16_t qs[k_q_tile * HeadDim];
        struct {
            uint16_t kt[2][k_attn_tile * HeadDim];
            uint16_t vt[2][k_attn_tile * HeadDim];
        } kv;
    };
    __shared__ __align__(16) AttnSmem sm;

    const int split = static_cast<int>(blockIdx.x);
    const int num_splits = static_cast<int>(gridDim.x);
    const int kv_q_idx = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int gqa = q_heads / kv_heads;
    const int queries_per_kv = gqa * block_size;
    const int q_tiles = (queries_per_kv + k_q_tile - 1) / k_q_tile;
    const int kvh = kv_q_idx / q_tiles;
    const int qt = kv_q_idx - kvh * q_tiles;
    const int q_local_base = qt * k_q_tile;
    const int total_queries = q_heads * block_size;
    const int kv_dim = kv_heads * HeadDim;

    const int64_t prefix_len = prefix_len_dev != nullptr ? *prefix_len_dev : prefix_len_scalar;
    int64_t k_min_base = 0;
    if (sliding_window > 0) {
        const int64_t w_lo0 = prefix_len - static_cast<int64_t>(sliding_window - 1);
        if (w_lo0 > k_min_base) k_min_base = w_lo0;
    }
    const int64_t r_lo = prefix_len - static_cast<int64_t>(ring_slots);
    if (r_lo > k_min_base) k_min_base = r_lo;
    const int64_t ctx_count = (prefix_len > k_min_base) ? (prefix_len - k_min_base) : 0;
    const int64_t total_union_k = ctx_count + static_cast<int64_t>(block_size);

    const int64_t tiles_total = (total_union_k + k_attn_tile - 1) / k_attn_tile;
    const int64_t base_t = tiles_total / num_splits;
    const int64_t rem_t = tiles_total - base_t * num_splits;
    const int64_t tile_begin =
        static_cast<int64_t>(split) * base_t + min(static_cast<int64_t>(split), rem_t);
    const int64_t tile_end = tile_begin + base_t + (split < rem_t ? 1 : 0);
    const int64_t split_lo = tile_begin * k_attn_tile;
    const int64_t split_hi = min(tile_end * k_attn_tile, total_union_k);

    if (split_lo >= split_hi) {
        if constexpr (!DirectOut) {
            if (tid < k_q_tile) {
                const int q_idx = q_local_base + tid;
                if (q_idx < queries_per_kv) {
                    const int q_global = kvh * queries_per_kv + q_idx;
                    const std::size_t slot_idx =
                        static_cast<std::size_t>(split) * static_cast<std::size_t>(total_queries) +
                        static_cast<std::size_t>(q_global);
                    *reinterpret_cast<float2*>(ws_ml + slot_idx * 2u) = make_float2(-INFINITY, 0.0f);
                }
            }
        }
        return;
    }

    constexpr int k_q_iters = (k_q_tile * k_chunks8) / k_threads;
    {
        uint4 qv[k_q_iters];
#pragma unroll
        for (int j = 0; j < k_q_iters; ++j) {
            const int idx = tid + k_threads * j;
            const int r = idx / k_chunks8;
            const int piece = idx - r * k_chunks8;
            const int q_idx = q_local_base + r;
            if (q_idx < queries_per_kv) {
                const int qh = kvh * gqa + (q_idx / block_size);
                const int qi = q_idx - (q_idx / block_size) * block_size;
                const std::size_t q_off =
                    (static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_heads) +
                     static_cast<std::size_t>(qh)) *
                        HeadDim +
                    static_cast<std::size_t>(piece) * 8u;
                qv[j] = *reinterpret_cast<const uint4*>(q + q_off);
            } else {
                qv[j] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (int j = 0; j < k_q_iters; ++j) {
            const int idx = tid + k_threads * j;
            const int r = idx / k_chunks8;
            const int piece = idx - r * k_chunks8;
            *reinterpret_cast<uint4*>(
                &sm.qs[seppia::kernels::swizzle_chunk<k_chunks8>(r, piece)]) = qv[j];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gl = lane >> 2;
    const int t = lane & 3;
    const int lm = lane >> 3;
    const int lr = lane & 7;

    uint32_t qb[k_d16][2];
#pragma unroll
    for (int s = 0; s < k_d16; ++s) {
        seppia::kernels::ldmatrix_x2(
            qb[s], &sm.qs[seppia::kernels::swizzle_chunk<k_chunks8>(warp * 8 + lr,
                                                                    2 * s + (lm & 1))]);
    }
    __syncthreads();

    int rel_lo[2];
    int rel_hi[2];
    bool q_valid[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int q_idx = q_local_base + warp * 8 + 2 * t + e;
        q_valid[e] = (q_idx < queries_per_kv);
        if (q_valid[e]) {
            const int qi = q_idx - (q_idx / block_size) * block_size;
            int64_t k_min_q = k_min_base;
            if (sliding_window > 0) {
                const int64_t w_lo = prefix_len + static_cast<int64_t>(qi) -
                                     static_cast<int64_t>(sliding_window - 1);
                if (w_lo > k_min_q) k_min_q = w_lo;
            }
            const int64_t t_lo = min(ctx_count, k_min_q - k_min_base);
            const int64_t t_hi =
                ctx_count +
                (is_causal ? static_cast<int64_t>(qi + 1) : static_cast<int64_t>(block_size));
            const int64_t qlo = max(t_lo, split_lo);
            const int64_t qhi = min(t_hi, split_hi);
            if (qlo < qhi) {
                rel_lo[e] = static_cast<int>(qlo - split_lo);
                rel_hi[e] = static_cast<int>(qhi - split_lo);
            } else {
                rel_lo[e] = 1;
                rel_hi[e] = 0;
            }
        } else {
            rel_lo[e] = 1;
            rel_hi[e] = 0;
        }
    }

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    float oacc[k_d16][4];
#pragma unroll
    for (int d = 0; d < k_d16; ++d) {
        oacc[d][0] = 0.0f;
        oacc[d][1] = 0.0f;
        oacc[d][2] = 0.0f;
        oacc[d][3] = 0.0f;
    }

    auto wrap_slot = [&](int s) {
        while (s >= ring_slots) s -= ring_slots;
        return s;
    };

    auto issue_kv = [&](int stage, int64_t t0, int slot_t0) {
        if constexpr (k_threads <= k_kv_u4) {
            constexpr int k_iters = k_kv_u4 / k_threads;
#pragma unroll
            for (int j = 0; j < k_iters; ++j) {
                const int idx = tid + k_threads * j;
                const int key_local = idx / k_chunks8;
                const int piece = idx - key_local * k_chunks8;
                const int64_t key = t0 + key_local;
                const bool live = key < split_hi;
                const __nv_bfloat16* k_src = k_blk;
                const __nv_bfloat16* v_src = v_blk;
                if (live) {
                    if (key < ctx_count) {
                        const int slot = wrap_slot(slot_t0 + key_local);
                        const std::size_t off =
                            static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                            static_cast<std::size_t>(kvh) * HeadDim +
                            static_cast<std::size_t>(piece) * 8u;
                        k_src = k_ring + off;
                        v_src = v_ring + off;
                    } else {
                        const std::size_t bi = static_cast<std::size_t>(key - ctx_count);
                        const std::size_t off = bi * static_cast<std::size_t>(kv_dim) +
                                                static_cast<std::size_t>(kvh) * HeadDim +
                                                static_cast<std::size_t>(piece) * 8u;
                        k_src = k_blk + off;
                        v_src = v_blk + off;
                    }
                }
                const int sm_idx = seppia::kernels::swizzle_chunk<k_chunks8>(key_local, piece);
                seppia::kernels::cp_async16(&sm.kv.kt[stage][sm_idx], k_src, live ? 16 : 0);
                seppia::kernels::cp_async16(&sm.kv.vt[stage][sm_idx], v_src, live ? 16 : 0);
            }
        } else {
            const bool is_v = tid >= k_kv_u4;
            const int idx = is_v ? (tid - k_kv_u4) : tid;
            const int key_local = idx / k_chunks8;
            const int piece = idx - key_local * k_chunks8;
            const int64_t key = t0 + key_local;
            const bool live = key < split_hi;
            const __nv_bfloat16* src = is_v ? v_blk : k_blk;
            if (live) {
                if (key < ctx_count) {
                    const int slot = wrap_slot(slot_t0 + key_local);
                    const std::size_t off =
                        static_cast<std::size_t>(slot) * static_cast<std::size_t>(kv_dim) +
                        static_cast<std::size_t>(kvh) * HeadDim +
                        static_cast<std::size_t>(piece) * 8u;
                    src = (is_v ? v_ring : k_ring) + off;
                } else {
                    const std::size_t bi = static_cast<std::size_t>(key - ctx_count);
                    const std::size_t off = bi * static_cast<std::size_t>(kv_dim) +
                                            static_cast<std::size_t>(kvh) * HeadDim +
                                            static_cast<std::size_t>(piece) * 8u;
                    src = (is_v ? v_blk : k_blk) + off;
                }
            }
            const int sm_idx = seppia::kernels::swizzle_chunk<k_chunks8>(key_local, piece);
            uint16_t* dst = is_v ? &sm.kv.vt[stage][sm_idx] : &sm.kv.kt[stage][sm_idx];
            seppia::kernels::cp_async16(dst, src, live ? 16 : 0);
        }
        seppia::kernels::cp_async_commit();
    };

    auto compute_tile = [&](int buf, int tile_rel) {
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < k_d16; ++s) {
            uint32_t a[4];
            seppia::kernels::ldmatrix_x4(
                a, &sm.kv.kt[buf][seppia::kernels::swizzle_chunk<k_chunks8>(8 * (lm & 1) + lr,
                                                                            2 * s + (lm >> 1))]);
            seppia::kernels::mma_m16n8k16_bf16(sc, a, qb[s]);
        }

        float alpha[2];
        uint16_t pb16[2][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int k0 = tile_rel + gl;
            const int k1 = k0 + 8;
            const bool v0 = (k0 >= rel_lo[e]) && (k0 < rel_hi[e]);
            const bool v1 = (k1 >= rel_lo[e]) && (k1 < rel_hi[e]);
            const float x0 = v0 ? (sc[e] * k_scale_log2e) : -INFINITY;
            const float x1 = v1 ? (sc[2 + e] * k_scale_log2e) : -INFINITY;
            float mt = fmaxf(x0, x1);
#pragma unroll
            for (int sh = 4; sh < 32; sh <<= 1) {
                mt = fmaxf(mt, __shfl_xor_sync(0xFFFFFFFFu, mt, sh));
            }
            const float m_new = fmaxf(m_run[e], mt);
            alpha[e] = (m_new == m_run[e])
                           ? 1.0f
                           : ((m_run[e] == -INFINITY)
                                  ? 0.0f
                                  : seppia::kernels::ex2_approx_ftz(m_run[e] - m_new));
            pb16[e][0] = seppia::kernels::f32_to_bf16_bits(
                v0 ? seppia::kernels::ex2_approx_ftz(x0 - m_new) : 0.0f);
            pb16[e][1] = seppia::kernels::f32_to_bf16_bits(
                v1 ? seppia::kernels::ex2_approx_ftz(x1 - m_new) : 0.0f);
            float ps = seppia::kernels::bf16_bits_to_f32(pb16[e][0]) +
                       seppia::kernels::bf16_bits_to_f32(pb16[e][1]);
#pragma unroll
            for (int sh = 4; sh < 32; sh <<= 1) {
                ps += __shfl_xor_sync(0xFFFFFFFFu, ps, sh);
            }
            l_run[e] = fmaf(l_run[e], alpha[e], ps);
            m_run[e] = m_new;
        }

        const uint32_t p0 =
            static_cast<uint32_t>(pb16[0][0]) | (static_cast<uint32_t>(pb16[1][0]) << 16);
        const uint32_t p1 =
            static_cast<uint32_t>(pb16[0][1]) | (static_cast<uint32_t>(pb16[1][1]) << 16);
        const uint32_t pf[2] = {seppia::kernels::movmatrix_x1(p0),
                                seppia::kernels::movmatrix_x1(p1)};

        const bool rescale = __any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f);
#pragma unroll
        for (int d = 0; d < k_d16; ++d) {
            if (rescale) {
                oacc[d][0] *= alpha[0];
                oacc[d][1] *= alpha[1];
                oacc[d][2] *= alpha[0];
                oacc[d][3] *= alpha[1];
            }
            uint32_t a[4];
            seppia::kernels::ldmatrix_x4_trans(
                a, &sm.kv.vt[buf][seppia::kernels::swizzle_chunk<k_chunks8>(8 * (lm >> 1) + lr,
                                                                            2 * d + (lm & 1))]);
            seppia::kernels::mma_m16n8k16_bf16(oacc[d], a, pf);
        }
    };

    int slot_t0 = static_cast<int>((k_min_base + split_lo) % static_cast<int64_t>(ring_slots));
    issue_kv(0, split_lo, slot_t0);
    int step = 0;
    for (int64_t t0 = split_lo; t0 < split_hi; t0 += k_attn_tile, ++step) {
        const int cur = step & 1;
        const bool has_next = (t0 + k_attn_tile) < split_hi;
        if (has_next) {
            slot_t0 = wrap_slot(slot_t0 + k_attn_tile);
            issue_kv(cur ^ 1, t0 + k_attn_tile, slot_t0);
            seppia::kernels::cp_async_wait<1>();
        } else {
            seppia::kernels::cp_async_wait<0>();
        }
        __syncthreads();
        compute_tile(cur, static_cast<int>(t0 - split_lo));
        if (has_next) __syncthreads();
    }

    auto emit_query = [&](int e, bool valid, float m_val, float l_val) {
        if (!valid) return;
        const int q_idx = q_local_base + warp * 8 + 2 * t + e;
        if constexpr (DirectOut) {
            const int qh = kvh * gqa + (q_idx / block_size);
            const int qi = q_idx - (q_idx / block_size) * block_size;
            const float inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            __nv_bfloat16* dst =
                out + (static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_heads) +
                       static_cast<std::size_t>(qh)) *
                          HeadDim;
#pragma unroll
            for (int d = 0; d < k_d16; ++d) {
                const float v0 = (e == 0) ? oacc[d][0] : oacc[d][1];
                const float v1 = (e == 0) ? oacc[d][2] : oacc[d][3];
                dst[16 * d + gl] = __float2bfloat16_rn(v0 * inv);
                dst[16 * d + gl + 8] = __float2bfloat16_rn(v1 * inv);
            }
        } else {
            const int q_global = kvh * queries_per_kv + q_idx;
            const std::size_t slot_idx =
                static_cast<std::size_t>(split) * static_cast<std::size_t>(total_queries) +
                static_cast<std::size_t>(q_global);
            if (m_val != -INFINITY) {
                float* dst_o = ws_o + slot_idx * HeadDim;
#pragma unroll
                for (int d = 0; d < k_d16; ++d) {
                    dst_o[16 * d + gl] = (e == 0) ? oacc[d][0] : oacc[d][1];
                    dst_o[16 * d + gl + 8] = (e == 0) ? oacc[d][2] : oacc[d][3];
                }
            }
            if (gl == 0) {
                *reinterpret_cast<float2*>(ws_ml + slot_idx * 2u) = make_float2(m_val, l_val);
            }
        }
    };
    emit_query(0, q_valid[0], m_run[0], l_run[0]);
    emit_query(1, q_valid[1], m_run[1], l_run[1]);
}

template <int HeadDim>
__global__ void __launch_bounds__(HeadDim)
block_attention_combine_kernel(const float* __restrict__ ws_o, const float* __restrict__ ws_ml,
                               int num_splits, int block_size, int q_heads, int kv_heads,
                               __nv_bfloat16* __restrict__ out) {
    __shared__ float sh_m[2];
    __shared__ float sh_l[2];
    __shared__ float sh_f[k_attn_max_splits];

    const int q_global = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const int warp = d >> 5;
    const int lane = d & 31;
    const int total_queries = q_heads * block_size;

    float mc = -INFINITY;
    float lc = 0.0f;
    if (d < num_splits) {
        const std::size_t idx =
            static_cast<std::size_t>(d) * static_cast<std::size_t>(total_queries) +
            static_cast<std::size_t>(q_global);
        const float2 ml = *reinterpret_cast<const float2*>(ws_ml + idx * 2u);
        mc = ml.x;
        lc = ml.y;
    }
    if (warp < 2) {
        const float wm = warp_max(mc);
        if (lane == 0) sh_m[warp] = wm;
    }
    __syncthreads();
    const float m_all = fmaxf(sh_m[0], sh_m[1]);
    if (warp < 2) {
        const float fc = (d < num_splits && mc != -INFINITY && lc > 0.0f)
                             ? seppia::kernels::ex2_approx_ftz(mc - m_all)
                             : 0.0f;
        if (d < k_attn_max_splits) sh_f[d] = fc;
        const float wl = warp_sum(lc * fc);
        if (lane == 0) sh_l[warp] = wl;
    }
    __syncthreads();
    const float l_all = sh_l[0] + sh_l[1];

    float o = 0.0f;
    for (int c = 0; c < num_splits; ++c) {
        const float w = sh_f[c];
        if (w != 0.0f) {
            const std::size_t idx =
                static_cast<std::size_t>(c) * static_cast<std::size_t>(total_queries) +
                static_cast<std::size_t>(q_global);
            o = fmaf(ws_o[idx * HeadDim + d], w, o);
        }
    }
    const int gqa = q_heads / kv_heads;
    const int queries_per_kv = gqa * block_size;
    const int kvh = q_global / queries_per_kv;
    const int q_in_kv = q_global - kvh * queries_per_kv;
    const int qh = kvh * gqa + (q_in_kv / block_size);
    const int qi = q_in_kv - (q_in_kv / block_size) * block_size;
    const std::size_t out_off =
        (static_cast<std::size_t>(qi) * static_cast<std::size_t>(q_heads) +
         static_cast<std::size_t>(qh)) *
            HeadDim +
        static_cast<std::size_t>(d);
    out[out_off] = __float2bfloat16_rn(l_all > 0.0f ? (o / l_all) : 0.0f);
}

template <int HeadDim>
void launch_block_attention_mma(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                                const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                                const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size,
                                int q_heads, int kv_heads, const int64_t* prefix_len_dev,
                                int64_t prefix_len, int ring_slots, int sliding_window,
                                bool is_causal, Stream stream) {
    const int gqa = q_heads / kv_heads;
    const int queries_per_kv = gqa * block_size;
    const bool use_8_warps = queries_per_kv > 32;
    const int q_tile = use_8_warps ? 64 : 32;
    const int q_tiles = (queries_per_kv + q_tile - 1) / q_tile;
    const int base_ctas = kv_heads * q_tiles;
    const int total_queries = q_heads * block_size;

    int max_ctx = (sliding_window > 0 && sliding_window < ring_slots) ? sliding_window : ring_slots;
    if (prefix_len_dev == nullptr && prefix_len < max_ctx) {
        max_ctx = static_cast<int>(prefix_len);
    }
    const int max_k = max_ctx + block_size;
    const int sms = current_device_sms();
    const int target_ctas = sms > 0 ? sms : 74;
    const int want_splits = std::max(1, (target_ctas + base_ctas - 1) / base_ctas);
    const int max_by_k = std::max(1, (max_k + 47) / 48);
    const int max_by_buf = std::max(1, k_attn_max_partial_slots / total_queries);
    const int num_splits = std::min({want_splits, max_by_k, max_by_buf, k_attn_max_splits});

    const dim3 grid(static_cast<unsigned>(num_splits), static_cast<unsigned>(base_ctas));
    if (num_splits == 1) {
        if (use_8_warps) {
            block_attention_mma_kernel<HeadDim, 8, true><<<grid, 256, 0, stream>>>(
                q, k_blk, v_blk, k_ring, v_ring, out, nullptr, nullptr, block_size, q_heads,
                kv_heads, prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal);
        } else {
            block_attention_mma_kernel<HeadDim, 4, true><<<grid, 128, 0, stream>>>(
                q, k_blk, v_blk, k_ring, v_ring, out, nullptr, nullptr, block_size, q_heads,
                kv_heads, prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal);
        }
        return;
    }

    const AttnScratchDev ws = attn_scratch_for_current_device();
    if (use_8_warps) {
        block_attention_mma_kernel<HeadDim, 8, false><<<grid, 256, 0, stream>>>(
            q, k_blk, v_blk, k_ring, v_ring, out, ws.ws_o, ws.ws_ml, block_size, q_heads, kv_heads,
            prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal);
    } else {
        block_attention_mma_kernel<HeadDim, 4, false><<<grid, 128, 0, stream>>>(
            q, k_blk, v_blk, k_ring, v_ring, out, ws.ws_o, ws.ws_ml, block_size, q_heads, kv_heads,
            prefix_len_dev, prefix_len, ring_slots, sliding_window, is_causal);
    }
    CUDA_CHECK(cudaGetLastError());
    block_attention_combine_kernel<HeadDim>
        <<<static_cast<unsigned>(total_queries), HeadDim, 0, stream>>>(
            ws.ws_o, ws.ws_ml, num_splits, block_size, q_heads, kv_heads, out);
}

template <int U>
__device__ __forceinline__ void warp_extract_topk(float (&vals)[U], int32_t (&ids)[U], int top_k,
                                                  int lane, float* dst_vals, int32_t* dst_ids) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
        vals[u] = seppia::kernels::common::sanitize_topk_logit(vals[u]);
    }
    for (int r = 0; r < top_k; ++r) {
        float my_v = vals[0];
        int32_t my_i = ids[0];
        int best_u = 0;
#pragma unroll
        for (int u = 1; u < U; ++u) {
            if (seppia::kernels::common::topk_better(vals[u], ids[u], my_v, my_i)) {
                my_v = vals[u];
                my_i = ids[u];
                best_u = u;
            }
        }
        float bv = my_v;
        int32_t bi = my_i;
        seppia::kernels::common::warp_argmax_id(bv, bi);
        if (lane == 0) {
            dst_vals[r] = bv;
            dst_ids[r] = bi;
        }
        const uint32_t match =
            __ballot_sync(0xFFFFFFFFu, bi != 0x7FFFFFFF && my_i == bi && my_v == bv);
        if (match != 0u && (__ffs(static_cast<int>(match)) - 1) == lane) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (u == best_u) {
                    vals[u] = -INFINITY;
                    ids[u] = 0x7FFFFFFF;
                }
            }
        }
    }
}

__device__ __forceinline__ void block_seed_topk_1024(float (&vals)[4], int32_t (&ids)[4], int tid,
                                                     int top_k, float* sm_vals, int32_t* sm_ids,
                                                     float* sm_wvals, int32_t* sm_wids,
                                                     float* sm_kth_val, int32_t* sm_kth_id) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    warp_extract_topk<4>(vals, ids, top_k, lane, sm_wvals + warp * top_k, sm_wids + warp * top_k);
    __syncthreads();
    if (warp == 0) {
        const int n_cand = 8 * top_k;
        if (n_cand <= 128) {
            float cv[4];
            int32_t ci[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int p = u * 32 + lane;
                cv[u] = (p < n_cand) ? sm_wvals[p] : -INFINITY;
                ci[u] = (p < n_cand) ? sm_wids[p] : 0x7FFFFFFF;
            }
            warp_extract_topk<4>(cv, ci, top_k, lane, sm_vals, sm_ids);
        } else {
            float cv[8];
            int32_t ci[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int p = u * 32 + lane;
                cv[u] = (p < n_cand) ? sm_wvals[p] : -INFINITY;
                ci[u] = (p < n_cand) ? sm_wids[p] : 0x7FFFFFFF;
            }
            warp_extract_topk<8>(cv, ci, top_k, lane, sm_vals, sm_ids);
        }
        if (lane == 0) {
            *sm_kth_val = sm_vals[top_k - 1];
            *sm_kth_id = sm_ids[top_k - 1];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void merge_smem_tile4(const float (&vals)[4], const int32_t (&ids)[4],
                                                 const bool (&pass)[4], int local_cnt, int tid,
                                                 int top_k, float* sm_vals, int32_t* sm_ids,
                                                 float* sm_cvals, int32_t* sm_cids, int* sm_count,
                                                 float* sm_kth_val, int32_t* sm_kth_id) {
    if (!__syncthreads_or(local_cnt > 0)) return;
    if (local_cnt > 0) {
        int slot = atomicAdd(sm_count, local_cnt);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (pass[u]) {
                sm_cvals[slot] = vals[u];
                sm_cids[slot] = ids[u];
                ++slot;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int n = *sm_count;
        for (int i = 0; i < n; ++i) {
            seppia::kernels::common::insert_topk_smem(sm_vals, sm_ids, top_k, sm_cvals[i],
                                                      sm_cids[i]);
        }
        *sm_kth_val = sm_vals[top_k - 1];
        *sm_kth_id = sm_ids[top_k - 1];
        *sm_count = 0;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256)
topk_stage1_kernel(const float* __restrict__ logits, int valid_vocab, int row_stride, int top_k,
                   float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    const int chunk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const int chunk_len = (valid_vocab + k_topk_chunks - 1) / k_topk_chunks;
    const int begin = chunk * chunk_len;
    const int end = (begin + chunk_len < valid_vocab) ? (begin + chunk_len) : valid_vocab;

    __shared__ float sm_vals[k_max_top_k];
    __shared__ int32_t sm_ids[k_max_top_k];
    __shared__ float sm_cvals[1024];
    __shared__ int32_t sm_cids[1024];
    __shared__ int sm_count;
    __shared__ float sm_kth_val;
    __shared__ int32_t sm_kth_id;

    if (tid == 0) sm_count = 0;

    const float* row_ptr = logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_stride);
    float svals[4];
    int32_t sids[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int idx = begin + u * 256 + tid;
        const bool in_bounds = (idx < end);
        svals[u] = in_bounds ? seppia::kernels::common::sanitize_topk_logit(__ldg(row_ptr + idx))
                             : -INFINITY;
        sids[u] = in_bounds ? idx : 0x7FFFFFFF;
    }
    block_seed_topk_1024(svals, sids, tid, top_k, sm_vals, sm_ids, sm_cvals, sm_cids, &sm_kth_val,
                         &sm_kth_id);

    for (int base = begin + 1024; base < end; base += 1024) {
        const float kth_v = sm_kth_val;
        const int32_t kth_i = sm_kth_id;
        float vals[4];
        int32_t ids[4];
        bool pass[4];
        int local_cnt = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = base + u * 256 + tid;
            const bool in_bounds = idx < end;
            const float v =
                in_bounds ? seppia::kernels::common::sanitize_topk_logit(__ldg(row_ptr + idx))
                          : -INFINITY;
            const bool p = in_bounds && seppia::kernels::common::topk_better(v, idx, kth_v, kth_i);
            vals[u] = v;
            ids[u] = idx;
            pass[u] = p;
            local_cnt += p ? 1 : 0;
        }
        merge_smem_tile4(vals, ids, pass, local_cnt, tid, top_k, sm_vals, sm_ids, sm_cvals,
                         sm_cids, &sm_count, &sm_kth_val, &sm_kth_id);
    }

    if (tid < top_k) {
        const std::size_t out_idx =
            (static_cast<std::size_t>(row) * k_topk_chunks + static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        stage_vals[out_idx] = sm_vals[tid];
        stage_ids[out_idx] = sm_ids[tid];
    }
}

__global__ void __launch_bounds__(256)
topk_stage2_kernel(const float* __restrict__ stage_vals, const int32_t* __restrict__ stage_ids,
                   int num_chunks, int top_k, float output_multiplier, float pre_softcap,
                   int32_t* __restrict__ cand_ids_out, float* __restrict__ unary_logits_out) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int total = num_chunks * top_k;

    __shared__ float sm_vals[k_max_top_k];
    __shared__ int32_t sm_ids[k_max_top_k];
    __shared__ float sm_cvals[1024];
    __shared__ int32_t sm_cids[1024];
    __shared__ int sm_count;
    __shared__ float sm_kth_val;
    __shared__ int32_t sm_kth_id;

    if (tid == 0) sm_count = 0;

    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(total);
    float svals[4];
    int32_t sids[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int i = u * 256 + tid;
        const bool in_bounds = (i < total);
        const int32_t id = in_bounds ? __ldg(stage_ids + row_off + static_cast<std::size_t>(i))
                                     : 0x7FFFFFFF;
        const bool valid = in_bounds && (id != 0x7FFFFFFF);
        svals[u] = valid ? seppia::kernels::common::sanitize_topk_logit(
                               __ldg(stage_vals + row_off + static_cast<std::size_t>(i)))
                         : -INFINITY;
        sids[u] = valid ? id : 0x7FFFFFFF;
    }
    block_seed_topk_1024(svals, sids, tid, top_k, sm_vals, sm_ids, sm_cvals, sm_cids, &sm_kth_val,
                         &sm_kth_id);

    for (int base = 1024; base < total; base += 1024) {
        const float kth_v = sm_kth_val;
        const int32_t kth_i = sm_kth_id;
        float vals[4];
        int32_t ids[4];
        bool pass[4];
        int local_cnt = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = base + u * 256 + tid;
            const bool in_bounds = i < total;
            const int32_t id = in_bounds ? __ldg(stage_ids + row_off + static_cast<std::size_t>(i))
                                         : 0x7FFFFFFF;
            const bool valid = in_bounds && (id != 0x7FFFFFFF);
            const float v = valid ? seppia::kernels::common::sanitize_topk_logit(
                                        __ldg(stage_vals + row_off + static_cast<std::size_t>(i)))
                                  : -INFINITY;
            const bool p = valid && seppia::kernels::common::topk_better(v, id, kth_v, kth_i);
            vals[u] = v;
            ids[u] = id;
            pass[u] = p;
            local_cnt += p ? 1 : 0;
        }
        merge_smem_tile4(vals, ids, pass, local_cnt, tid, top_k, sm_vals, sm_ids, sm_cvals,
                         sm_cids, &sm_count, &sm_kth_val, &sm_kth_id);
    }

    if (tid < top_k) {
        float v = sm_vals[tid] * output_multiplier;
        if (pre_softcap > 0.0f) v = pre_softcap * fast_tanh_f32(v / pre_softcap);
        const std::size_t out_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        cand_ids_out[out_idx] = sm_ids[tid];
        unary_logits_out[out_idx] = v;
    }
}

// Unswizzles [m0|s2, m3|s0, m1|s3, m2|s1] sign-magnitude words to two's-complement int8x4; nz prevents -0 byte carry.
__device__ __forceinline__ uint32_t i8_sm_word_to_i8x4(uint32_t word) {
    const uint32_t mags = __byte_perm(word, 0u, 0x1320u) & 0x7F7F7F7Fu;
    const uint32_t nz = (mags + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t signs = __byte_perm(word, 0u, 0x2031u) & nz;
    const uint32_t sbit = signs >> 7;
    const uint32_t mask = signs | (signs - sbit);
    return (mags ^ mask) + sbit;
}

enum class CodebookFmt : uint8_t { bf16, int8, int4 };

template <CodebookFmt Fmt>
__device__ __forceinline__ float read_codebook(const void* data, const void* scales, int32_t row,
                                               int col, int rank) {
    if constexpr (Fmt == CodebookFmt::int4) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const uint16_t*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 3) +
            static_cast<std::size_t>(col >> 3);
        const int q = static_cast<int>((qw[word_idx] >> ((col & 7) * 4)) & 0x0Fu) - 8;
        const std::size_t g_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 7) +
            static_cast<std::size_t>(col >> 7);
        return static_cast<float>(q) * __half2float(__ushort_as_half(sc[g_idx]));
    } else if constexpr (Fmt == CodebookFmt::int8) {
        const auto* qw = static_cast<const uint32_t*>(data);
        const auto* sc = static_cast<const float*>(scales);
        const std::size_t word_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank >> 2) +
            static_cast<std::size_t>(col >> 2);
        const uint32_t unpacked = i8_sm_word_to_i8x4(qw[word_idx]);
        const int8_t v = static_cast<int8_t>((unpacked >> ((col & 3) * 8)) & 0xFFu);
        return static_cast<float>(v) * sc[row];
    } else {
        const std::size_t idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(rank) +
            static_cast<std::size_t>(col);
        const auto* b = static_cast<const __nv_bfloat16*>(data);
        return __bfloat162float(b[idx]);
    }
}

template <CodebookFmt Fmt>
__global__ void __launch_bounds__(256, 1)
selector_walk_kernel(const int32_t* __restrict__ cand_ids, const float* __restrict__ unary_logits,
                     const __nv_bfloat16* __restrict__ h_sel, const void* __restrict__ pred_data,
                     const void* __restrict__ pred_scales, const void* __restrict__ succ_data,
                     const void* __restrict__ succ_scales, const int32_t* __restrict__ anchor_dev,
                     int32_t anchor_scalar, const float* __restrict__ temp_dev, float temp_scalar,
                     int slots, int top_k, int rank, float post_softcap,
                     int32_t* __restrict__ draft_tokens_out, int32_t* __restrict__ draft_count_out,
                     float* __restrict__ draft_confidences_out, float conf_threshold) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sm_ph[k_max_selector_rank];
    __shared__ float sm_scores[k_max_top_k];
    __shared__ int32_t sm_pred_tok;

    if (tid == 0) {
        sm_pred_tok = anchor_dev != nullptr ? *anchor_dev : anchor_scalar;
    }

    for (int slot = 0; slot < slots; ++slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const std::size_t h_off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(rank);

        for (int r = tid; r < rank; r += 256) {
            const float pv = read_codebook<Fmt>(pred_data, pred_scales, pred_tok, r, rank);
            const float hv = __bfloat162float(h_sel[h_off + static_cast<std::size_t>(r)]);
            sm_ph[r] = pv * hv;
        }
        __syncthreads();

        const std::size_t c_base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(top_k);
        for (int c = warp; c < top_k; c += 8) {
            const int32_t cand_tok = cand_ids[c_base + static_cast<std::size_t>(c)];
            float acc = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                acc = fmaf(sm_ph[r],
                           read_codebook<Fmt>(succ_data, succ_scales, cand_tok, r, rank), acc);
            }
            const float dot = warp_sum(acc);
            if (lane == 0) {
                float s = unary_logits[c_base + static_cast<std::size_t>(c)] + dot;
                if (post_softcap > 0.0f) s = post_softcap * tanhf(s / post_softcap);
                sm_scores[c] = s;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_idx = 0;
            float best_val = -INFINITY;
            for (int c = 0; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v != v) {
                    best_idx = c;
                    best_val = v;
                    break;
                }
                if (c == 0 || v > best_val) {
                    best_val = v;
                    best_idx = c;
                }
            }
            const int32_t chosen = cand_ids[c_base + static_cast<std::size_t>(best_idx)];
            draft_tokens_out[slot] = chosen;
            sm_pred_tok = chosen;
            if (draft_confidences_out != nullptr) {
                const float temperature = temp_dev != nullptr ? *temp_dev : temp_scalar;
                const float inv_t =
                    (temperature > 0.0f) ? (1.0f / fmaxf(temperature, 1e-6f)) : 1.0f;
                float sum_p = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    sum_p += expf((sm_scores[c] - best_val) * inv_t);
                }
                const float max_prob = (sum_p > 0.0f && sum_p == sum_p) ? (1.0f / sum_p) : 0.0f;
                draft_confidences_out[slot] =
                    (conf_threshold > 0.0f) ? ((max_prob > conf_threshold) ? 1.0f : 0.0f) : max_prob;
            }
        }
    }

    if (tid == 0 && draft_count_out != nullptr) *draft_count_out = slots;
}

}

void set_params(DeviceParams* params_dev, int32_t anchor_token, const int32_t* anchor_dev,
                int32_t mask_token_id, int block_size, int64_t prefix_len, float temperature,
                uint64_t seed, Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2::set_params: invalid arguments");
    set_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev, mask_token_id,
                                            block_size, prefix_len, temperature, seed);
    CUDA_CHECK(cudaGetLastError());
}

void set_commit_pos(DeviceParams* params_dev, int64_t commit_start_pos, Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && commit_start_pos >= 0,
                 "dflash2::set_commit_pos: invalid arguments");
    set_commit_pos_kernel<<<1, 32, 0, stream>>>(params_dev, commit_start_pos);
    CUDA_CHECK(cudaGetLastError());
}

void set_advance_params(DeviceParams* params_dev, int32_t anchor_token,
                        const int32_t* anchor_dev, int32_t mask_token_id, int block_size,
                        int64_t commit_start_pos, int64_t prefix_len, float temperature,
                        uint64_t seed, Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && block_size >= 2 && block_size <= k_max_block_size &&
                     commit_start_pos >= 0,
                 "dflash2::set_advance_params: invalid arguments");
    set_advance_params_kernel<<<1, 32, 0, stream>>>(params_dev, anchor_token, anchor_dev,
                                                    mask_token_id, block_size, commit_start_pos,
                                                    prefix_len, temperature, seed);
    CUDA_CHECK(cudaGetLastError());
}

bool supports_int4_gemv(const weights::Dense& w, int m) noexcept {
    return m >= 1 && m <= 8 && w.format == weights::DenseFormat::int4 && w.group_elems == 128 &&
           w.zeros == nullptr && w.row_map == nullptr && w.rows > 0 && w.cols > 0 &&
           (w.cols % 128) == 0;
}

void quantize_int4_g128(const __nv_bfloat16* w_bf16, int rows, int cols, uint32_t* out_qwords,
                        uint16_t* out_scales_f16, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(w_bf16 != nullptr && out_qwords != nullptr && out_scales_f16 != nullptr,
                 "dflash2::quantize_int4_g128: null pointer");
    SEPPIA_CHECK(cols > 0 && (cols % 128) == 0,
                 "dflash2::quantize_int4_g128: cols must be positive multiple of 128");
    const int total_groups = rows * (cols >> 7);
    const dim3 grid(static_cast<unsigned>((total_groups + 3) / 4));
    quantize_int4_g128_kernel<<<grid, 128, 0, stream>>>(w_bf16, rows, cols, out_qwords,
                                                        out_scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void int4_gemv_bf16(const __nv_bfloat16* x, int m, const weights::Dense& w, __nv_bfloat16* out,
                    bool add_to_out, Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && w.scales != nullptr && out != nullptr,
                 "dflash2::int4_gemv_bf16: null pointer");
    SEPPIA_CHECK(supports_int4_gemv(w, m), "dflash2::int4_gemv_bf16: unsupported shape or format");
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16));
    const auto* qw = static_cast<const uint32_t*>(w.data);
    const auto* sc = static_cast<const uint16_t*>(w.scales);
    const bool use_sk8 = (w.rows <= 512) && ((w.cols >> 7) >= 8);
    if (use_sk8) {
        if (add_to_out) {
            int4_gemv_bf16_kernel<8, true><<<grid, 256, 0, stream>>>(x, m, qw, sc, w.rows, w.cols, out);
        } else {
            int4_gemv_bf16_kernel<8, false><<<grid, 256, 0, stream>>>(x, m, qw, sc, w.rows, w.cols, out);
        }
    } else {
        if (add_to_out) {
            int4_gemv_bf16_kernel<4, true><<<grid, 128, 0, stream>>>(x, m, qw, sc, w.rows, w.cols, out);
        } else {
            int4_gemv_bf16_kernel<4, false><<<grid, 128, 0, stream>>>(x, m, qw, sc, w.rows, w.cols, out);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool supports_q6k_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= 8 && top_k >= 1 && top_k <= k_max_top_k &&
           w.format == weights::DenseFormat::q6_k && w.rows > 0 && w.cols > 0 &&
           (w.cols % 256) == 0 &&
           (w.data == nullptr || (reinterpret_cast<std::uintptr_t>(w.data) & 3u) == 0u);
}

void q6k_lm_head_topk(const __nv_bfloat16* x, int m, int k, const weights::Dense& w,
                      int valid_vocab, int top_k, int32_t* q8_qs_ws, float* q8_d_ws,
                      float* stage_vals, int32_t* stage_ids, Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && w.data != nullptr && q8_qs_ws != nullptr && q8_d_ws != nullptr &&
                     stage_vals != nullptr && stage_ids != nullptr,
                 "dflash2::q6k_lm_head_topk: null pointer");
    SEPPIA_CHECK(supports_q6k_lm_head_topk(w, m, top_k) && k == w.cols &&
                     valid_vocab >= top_k && valid_vocab <= w.rows,
                 "dflash2::q6k_lm_head_topk: invalid shape or format");
    const int nblocks = k >> 5;
    const dim3 qgrid(static_cast<unsigned>((m * nblocks + 3) / 4));
    quantize_x_q8_1_dflash2_kernel<<<qgrid, 128, 0, stream>>>(x, m, k, nblocks, q8_qs_ws, q8_d_ws);
    CUDA_CHECK(cudaGetLastError());

    const int n_blocks = q6k_topk_blocks(valid_vocab);
    const dim3 grid(static_cast<unsigned>(n_blocks));
    const auto* w_bytes = static_cast<const uint8_t*>(w.data);
    auto launch = [&](auto mc) {
        constexpr int MM = std::decay_t<decltype(mc)>::value;
        if constexpr (MM >= 4) {
            q6k_topk_mma_kernel<MM, seppia::kernels::l2::Evict::first><<<grid, 128, 0, stream>>>(
                w_bytes, w.row_map, k, valid_vocab, top_k, q8_qs_ws, q8_d_ws, stage_vals,
                stage_ids);
        } else {
            q6k_topk_kernel<MM, seppia::kernels::l2::Evict::first><<<grid, 256, 0, stream>>>(
                w_bytes, w.row_map, k, valid_vocab, top_k, q8_qs_ws, q8_d_ws, stage_vals,
                stage_ids);
        }
    };
    switch (m) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: SEPPIA_CHECK(false, "dflash2::q6k_lm_head_topk: m must be in 1..8");
    }
    CUDA_CHECK(cudaGetLastError());
}

bool supports_int4_g32_lm_head_topk(const weights::Dense& w, int m, int top_k) noexcept {
    return m >= 1 && m <= 8 && top_k >= 1 && top_k <= k_max_top_k &&
           w.format == weights::DenseFormat::int4 && w.group_elems == 32 && w.data != nullptr &&
           w.scales != nullptr && w.zeros == nullptr && w.row_map == nullptr && w.rows > 0 &&
           w.cols > 0 && (w.cols % 512) == 0 && (w.cols >> 5) <= 512 &&
           (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u &&
           (reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u;
}

void quantize_q8_split_to_int4_g32(const weights::Dense& src_q8, uint32_t* out_qwords,
                                   uint16_t* out_scales_f16, Stream stream) {
    if (src_q8.rows <= 0) return;
    SEPPIA_CHECK(src_q8.format == weights::DenseFormat::q8_0 && src_q8.data != nullptr &&
                     src_q8.scales != nullptr && src_q8.row_map == nullptr,
                 "dflash2::quantize_q8_split_to_int4_g32: requires split q8_0 without row_map");
    SEPPIA_CHECK(out_qwords != nullptr && out_scales_f16 != nullptr,
                 "dflash2::quantize_q8_split_to_int4_g32: null output pointer");
    SEPPIA_CHECK(src_q8.cols > 0 && (src_q8.cols % 32) == 0,
                 "dflash2::quantize_q8_split_to_int4_g32: cols must be positive multiple of 32");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(src_q8.data) & 3u) == 0u &&
                     (reinterpret_cast<std::uintptr_t>(src_q8.scales) & 1u) == 0u,
                 "dflash2::quantize_q8_split_to_int4_g32: misaligned input");
    const std::size_t total_blocks =
        static_cast<std::size_t>(src_q8.rows) * static_cast<std::size_t>(src_q8.cols >> 5);
    const std::size_t grid_blocks = (total_blocks + 31u) / 32u;
    quantize_q8_split_to_int4_g32_kernel<<<static_cast<unsigned>(grid_blocks), 128, 0, stream>>>(
        static_cast<const uint32_t*>(src_q8.data), static_cast<const uint16_t*>(src_q8.scales),
        total_blocks, out_qwords, out_scales_f16);
    CUDA_CHECK(cudaGetLastError());
}

void int4_g32_lm_head_topk(const __nv_bfloat16* x, int m, int k, const weights::Dense& w,
                           int valid_vocab, int top_k, float* stage_vals, int32_t* stage_ids,
                           const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    if (m <= 0) return;
    SEPPIA_CHECK(x != nullptr && stage_vals != nullptr && stage_ids != nullptr,
                 "dflash2::int4_g32_lm_head_topk: null pointer");
    SEPPIA_CHECK(supports_int4_g32_lm_head_topk(w, m, top_k) && k == w.cols,
                 "dflash2::int4_g32_lm_head_topk: unsupported shape or format");
    const int eff_valid = (valid_vocab == 0) ? w.rows : valid_vocab;
    SEPPIA_CHECK(eff_valid >= top_k && eff_valid <= w.rows,
                 "dflash2::int4_g32_lm_head_topk: invalid valid_vocab");
    seppia::kernels::dense::prepare_q8_1(x, m, k, true, stream);
    const seppia::kernels::dense::Q8Scratch q8 = seppia::kernels::dense::q8_1_scratch();
    const int n_blocks = int4_g32_topk_blocks(eff_valid, facts.sms);
    const auto* q4_u4 = static_cast<const uint4*>(w.data);
    const auto* d4_u4 = static_cast<const uint4*>(w.scales);
    const auto* q8_ds = reinterpret_cast<const float2*>(q8.ds);
#if SEPPIA_L2_HINTS
    if ((paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first) {
        dispatch_int4_g32_lm_head_topk_m<seppia::kernels::l2::Evict::first>(
            m, q4_u4, d4_u4, k, eff_valid, top_k, n_blocks, q8.qs, q8_ds, stage_vals, stage_ids,
            stream);
        return;
    }
#else
    (void)paths;
#endif
    dispatch_int4_g32_lm_head_topk_m<seppia::kernels::l2::Evict::none>(
        m, q4_u4, d4_u4, k, eff_valid, top_k, n_blocks, q8.qs, q8_ds, stage_vals, stage_ids,
        stream);
}

void grouped_conv_add_norm(const __nv_bfloat16* x, const __nv_bfloat16* delta,
                           const __nv_bfloat16* base, const __nv_bfloat16* norm_w,
                           __nv_bfloat16* residual, __nv_bfloat16* h_out, int tokens, int hidden,
                           int block_size, int taps, int group_size, int delta_row_stride,
                           int delta_side_offset, float rms_norm_eps, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && norm_w != nullptr &&
                     residual != nullptr && h_out != nullptr,
                 "dflash2::grouped_conv_add_norm: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv_add_norm: invalid shape");
    const int num_groups = hidden / group_size;
    grouped_conv_add_norm_kernel<<<static_cast<unsigned>(tokens), 256, 0, stream>>>(
        x, delta, base, norm_w, residual, h_out, hidden, block_size, taps, group_size, num_groups,
        delta_row_stride, delta_side_offset, rms_norm_eps);
    CUDA_CHECK(cudaGetLastError());
}

void fused_qkv_norm_rope(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w,
                         const __nv_bfloat16* k_norm_w, __nv_bfloat16* q, __nv_bfloat16* k,
                         __nv_bfloat16* v, int tokens, int q_heads, int kv_heads, int head_dim,
                         float rms_norm_eps, float rope_theta, const int64_t* prefix_len_dev,
                         int64_t prefix_len, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(qkv != nullptr && q_norm_w != nullptr && k_norm_w != nullptr && q != nullptr &&
                     k != nullptr && v != nullptr,
                 "dflash2::fused_qkv_norm_rope: null pointer");
    SEPPIA_CHECK(q_heads > 0 && kv_heads > 0 && rope_theta > 1.0f,
                 "dflash2::fused_qkv_norm_rope: invalid shape");
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(q_heads + 2 * kv_heads));
    if (head_dim == 128) {
        fused_qkv_norm_rope_kernel<128><<<grid, 32, 0, stream>>>(
            qkv, q_norm_w, k_norm_w, q, k, v, q_heads, kv_heads, rms_norm_eps,
            neg_2_log_theta_over_d, prefix_len_dev, prefix_len);
    } else if (head_dim == 64) {
        fused_qkv_norm_rope_kernel<64><<<grid, 32, 0, stream>>>(
            qkv, q_norm_w, k_norm_w, q, k, v, q_heads, kv_heads, rms_norm_eps,
            neg_2_log_theta_over_d, prefix_len_dev, prefix_len);
    } else {
        throw std::invalid_argument("dflash2::fused_qkv_norm_rope: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void fused_kv_norm_rope_store(const __nv_bfloat16* kv, const __nv_bfloat16* k_norm_w,
                              __nv_bfloat16* k_ring, __nv_bfloat16* v_ring, int tokens,
                              int kv_heads, int head_dim, float rms_norm_eps, float rope_theta,
                              const int64_t* start_pos_dev, int64_t start_pos, int ring_slots,
                              Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(kv != nullptr && k_norm_w != nullptr && k_ring != nullptr && v_ring != nullptr,
                 "dflash2::fused_kv_norm_rope_store: null pointer");
    SEPPIA_CHECK(kv_heads > 0 && ring_slots > 0 && rope_theta > 1.0f,
                 "dflash2::fused_kv_norm_rope_store: invalid shape");
    const float neg_2_log_theta_over_d =
        static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                           static_cast<double>(head_dim));
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(2 * kv_heads));
    if (head_dim == 128) {
        fused_kv_norm_rope_store_kernel<128><<<grid, 32, 0, stream>>>(
            kv, k_norm_w, k_ring, v_ring, kv_heads, rms_norm_eps, neg_2_log_theta_over_d,
            start_pos_dev, start_pos, ring_slots);
    } else if (head_dim == 64) {
        fused_kv_norm_rope_store_kernel<64><<<grid, 32, 0, stream>>>(
            kv, k_norm_w, k_ring, v_ring, kv_heads, rms_norm_eps, neg_2_log_theta_over_d,
            start_pos_dev, start_pos, ring_slots);
    } else {
        throw std::invalid_argument("dflash2::fused_kv_norm_rope_store: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void override_draft_tokens(DeviceParams* params_dev, const int32_t* host_tokens, int count,
                           Stream stream) {
    SEPPIA_CHECK(params_dev != nullptr && count >= 0 && count <= k_max_block_size,
                 "dflash2::override_draft_tokens: invalid arguments");
    DraftTokenPack pack{};
    for (int i = 0; i < count; ++i) pack.tokens[i] = host_tokens[i];
    override_draft_tokens_kernel<<<1, 32, 0, stream>>>(params_dev, pack, count);
    CUDA_CHECK(cudaGetLastError());
}

void grouped_conv(const __nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* base,
                  __nv_bfloat16* out, int tokens, int hidden, int block_size, int taps,
                  int group_size, int delta_row_stride, int delta_side_offset, bool add_to_out,
                  Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && delta != nullptr && base != nullptr && out != nullptr,
                 "dflash2::grouped_conv: null pointer");
    SEPPIA_CHECK(hidden > 0 && block_size > 0 && taps >= 1 && group_size > 0 &&
                     (hidden % group_size) == 0,
                 "dflash2::grouped_conv: invalid shape");
    const int num_groups = hidden / group_size;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((hidden + 255) / 256));
    grouped_conv_kernel<<<grid, 256, 0, stream>>>(x, delta, base, out, hidden, block_size, taps,
                                                  group_size, num_groups, delta_row_stride,
                                                  delta_side_offset, add_to_out);
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
               int tokens, int q_dim, int kv_dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(qkv != nullptr && q != nullptr && k != nullptr && v != nullptr,
                 "dflash2::split_qkv: null pointer");
    const int total = q_dim + 2 * kv_dim;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((total + 255) / 256));
    split_qkv_kernel<<<grid, 256, 0, stream>>>(qkv, q, k, v, q_dim, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void split_kv(const __nv_bfloat16* kv, __nv_bfloat16* k, __nv_bfloat16* v, int tokens, int kv_dim,
              Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(kv != nullptr && k != nullptr && v != nullptr, "dflash2::split_kv: null pointer");
    const int total = 2 * kv_dim;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((total + 255) / 256));
    split_qkv_kernel<<<grid, 256, 0, stream>>>(kv, nullptr, k, v, 0, kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void store_ring_kv(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* k_ring,
                   __nv_bfloat16* v_ring, int tokens, int64_t start_pos, int ring_slots,
                   int kv_dim, Stream stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(k != nullptr && v != nullptr && k_ring != nullptr && v_ring != nullptr &&
                     ring_slots > 0 && kv_dim > 0,
                 "dflash2::store_ring_kv: invalid arguments");
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>((kv_dim + 255) / 256));
    store_ring_kv_kernel<<<grid, 256, 0, stream>>>(k, v, k_ring, v_ring, start_pos, ring_slots,
                                                   kv_dim);
    CUDA_CHECK(cudaGetLastError());
}

void block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                     const __nv_bfloat16* v_blk, const __nv_bfloat16* k_ring,
                     const __nv_bfloat16* v_ring, __nv_bfloat16* out, int block_size, int q_heads,
                     int kv_heads, int head_dim, const int64_t* prefix_len_dev, int64_t prefix_len,
                     int ring_slots, int sliding_window, bool is_causal, Stream stream) {
    SEPPIA_CHECK(q != nullptr && k_blk != nullptr && v_blk != nullptr && k_ring != nullptr &&
                     v_ring != nullptr && out != nullptr,
                 "dflash2::block_attention: null pointer");
    SEPPIA_CHECK(block_size > 0 && q_heads > 0 && kv_heads > 0 && (q_heads % kv_heads) == 0 &&
                     ring_slots > 0,
                 "dflash2::block_attention: invalid shape");
    SEPPIA_CHECK(((reinterpret_cast<std::uintptr_t>(q) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(k_blk) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(v_blk) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(k_ring) & 15u) == 0u) &&
                     ((reinterpret_cast<std::uintptr_t>(v_ring) & 15u) == 0u),
                 "dflash2::block_attention: Q/K/V pointers must be 16B-aligned");
    if (head_dim == 128) {
        launch_block_attention_mma<128>(q, k_blk, v_blk, k_ring, v_ring, out, block_size, q_heads,
                                        kv_heads, prefix_len_dev, prefix_len, ring_slots,
                                        sliding_window, is_causal, stream);
    } else if (head_dim == 64) {
        launch_block_attention_mma<64>(q, k_blk, v_blk, k_ring, v_ring, out, block_size, q_heads,
                                       kv_heads, prefix_len_dev, prefix_len, ring_slots,
                                       sliding_window, is_causal, stream);
    } else {
        throw std::invalid_argument("dflash2::block_attention: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}

void topk_merge(const float* stage_vals, const int32_t* stage_ids, int rows, int num_chunks,
                int top_k, float output_multiplier, float pre_softcap, int32_t* cand_ids_out,
                float* unary_logits_out, Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(stage_vals != nullptr && stage_ids != nullptr && cand_ids_out != nullptr &&
                     unary_logits_out != nullptr,
                 "dflash2::topk_merge: null pointer");
    SEPPIA_CHECK(num_chunks >= 1 && top_k >= 1 && top_k <= k_max_top_k,
                 "dflash2::topk_merge: invalid shape");
    topk_stage2_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
        stage_vals, stage_ids, num_chunks, top_k, output_multiplier, pre_softcap, cand_ids_out,
        unary_logits_out);
    CUDA_CHECK(cudaGetLastError());
}

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream) {
    if (rows <= 0) return;
    SEPPIA_CHECK(logits != nullptr && stage_vals != nullptr && stage_ids != nullptr &&
                     cand_ids_out != nullptr && unary_logits_out != nullptr,
                 "dflash2::topk_candidates: null pointer");
    SEPPIA_CHECK(valid_vocab >= top_k && row_stride >= valid_vocab && top_k >= 1 &&
                     top_k <= k_max_top_k,
                 "dflash2::topk_candidates: invalid shape");
    const dim3 grid1(static_cast<unsigned>(k_topk_chunks), static_cast<unsigned>(rows));
    topk_stage1_kernel<<<grid1, 256, 0, stream>>>(logits, valid_vocab, row_stride, top_k,
                                                  stage_vals, stage_ids);
    CUDA_CHECK(cudaGetLastError());
    topk_merge(stage_vals, stage_ids, rows, k_topk_chunks, top_k, output_multiplier, pre_softcap,
               cand_ids_out, unary_logits_out, stream);
}

void selector_walk(const int32_t* cand_ids, const float* unary_logits, const __nv_bfloat16* h_sel,
                   const weights::Dense& pred_codebook, const weights::Dense& succ_codebook,
                   const int32_t* anchor_dev, int32_t anchor_token, const float* temperature_dev,
                   float temperature, const uint64_t* seed_dev, uint64_t seed, int slots,
                   int top_k, int rank, float post_softcap, int32_t* draft_tokens_out,
                   int32_t* draft_count_out, float* draft_confidences_out, float conf_threshold,
                   Stream stream) {
    (void)seed_dev;
    (void)seed;
    SEPPIA_CHECK(cand_ids != nullptr && unary_logits != nullptr && h_sel != nullptr &&
                     pred_codebook.data != nullptr && succ_codebook.data != nullptr &&
                     draft_tokens_out != nullptr,
                 "dflash2::selector_walk: null pointer");
    SEPPIA_CHECK(slots >= 1 && top_k >= 1 && top_k <= k_max_top_k && rank >= 1 &&
                     rank <= k_max_selector_rank,
                 "dflash2::selector_walk: invalid shape");
    SEPPIA_CHECK(pred_codebook.format == succ_codebook.format,
                 "dflash2::selector_walk: codebook formats must match");
    if (pred_codebook.format == weights::DenseFormat::int4) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr &&
                         pred_codebook.group_elems == 128 && succ_codebook.group_elems == 128 &&
                         (rank % 128) == 0,
                     "dflash2::selector_walk: int4 codebooks require group-128 scales");
        selector_walk_kernel<CodebookFmt::int4><<<1, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, pred_codebook.scales,
            succ_codebook.data, succ_codebook.scales, anchor_dev, anchor_token, temperature_dev,
            temperature, slots, top_k, rank, post_softcap, draft_tokens_out, draft_count_out,
            draft_confidences_out, conf_threshold);
    } else if (pred_codebook.format == weights::DenseFormat::int8) {
        SEPPIA_CHECK(pred_codebook.scales != nullptr && succ_codebook.scales != nullptr,
                     "dflash2::selector_walk: int8 codebooks require scales");
        selector_walk_kernel<CodebookFmt::int8><<<1, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, pred_codebook.scales,
            succ_codebook.data, succ_codebook.scales, anchor_dev, anchor_token, temperature_dev,
            temperature, slots, top_k, rank, post_softcap, draft_tokens_out, draft_count_out,
            draft_confidences_out, conf_threshold);
    } else if (pred_codebook.format == weights::DenseFormat::bf16) {
        selector_walk_kernel<CodebookFmt::bf16><<<1, 256, 0, stream>>>(
            cand_ids, unary_logits, h_sel, pred_codebook.data, nullptr, succ_codebook.data,
            nullptr, anchor_dev, anchor_token, temperature_dev, temperature, slots, top_k, rank,
            post_softcap, draft_tokens_out, draft_count_out, draft_confidences_out, conf_threshold);
    } else {
        throw std::invalid_argument("dflash2::selector_walk: unsupported codebook format");
    }
    CUDA_CHECK(cudaGetLastError());
}

}
