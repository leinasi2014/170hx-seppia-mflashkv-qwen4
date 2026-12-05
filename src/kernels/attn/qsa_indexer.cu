#include "kernels/attn/common.cuh"
#include "kernels/attn/gqa_qsa.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_append_nw = 4;
constexpr int k_append_nt = k_append_nw * 32;
constexpr int k_score_nw = 8;
constexpr int k_score_nt = k_score_nw * 32;
constexpr int k_score_blocks_per_warp = 4;
constexpr int k_score_blocks_per_cta = k_score_nw * k_score_blocks_per_warp;
constexpr int k_score_tc_nw = 4;
constexpr int k_score_tc_nt = k_score_tc_nw * 32;
constexpr int k_score_tc_bm = 16;
constexpr int k_score_tc_bn = 64;
constexpr int k_score_tc_dch = k_qsa_head_dim / 8;
constexpr int k_topk_nt = 256;
constexpr int k_max_qsa_heads = 16;

__global__ void __launch_bounds__(k_append_nt)
qsa_append_blocks_kernel(const uint16_t* __restrict__ k_raw,
                         const float* __restrict__ k_norm_weight, float norm_eps, int rotary_dim,
                         float neg_2_log_theta_over_d, int compress_ratio, int tokens,
                         int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                         const float* __restrict__ k_raw_tail, uint8_t* __restrict__ k_pool_fp8) {
    __shared__ float s_vec[k_append_nw][k_qsa_head_dim];

    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t b_start = p0 / compress_ratio;
    const int64_t b_end = (p0 + tokens) / compress_ratio;
    const int64_t b = b_start + static_cast<int64_t>(blockIdx.x) * k_append_nw + warp;
    if (b >= b_end) return;

    float mu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < compress_ratio; ++i) {
        const int64_t t = b * compress_ratio + i;
        if (t < p0) {
            const int slot = static_cast<int>(t % compress_ratio);
            const float4 v = *reinterpret_cast<const float4*>(
                k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane);
            mu[0] += v.x;
            mu[1] += v.y;
            mu[2] += v.z;
            mu[3] += v.w;
        } else {
            float v[4];
            load_bf16x4(k_raw + static_cast<std::size_t>(t - p0) * k_qsa_head_dim + 4 * lane, v);
#pragma unroll
            for (int e = 0; e < 4; ++e) mu[e] += v[e];
        }
    }

    const float inv_r = __fdividef(1.0f, static_cast<float>(compress_ratio));
#pragma unroll
    for (int e = 0; e < 4; ++e) mu[e] *= inv_r;

    if (k_norm_weight != nullptr) {
        const float ss = warp_reduce_sum(
            fmaf(mu[0], mu[0], fmaf(mu[1], mu[1], fmaf(mu[2], mu[2], mu[3] * mu[3]))));
        const float rs = rsqrtf(fmaf(ss, 1.0f / static_cast<float>(k_qsa_head_dim), norm_eps));
        const float4 w = *reinterpret_cast<const float4*>(k_norm_weight + 4 * lane);
        mu[0] *= rs * w.x;
        mu[1] *= rs * w.y;
        mu[2] *= rs * w.z;
        mu[3] *= rs * w.w;
    }

    if (rotary_dim > 0) {
        *reinterpret_cast<float4*>(&s_vec[warp][4 * lane]) =
            make_float4(mu[0], mu[1], mu[2], mu[3]);
        __syncwarp();

        const int half_rot = rotary_dim >> 1;
        const float block_pos = static_cast<float>(b * compress_ratio);
        // Cody-Waite 2*pi reduction before __sincosf avoids libm local-memory stack spills.
        constexpr float k_inv_two_pi = 0.15915494309189533577f;
        constexpr float k_two_pi_hi = 6.28318500518798828125f;
        constexpr float k_two_pi_lo = 3.019915982909033e-7f;
        for (int pair = lane; pair < half_rot; pair += 32) {
            const float inv_freq = __expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
            const float angle = block_pos * inv_freq;
            const float turns = rintf(angle * k_inv_two_pi);
            const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
            float s = 0.0f;
            float c = 0.0f;
            __sincosf(rem, &s, &c);
            const float x0 = s_vec[warp][pair];
            const float x1 = s_vec[warp][pair + half_rot];
            s_vec[warp][pair] = fmaf(x0, c, -x1 * s);
            s_vec[warp][pair + half_rot] = fmaf(x0, s, x1 * c);
        }
        __syncwarp();

        const float4 r = *reinterpret_cast<const float4*>(&s_vec[warp][4 * lane]);
        mu[0] = r.x;
        mu[1] = r.y;
        mu[2] = r.z;
        mu[3] = r.w;
    }

    *reinterpret_cast<uint32_t*>(
        k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(mu[0], mu[1], mu[2], mu[3]);
}

__global__ void __launch_bounds__(32)
qsa_save_tail_kernel(const uint16_t* __restrict__ k_raw, int compress_ratio, int tokens,
                     int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                     float* __restrict__ k_raw_tail, float* __restrict__ k_raw_tail_snap) {
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    if (k_raw_tail_snap != nullptr) {
        const std::size_t tail_elems = static_cast<std::size_t>(compress_ratio) * k_qsa_head_dim;
        int slot = static_cast<int>(p0 % compress_ratio);
        for (int s = 0; s < tokens; ++s) {
            if (slot + 1 < compress_ratio) {
                float v[4];
                load_bf16x4(k_raw + static_cast<std::size_t>(s) * k_qsa_head_dim + 4 * lane, v);
                *reinterpret_cast<float4*>(
                    k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
                    make_float4(v[0], v[1], v[2], v[3]);
            }
            float* const snap = k_raw_tail_snap + static_cast<std::size_t>(s) * tail_elems;
            for (int r = 0; r < compress_ratio; ++r) {
                const float4 cur = *reinterpret_cast<const float4*>(
                    k_raw_tail + static_cast<std::size_t>(r) * k_qsa_head_dim + 4 * lane);
                *reinterpret_cast<float4*>(
                    snap + static_cast<std::size_t>(r) * k_qsa_head_dim + 4 * lane) = cur;
            }
            if (++slot == compress_ratio) slot = 0;
        }
        return;
    }
    const int64_t n_end = p0 + tokens;
    const int64_t tail_start = (n_end / compress_ratio) * compress_ratio;
    const int64_t write_lo = p0 > tail_start ? p0 : tail_start;
    for (int64_t t = write_lo; t < n_end; ++t) {
        float v[4];
        load_bf16x4(k_raw + static_cast<std::size_t>(t - p0) * k_qsa_head_dim + 4 * lane, v);
        const int slot = static_cast<int>(t % compress_ratio);
        *reinterpret_cast<float4*>(
            k_raw_tail + static_cast<std::size_t>(slot) * k_qsa_head_dim + 4 * lane) =
            make_float4(v[0], v[1], v[2], v[3]);
    }
}

__global__ void __launch_bounds__(k_score_nt)
qsa_score_blocks_kernel(const uint16_t* __restrict__ q_idx, const uint8_t* __restrict__ k_pool_fp8,
                        int q_heads, int compress_ratio, int64_t pos0_val,
                        const int64_t* __restrict__ pos_dev, int max_blocks,
                        float* __restrict__ scores) {
    __shared__ float s_q[k_max_qsa_heads][k_qsa_head_dim];

    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int b_base = static_cast<int>(blockIdx.x) * k_score_blocks_per_cta;
    if (b_base >= n_blocks) return;

    const auto* const q_row =
        q_idx + static_cast<std::size_t>(mi) * q_heads * k_qsa_head_dim;
    for (int idx = tid; idx < q_heads * 32; idx += k_score_nt) {
        const int h = idx >> 5;
        const int l = idx & 31;
        float qv[4];
        load_bf16x4(q_row + static_cast<std::size_t>(h) * k_qsa_head_dim + 4 * l, qv);
        *reinterpret_cast<float4*>(&s_q[h][4 * l]) = make_float4(qv[0], qv[1], qv[2], qv[3]);
    }
    __syncthreads();

    float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
#pragma unroll
    for (int step = 0; step < k_score_blocks_per_warp; ++step) {
        const int b = b_base + step * k_score_nw + warp;
        if (b >= n_blocks) break;
        const uint32_t pk = *reinterpret_cast<const uint32_t*>(
            k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + 4 * lane);
        float k4[4];
        fp8x::unpack_e4m3x4(pk, k4);
        float total = 0.0f;
        for (int h = 0; h < q_heads; ++h) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][4 * lane]);
            const float d = warp_reduce_sum(
                fmaf(qv.x, k4[0], fmaf(qv.y, k4[1], fmaf(qv.z, k4[2], qv.w * k4[3]))));
            total += fmaxf(d, 0.0f);
        }
        if (lane == 0) score_row[b] = fmaxf(total * k_rsqrt_d, 0.0f) + 0.0f;
    }
}

__device__ __forceinline__ void stage_qsa_q_head(uint16_t* dst, const uint16_t* __restrict__ q_idx,
                                                 int m_base, int m, int q_heads, int h, int tid) {
#pragma unroll
    for (int u = 0; u < (k_score_tc_bm * k_score_tc_dch) / k_score_tc_nt; ++u) {
        const int id = tid + u * k_score_tc_nt;
        const int r = id >> 4;
        const int c = id & 15;
        const int mi = m_base + r;
        const int bytes = mi < m ? 16 : 0;
        const int mi_safe = mi < m ? mi : (m - 1);
        const uint16_t* const src =
            q_idx + (static_cast<std::size_t>(mi_safe) * q_heads + h) * k_qsa_head_dim + c * 8;
        cp_async16(dst + swizzle_chunk<k_score_tc_dch>(r, c), src, bytes);
    }
    cp_async_commit();
}

__global__ void __launch_bounds__(k_score_tc_nt, 4)
qsa_score_blocks_tc_kernel(const uint16_t* __restrict__ q_idx,
                           const uint8_t* __restrict__ k_pool_fp8, int m, int q_heads,
                           int compress_ratio, int64_t pos0_val,
                           const int64_t* __restrict__ pos_dev, int max_blocks,
                           float* __restrict__ scores) {
    __shared__ __align__(128) uint16_t s_k[k_score_tc_bn * k_qsa_head_dim];
    __shared__ __align__(128) uint16_t s_q[2][k_score_tc_bm * k_qsa_head_dim];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int b_base = static_cast<int>(blockIdx.x) * k_score_tc_bn;
    const int m_base = static_cast<int>(blockIdx.y) * k_score_tc_bm;
    const int m_end = m_base + k_score_tc_bm < m ? (m_base + k_score_tc_bm) : m;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis_max = (p0 + m_end) / compress_ratio;
    const int n_blocks_max =
        n_vis_max < max_blocks ? static_cast<int>(n_vis_max) : max_blocks;
    if (b_base >= n_blocks_max) return;

    stage_qsa_q_head(s_q[0], q_idx, m_base, m, q_heads, 0, tid);

#pragma unroll
    for (int u = 0; u < (k_score_tc_bn * (k_qsa_head_dim / 16)) / k_score_tc_nt; ++u) {
        const int id = tid + u * k_score_tc_nt;
        const int r = id >> 3;
        const int c = id & 7;
        const int b = b_base + r;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (b < n_blocks_max) {
            raw = __ldg(reinterpret_cast<const uint4*>(
                k_pool_fp8 + static_cast<std::size_t>(b) * k_qsa_head_dim + c * 16));
        }
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
        *reinterpret_cast<uint4*>(s_k + swizzle_chunk<k_score_tc_dch>(r, 2 * c + 1)) =
            make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                       fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                       fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
    }

    cp_async_wait<0>();
    __syncthreads();

    float total[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (int h = 0; h < q_heads; ++h) {
        const int cur = h & 1;
        if (h + 1 < q_heads) {
            stage_qsa_q_head(s_q[cur ^ 1], q_idx, m_base, m, q_heads, h + 1, tid);
        }

        float dot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int kk = 0; kk < k_score_tc_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q[cur] + swizzle_chunk<k_score_tc_dch>(lane & 15,
                                                                     kk * 2 + (lane >> 4)));
            uint32_t kb[4];
            ldmatrix_x4(kb, s_k + swizzle_chunk<k_score_tc_dch>(
                                      warp * 16 + (lane & 7) + ((lane >> 4) << 3),
                                      kk * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(dot[0], qa, kb[0], kb[1]);
            mma_m16n8k16_bf16(dot[1], qa, kb[2], kb[3]);
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) total[nt][e] += fmaxf(dot[nt][e], 0.0f);
        }

        if (h + 1 < q_heads) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    int n_blocks_r[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int mi = m_base + gid + r * 8;
        if (mi < m) {
            const int64_t nv = (p0 + mi + 1) / compress_ratio;
            n_blocks_r[r] = nv < max_blocks ? static_cast<int>(nv) : max_blocks;
        } else {
            n_blocks_r[r] = 0;
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = e >> 1;
            const int mi = m_base + gid + r * 8;
            const int b = b_base + warp * 16 + nt * 8 + t4 * 2 + (e & 1);
            if (b < n_blocks_r[r]) {
                scores[static_cast<std::size_t>(mi) * max_blocks + b] =
                    fmaxf(total[nt][e] * k_rsqrt_d, 0.0f) + 0.0f;
            }
        }
    }
}

__device__ __forceinline__ void bitonic_sort_desc(uint64_t* items, int pad_k, int tid) {
    for (int size = 2; size <= pad_k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < pad_k; i += k_topk_nt) {
                const int j = i ^ stride;
                if (j > i) {
                    const uint64_t a = items[i];
                    const uint64_t b = items[j];
                    const bool desc = ((i & size) == 0);
                    if ((desc && a < b) || (!desc && a > b)) {
                        items[i] = b;
                        items[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(k_topk_nt)
qsa_select_topk_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                       int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                       int32_t* __restrict__ selected_blocks,
                       int32_t* __restrict__ selected_counts) {
    __shared__ uint32_t hist[256];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint32_t warp_counts[8];
    __shared__ uint32_t meta[4];

    const int mi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;

    if (k <= 0) {
        for (int i = tid; i < top_blocks; i += k_topk_nt) out_row[i] = -1;
        return;
    }

    int pad_k = 1;
    while (pad_k < k) pad_k <<= 1;

    if (n_blocks <= top_blocks) {
        for (int i = tid; i < pad_k; i += k_topk_nt) {
            if (i < n_blocks) {
                const uint32_t key = __float_as_uint(score_row[i]);
                top_items[i] = (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(i));
            } else {
                top_items[i] = 0ULL;
            }
        }
        __syncthreads();
        bitonic_sort_desc(top_items, pad_k, tid);
        for (int i = tid; i < top_blocks; i += k_topk_nt) {
            out_row[i] =
                (i < k) ? static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(top_items[i])) : -1;
        }
        return;
    }

    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = static_cast<uint32_t>(k);
        meta[3] = 0u;
    }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (int b = tid; b < n_blocks; b += k_topk_nt) {
            const uint32_t key = __float_as_uint(score_row[b]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = meta[2];
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const uint32_t c = hist[bin];
                if (acc + c >= rem) {
                    chosen = static_cast<uint32_t>(bin);
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            meta[0] = prefix | (chosen << shift);
            meta[1] = mask | (0xFFu << shift);
            meta[2] = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = meta[0];
    for (int b = tid; b < n_blocks; b += k_topk_nt) {
        const uint32_t key = __float_as_uint(score_row[b]);
        if (key > thresh) {
            const uint32_t slot = atomicAdd(&meta[3], 1u);
            if (slot < static_cast<uint32_t>(k)) {
                top_items[slot] =
                    (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
            }
        }
    }
    __syncthreads();

    const uint32_t n_gt = meta[3];
    const uint32_t need_eq = static_cast<uint32_t>(k) - n_gt;
    uint32_t eq_done = 0u;
    for (int base = 0; base < n_blocks && eq_done < need_eq; base += k_topk_nt) {
        const int b = base + tid;
        const bool is_eq = (b < n_blocks && __float_as_uint(score_row[b]) == thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t lane_rank = static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        if (lane == 0) warp_counts[warp] = static_cast<uint32_t>(__popc(ballot));
        __syncthreads();

        uint32_t w_off = 0u;
        uint32_t chunk_total = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t wc = warp_counts[w];
            if (w < warp) w_off += wc;
            chunk_total += wc;
        }
        const uint32_t eq_rank = eq_done + w_off + lane_rank;
        if (is_eq && eq_rank < need_eq) {
            top_items[n_gt + eq_rank] =
                (static_cast<uint64_t>(thresh) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
        }
        eq_done += chunk_total;
        __syncthreads();
    }

    for (int i = k + tid; i < pad_k; i += k_topk_nt) top_items[i] = 0ULL;
    __syncthreads();

    bitonic_sort_desc(top_items, pad_k, tid);
    for (int i = tid; i < top_blocks; i += k_topk_nt) {
        out_row[i] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(top_items[i]));
    }
}

}  // namespace

void qsa_index_append(const QsaIndexAppend& args, Stream stream) {
    if (args.tokens <= 0) return;
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_append: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.compress_ratio <= 16,
                 "qsa_index_append: invalid compress_ratio");
    SEPPIA_CHECK(args.rotary_dim >= 0 && args.rotary_dim <= args.head_dim &&
                     (args.rotary_dim % 2) == 0,
                 "qsa_index_append: invalid rotary_dim");
    SEPPIA_CHECK(args.rotary_dim == 0 || args.rope_theta > 1.0f,
                 "qsa_index_append: invalid rope_theta");
    SEPPIA_CHECK(args.k_raw != nullptr && args.k_raw_tail != nullptr && args.k_pool_fp8 != nullptr,
                 "qsa_index_append: null pointer");
    SEPPIA_CHECK(args.k_raw_tail_snap != args.k_raw_tail,
                 "qsa_index_append: k_raw_tail_snap aliases k_raw_tail");

    auto s = static_cast<cudaStream_t>(stream);
    const float neg_2_log_theta_over_d =
        args.rotary_dim > 0
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(args.rope_theta)) /
                                 static_cast<double>(args.rotary_dim))
            : 0.0f;

    const int64_t max_new_blocks =
        args.pos_dev != nullptr
            ? (static_cast<int64_t>(args.tokens + args.compress_ratio - 1) / args.compress_ratio + 1)
            : ((args.pos0 + args.tokens) / args.compress_ratio - args.pos0 / args.compress_ratio);
    if (max_new_blocks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_new_blocks + k_append_nw - 1) / k_append_nw);
        qsa_append_blocks_kernel<<<grid, k_append_nt, 0, s>>>(
            static_cast<const uint16_t*>(args.k_raw), args.k_norm_weight, args.norm_eps,
            args.rotary_dim, neg_2_log_theta_over_d, args.compress_ratio, args.tokens, args.pos0,
            args.pos_dev, args.k_raw_tail, args.k_pool_fp8);
        CUDA_CHECK(cudaGetLastError());
    }

    qsa_save_tail_kernel<<<1, 32, 0, s>>>(static_cast<const uint16_t*>(args.k_raw),
                                          args.compress_ratio, args.tokens, args.pos0, args.pos_dev,
                                          args.k_raw_tail, args.k_raw_tail_snap);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_index_select_scratch_bytes(int max_m, int max_blocks) noexcept {
    if (max_m <= 0 || max_blocks <= 0) return 0;
    return static_cast<std::size_t>(max_m) * static_cast<std::size_t>(max_blocks) * sizeof(float);
}

void qsa_index_select(const QsaIndexSelect& args, Stream stream) {
    SEPPIA_CHECK(args.m >= 1, "qsa_index_select: invalid m");
    SEPPIA_CHECK(args.q_heads >= 1 && args.q_heads <= k_max_qsa_heads,
                 "qsa_index_select: invalid q_heads");
    SEPPIA_CHECK(args.head_dim == k_qsa_head_dim, "qsa_index_select: head_dim must be 128");
    SEPPIA_CHECK(args.compress_ratio >= 1 && args.budget_tokens >= args.compress_ratio,
                 "qsa_index_select: invalid compress_ratio or budget_tokens");
    const int top_blocks = args.budget_tokens / args.compress_ratio;
    SEPPIA_CHECK(top_blocks >= 1 && top_blocks <= k_qsa_max_top_blocks,
                 "qsa_index_select: top_blocks exceeds limit");
    SEPPIA_CHECK(args.q_idx != nullptr && args.k_pool_fp8 != nullptr &&
                     args.selected_blocks != nullptr,
                 "qsa_index_select: null pointer");

    const int max_blocks =
        args.max_blocks > 0
            ? args.max_blocks
            : static_cast<int>((args.pos0 + args.m) / args.compress_ratio);
    const std::size_t need = qsa_index_select_scratch_bytes(args.m, max_blocks);
    SEPPIA_CHECK(max_blocks == 0 || (args.scratch != nullptr && args.scratch_bytes >= need),
                 "qsa_index_select: insufficient scratch");

    auto s = static_cast<cudaStream_t>(stream);
    auto* const scores = static_cast<float*>(args.scratch);
    const int grid_blocks =
        args.pos_dev != nullptr
            ? max_blocks
            : std::min<int>(max_blocks,
                            static_cast<int>((args.pos0 + args.m) / args.compress_ratio));

    if (grid_blocks > 0) {
        if (args.m >= k_score_tc_bm) {
            const dim3 grid(
                static_cast<unsigned>((grid_blocks + k_score_tc_bn - 1) / k_score_tc_bn),
                static_cast<unsigned>((args.m + k_score_tc_bm - 1) / k_score_tc_bm));
            qsa_score_blocks_tc_kernel<<<grid, k_score_tc_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.m, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores);
        } else {
            const dim3 grid(
                static_cast<unsigned>((grid_blocks + k_score_blocks_per_cta - 1) /
                                      k_score_blocks_per_cta),
                static_cast<unsigned>(args.m));
            qsa_score_blocks_kernel<<<grid, k_score_nt, 0, s>>>(
                static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_heads,
                args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    qsa_select_topk_kernel<<<static_cast<unsigned>(args.m), k_topk_nt, 0, s>>>(
        scores, args.compress_ratio, top_blocks, args.pos0, args.pos_dev, max_blocks,
        args.selected_blocks, args.selected_counts);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn
