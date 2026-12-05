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
constexpr int k_topk_h0_bins = 4096;
constexpr int k_topk_h1_bins = 1024;
constexpr int k_topk_cand_cap = 2048;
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

union TopkShared {
    uint32_t hist0[k_topk_h0_bins];
    struct {
        uint32_t key[k_topk_cand_cap];
        int32_t idx[k_topk_cand_cap];
    } cand;
};
static_assert(sizeof(TopkShared) == 16384u);

__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    const uint32_t raw = __float_as_uint(x);
    const uint32_t u = (raw == 0x80000000u) ? 0u : raw;
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

template <int kBins>
__device__ __forceinline__ void zero_u32x4(uint32_t* dst, int tid) {
    static_assert((kBins % (4 * k_topk_nt)) == 0);
    auto* const v4 = reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (int i = 0; i < (kBins / 4) / k_topk_nt; ++i) {
        v4[i * k_topk_nt + tid] = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void hist_add_warp(uint32_t* hist, uint32_t bin, int lane) {
    const uint32_t active = __activemask();
    const uint32_t peers = __match_any_sync(active, bin);
    if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(peers)));
    }
}

__device__ __forceinline__ uint32_t warp_alloc_slot(bool take, uint32_t* counter, int lane) {
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const uint32_t cnt = static_cast<uint32_t>(__popc(ballot));
    uint32_t base = 0u;
    if (lane == 0 && cnt > 0u) base = atomicAdd(counter, cnt);
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    return base + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
}

template <int kBins>
__device__ __forceinline__ void find_hist_pivot_desc(const uint32_t* hist, uint32_t rem,
                                                     uint32_t* s_warp_cnt, uint32_t* s_out,
                                                     int warp, int lane) {
    static_assert((kBins % 256) == 0);
    constexpr int k_bins_per_warp = kBins / 8;
    const int w_base = (7 - warp) * k_bins_per_warp;

    uint32_t w_sum = 0u;
#pragma unroll
    for (int off = 0; off < k_bins_per_warp; off += 32) {
        w_sum += hist[w_base + off + lane];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        w_sum += __shfl_xor_sync(0xFFFFFFFFu, w_sum, o);
    }
    if (lane == 0) s_warp_cnt[warp] = w_sum;
    __syncthreads();

    uint32_t w_pref = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) w_pref += s_warp_cnt[w];
    }
    const uint32_t w_tot = s_warp_cnt[warp];

    if (w_pref < rem && w_pref + w_tot >= rem) {
        uint32_t acc = w_pref;
        for (int off = k_bins_per_warp - 32; off >= 0; off -= 32) {
            const int bin = w_base + off + (31 - lane);
            const uint32_t c = hist[bin];
            uint32_t scan = c;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, d);
                if (lane >= d) scan += prev;
            }
            const uint32_t chunk_tot = __shfl_sync(0xFFFFFFFFu, scan, 31);
            if (acc + chunk_tot >= rem) {
                const uint32_t hit = __ballot_sync(0xFFFFFFFFu, acc + scan >= rem);
                const int win_lane = __ffs(static_cast<int>(hit)) - 1;
                if (lane == win_lane) {
                    const uint32_t n_gt = acc + (scan - c);
                    s_out[0] = static_cast<uint32_t>(bin);
                    s_out[1] = n_gt;
                    s_out[2] = rem - n_gt;
                    s_out[3] = c;
                }
                break;
            }
            acc += chunk_tot;
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(k_topk_nt, 4)
qsa_select_topk_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                       int64_t pos0_val, const int64_t* __restrict__ pos_dev, int max_blocks,
                       int32_t* __restrict__ selected_blocks,
                       int32_t* __restrict__ selected_counts) {
    __shared__ __align__(16) TopkShared s_buf;
    __shared__ __align__(16) uint32_t s_hist1[k_topk_h1_bins];
    __shared__ uint32_t s_warp_cnt[8];
    __shared__ uint32_t s_meta[6];

    const int mi = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_vis = (p0 + mi + 1) / compress_ratio;
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;
    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k > 0 ? k : 0;

    int32_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;
    if (n_blocks <= top_blocks) {
        for (int i = tid; i < top_blocks; i += k_topk_nt) {
            out_row[i] = (i < n_blocks) ? i : -1;
        }
        return;
    }

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;

    zero_u32x4<k_topk_h0_bins>(s_buf.hist0, tid);
    if (tid == 0) {
        s_meta[4] = 0u;
        s_meta[5] = 0u;
    }
    __syncthreads();

    for (int base = 0; base < n_blocks; base += k_topk_nt) {
        const int b = base + tid;
        if (b < n_blocks) {
            const uint32_t bin = float_to_ordered_u32(__ldg(&score_row[b])) >> 20;
            hist_add_warp(s_buf.hist0, bin, lane);
        }
    }
    __syncthreads();

    find_hist_pivot_desc<k_topk_h0_bins>(s_buf.hist0, static_cast<uint32_t>(k), s_warp_cnt, s_meta,
                                         warp, lane);
    const uint32_t pivot0 = s_meta[0];
    const uint32_t rem0 = s_meta[2];
    const uint32_t pcnt0 = s_meta[3];

    if (pcnt0 == rem0) {
        for (int base = 0; base < n_blocks; base += k_topk_nt) {
            const int b = base + tid;
            const bool take =
                (b < n_blocks) && ((float_to_ordered_u32(__ldg(&score_row[b])) >> 20) >= pivot0);
            const uint32_t slot = warp_alloc_slot(take, &s_meta[4], lane);
            if (take) out_row[slot] = b;
        }
        return;
    }

    if (pcnt0 <= static_cast<uint32_t>(k_topk_cand_cap)) {
        for (int base = 0; base < n_blocks; base += k_topk_nt) {
            const int b = base + tid;
            uint32_t key = 0u;
            uint32_t bin = 0u;
            const bool valid = (b < n_blocks);
            if (valid) {
                key = float_to_ordered_u32(__ldg(&score_row[b]));
                bin = key >> 20;
            }
            const bool is_gt = valid && (bin > pivot0);
            const bool is_eq = valid && (bin == pivot0);
            const uint32_t oslot = warp_alloc_slot(is_gt, &s_meta[4], lane);
            if (is_gt) out_row[oslot] = b;
            const uint32_t cslot = warp_alloc_slot(is_eq, &s_meta[5], lane);
            if (is_eq) {
                s_buf.cand.key[cslot] = key;
                s_buf.cand.idx[cslot] = b;
            }
        }
        __syncthreads();

        zero_u32x4<k_topk_h1_bins>(s_hist1, tid);
        __syncthreads();
        for (uint32_t base = 0u; base < pcnt0; base += k_topk_nt) {
            const uint32_t i = base + tid;
            if (i < pcnt0) {
                hist_add_warp(s_hist1, (s_buf.cand.key[i] >> 10) & 0x3FFu, lane);
            }
        }
        __syncthreads();

        find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, rem0, s_warp_cnt, s_meta, warp, lane);
        const uint32_t pivot1 = s_meta[0];
        const uint32_t rem1 = s_meta[2];
        const uint32_t pcnt1 = s_meta[3];

        const bool exact1 = (pcnt1 == rem1);
        for (uint32_t base = 0u; base < pcnt0; base += k_topk_nt) {
            const uint32_t i = base + tid;
            bool take = false;
            int32_t b_val = -1;
            if (i < pcnt0) {
                const uint32_t b1 = (s_buf.cand.key[i] >> 10) & 0x3FFu;
                if (b1 > pivot1 || (exact1 && b1 == pivot1)) {
                    take = true;
                    b_val = s_buf.cand.idx[i];
                }
            }
            const uint32_t slot = warp_alloc_slot(take, &s_meta[4], lane);
            if (take) out_row[slot] = b_val;
        }
        if (exact1) return;

        zero_u32x4<k_topk_h1_bins>(s_hist1, tid);
        __syncthreads();
        for (uint32_t base = 0u; base < pcnt0; base += k_topk_nt) {
            const uint32_t i = base + tid;
            if (i < pcnt0) {
                const uint32_t key = s_buf.cand.key[i];
                if (((key >> 10) & 0x3FFu) == pivot1) {
                    hist_add_warp(s_hist1, key & 0x3FFu, lane);
                }
            }
        }
        __syncthreads();

        find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, rem1, s_warp_cnt, s_meta, warp, lane);
        const uint32_t pivot2 = s_meta[0];
        const uint32_t rem2 = s_meta[2];
        const uint32_t pcnt2 = s_meta[3];

        const bool exact2 = (pcnt2 == rem2);
        for (uint32_t base = 0u; base < pcnt0; base += k_topk_nt) {
            const uint32_t i = base + tid;
            bool take = false;
            int32_t b_val = -1;
            if (i < pcnt0) {
                const uint32_t key = s_buf.cand.key[i];
                if (((key >> 10) & 0x3FFu) == pivot1) {
                    const uint32_t b2 = key & 0x3FFu;
                    if (b2 > pivot2 || (exact2 && b2 == pivot2)) {
                        take = true;
                        b_val = s_buf.cand.idx[i];
                    }
                }
            }
            const uint32_t slot = warp_alloc_slot(take, &s_meta[4], lane);
            if (take) out_row[slot] = b_val;
        }
        if (exact2) return;

        const uint32_t thresh = (pivot0 << 20) | (pivot1 << 10) | pivot2;
        uint32_t idx_prefix = 0u;
        uint32_t idx_mask = 0u;
        uint32_t idx_rem = rem2;
        for (int shift = 20; shift >= 0; shift -= 10) {
            zero_u32x4<k_topk_h1_bins>(s_hist1, tid);
            __syncthreads();
            for (uint32_t base = 0u; base < pcnt0; base += k_topk_nt) {
                const uint32_t i = base + tid;
                if (i < pcnt0 && s_buf.cand.key[i] == thresh) {
                    const uint32_t inv = 0x3FFFFFFFu - static_cast<uint32_t>(s_buf.cand.idx[i]);
                    if ((inv & idx_mask) == idx_prefix) {
                        hist_add_warp(s_hist1, (inv >> shift) & 0x3FFu, lane);
                    }
                }
            }
            __syncthreads();
            find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, idx_rem, s_warp_cnt, s_meta, warp, lane);
            idx_prefix |= s_meta[0] << shift;
            idx_mask |= 0x3FFu << shift;
            idx_rem = s_meta[2];
        }

        for (uint32_t base = 0u; base < pcnt0; base += k_topk_nt) {
            const uint32_t i = base + tid;
            bool take = false;
            int32_t b_val = -1;
            if (i < pcnt0 && s_buf.cand.key[i] == thresh) {
                const uint32_t inv = 0x3FFFFFFFu - static_cast<uint32_t>(s_buf.cand.idx[i]);
                if (inv >= idx_prefix) {
                    take = true;
                    b_val = s_buf.cand.idx[i];
                }
            }
            const uint32_t slot = warp_alloc_slot(take, &s_meta[4], lane);
            if (take) out_row[slot] = b_val;
        }
        return;
    }

    zero_u32x4<k_topk_h1_bins>(s_hist1, tid);
    __syncthreads();
    for (int base = 0; base < n_blocks; base += k_topk_nt) {
        const int b = base + tid;
        if (b < n_blocks) {
            const uint32_t key = float_to_ordered_u32(__ldg(&score_row[b]));
            if ((key >> 20) == pivot0) {
                hist_add_warp(s_hist1, (key >> 10) & 0x3FFu, lane);
            }
        }
    }
    __syncthreads();

    find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, rem0, s_warp_cnt, s_meta, warp, lane);
    const uint32_t pivot1 = s_meta[0];
    const uint32_t rem1 = s_meta[2];
    const uint32_t pcnt1 = s_meta[3];
    const uint32_t prefix22 = (pivot0 << 10) | pivot1;

    if (pcnt1 == rem1) {
        for (int base = 0; base < n_blocks; base += k_topk_nt) {
            const int b = base + tid;
            const bool take =
                (b < n_blocks) && ((float_to_ordered_u32(__ldg(&score_row[b])) >> 10) >= prefix22);
            const uint32_t slot = warp_alloc_slot(take, &s_meta[4], lane);
            if (take) out_row[slot] = b;
        }
        return;
    }

    zero_u32x4<k_topk_h1_bins>(s_hist1, tid);
    __syncthreads();
    for (int base = 0; base < n_blocks; base += k_topk_nt) {
        const int b = base + tid;
        if (b < n_blocks) {
            const uint32_t key = float_to_ordered_u32(__ldg(&score_row[b]));
            if ((key >> 10) == prefix22) {
                hist_add_warp(s_hist1, key & 0x3FFu, lane);
            }
        }
    }
    __syncthreads();

    find_hist_pivot_desc<k_topk_h1_bins>(s_hist1, rem1, s_warp_cnt, s_meta, warp, lane);
    const uint32_t thresh = (prefix22 << 10) | s_meta[0];
    const uint32_t need_eq = s_meta[2];
    const uint32_t eq_cnt = s_meta[3];

    const int w_chunk = (n_blocks + 7) >> 3;
    const int b_lo = warp * w_chunk;
    const int b_hi = (b_lo + w_chunk < n_blocks) ? (b_lo + w_chunk) : n_blocks;
    uint32_t my_eq = 0u;
    for (int base = b_lo; base < b_hi; base += 32) {
        const int b = base + lane;
        const bool valid = (b < b_hi);
        const uint32_t key = valid ? float_to_ordered_u32(__ldg(&score_row[b])) : 0u;
        const bool take = valid && (eq_cnt == need_eq ? (key >= thresh) : (key > thresh));
        if (valid && key == thresh) ++my_eq;
        const uint32_t slot = warp_alloc_slot(take, &s_meta[4], lane);
        if (take) out_row[slot] = b;
    }
    if (eq_cnt == need_eq) return;

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_eq += __shfl_xor_sync(0xFFFFFFFFu, my_eq, o);
    }
    if (lane == 0) s_warp_cnt[warp] = my_eq;
    __syncthreads();

    uint32_t eq_pos = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) eq_pos += s_warp_cnt[w];
    }
    if (eq_pos >= need_eq) return;

    const uint32_t out_eq_base = static_cast<uint32_t>(k) - need_eq;
    for (int base = b_lo; base < b_hi && eq_pos < need_eq; base += 32) {
        const int b = base + lane;
        const bool is_eq =
            (b < b_hi) && (float_to_ordered_u32(__ldg(&score_row[b])) == thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t rank =
            eq_pos + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        if (is_eq && rank < need_eq) out_row[out_eq_base + rank] = b;
        eq_pos += static_cast<uint32_t>(__popc(ballot));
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

void qsa_select_topk(const QsaSelectTopk& args, Stream stream) {
    SEPPIA_CHECK(args.m >= 1, "qsa_select_topk: invalid m");
    SEPPIA_CHECK(args.compress_ratio >= 1, "qsa_select_topk: invalid compress_ratio");
    SEPPIA_CHECK(args.top_blocks >= 1 && args.top_blocks <= k_qsa_max_top_blocks,
                 "qsa_select_topk: top_blocks exceeds limit");
    SEPPIA_CHECK(args.selected_blocks != nullptr, "qsa_select_topk: null selected_blocks");
    SEPPIA_CHECK(args.max_blocks >= 0, "qsa_select_topk: negative max_blocks");
    SEPPIA_CHECK(args.max_blocks == 0 || args.scores != nullptr, "qsa_select_topk: null scores");

    auto s = static_cast<cudaStream_t>(stream);
    qsa_select_topk_kernel<<<static_cast<unsigned>(args.m), k_topk_nt, 0, s>>>(
        args.scores, args.compress_ratio, args.top_blocks, args.pos0, args.pos_dev, args.max_blocks,
        args.selected_blocks, args.selected_counts);
    CUDA_CHECK(cudaGetLastError());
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
        if (args.m >= 2) {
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

    QsaSelectTopk topk{};
    topk.scores = scores;
    topk.m = args.m;
    topk.compress_ratio = args.compress_ratio;
    topk.top_blocks = top_blocks;
    topk.pos0 = args.pos0;
    topk.pos_dev = args.pos_dev;
    topk.max_blocks = max_blocks;
    topk.selected_blocks = args.selected_blocks;
    topk.selected_counts = args.selected_counts;
    qsa_select_topk(topk, stream);
}

}  // namespace seppia::kernels::attn
