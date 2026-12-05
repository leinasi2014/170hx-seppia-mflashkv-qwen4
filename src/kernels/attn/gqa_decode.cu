#include "kernels/attn/gqa_common.cuh"
#include "kernels/common/mma.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_pack_nw = 4;
constexpr int k_pack_nt = k_pack_nw * 32;
constexpr int k_seal_batch_layers = 16;
constexpr int k_part_stride = k_gqa_d + 4;
constexpr int k_multi_tile = 16;
constexpr int k_multi_stride = k_gqa_d + 8;

__device__ __forceinline__ void pairwise_mean_16_strided(const uint16_t* rows_16, int row_stride,
                                                         int lane, float (&mu)[4]) {
    float grp[4][4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        float r0[4], r1[4], r2[4], r3[4];
        load_bf16x4(rows_16 + (4 * g4 + 0) * row_stride + 4 * lane, r0);
        load_bf16x4(rows_16 + (4 * g4 + 1) * row_stride + 4 * lane, r1);
        load_bf16x4(rows_16 + (4 * g4 + 2) * row_stride + 4 * lane, r2);
        load_bf16x4(rows_16 + (4 * g4 + 3) * row_stride + 4 * lane, r3);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            grp[g4][e] = (r0[e] + r1[e]) + (r2[e] + r3[e]);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        mu[e] = ((grp[0][e] + grp[1][e]) + (grp[2][e] + grp[3][e])) * 0.0625f;
    }
}

template <int B>
struct GqaPackBlockSmem {
    static constexpr int k_rows_off = 0;
    static constexpr int k_mu_off = k_rows_off + k_seal_blk * 128 * 2;
    static constexpr int k_vit_off = k_mu_off + 128 * 4;
    static constexpr int k_bytes = k_vit_off + k_pack_nw * ViterbiWarpSmem<B>::k_bytes;
};

__global__ void __launch_bounds__(256)
pack_gqa_bf16_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                     int tokens, int kv_heads, int64_t pos0_val,
                     const int64_t* __restrict__ pos_dev, uint16_t* __restrict__ k_dst,
                     uint16_t* __restrict__ v_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = item / kv_heads;
    const int g = item % kv_heads;
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(p0 + tok) * kv_heads + g) * k_gqa_d;

    *reinterpret_cast<uint4*>(k_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(k_src + src_off + 8 * lane);
    *reinterpret_cast<uint4*>(v_dst + dst_off + 8 * lane) =
        *reinterpret_cast<const uint4*>(v_src + src_off + 8 * lane);
}

__global__ void __launch_bounds__(256)
pack_gqa_fp8_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                    int tokens, int kv_heads, int64_t pos0_val,
                    const int64_t* __restrict__ pos_dev, uint8_t* __restrict__ k_dst,
                    uint8_t* __restrict__ v_dst) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;
    if (item >= tokens * kv_heads) return;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int tok = item / kv_heads;
    const int g = item % kv_heads;
    const std::size_t src_off = (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
    const std::size_t dst_off =
        (static_cast<std::size_t>(p0 + tok) * kv_heads + g) * k_gqa_d;

    float k0[4], k1[4], v0[4], v1[4];
    load_bf16x4(k_src + src_off + 4 * lane, k0);
    load_bf16x4(k_src + src_off + 128 + 4 * lane, k1);
    load_bf16x4(v_src + src_off + 4 * lane, v0);
    load_bf16x4(v_src + src_off + 128 + 4 * lane, v1);

    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<uint32_t*>(k_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(k1[0], k1[1], k1[2], k1[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<uint32_t*>(v_dst + dst_off + 128 + 4 * lane) =
        fp8x::f32x4_to_e4m3x4(v1[0], v1[1], v1[2], v1[3]);
}

template <int B>
__global__ void __launch_bounds__(k_pack_nt, 2)
pack_gqa_seal_blocks_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ k_win,
                            const uint16_t* __restrict__ v_src, const uint16_t* __restrict__ v_win,
                            int kv_heads, int64_t pos0, int64_t b_start, int n_blocks, int kv_base,
                            char* __restrict__ k_cache, char* __restrict__ v_cache,
                            char* __restrict__ aux_cache) {
    using S = GqaPackBlockSmem<B>;
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);

    extern __shared__ __align__(16) char smc[];
    const int total_items = n_blocks * kv_heads * k_gqa_halves;
    const int idx = static_cast<int>(blockIdx.x);
    if (idx >= total_items) return;
    const int kv = kv_base + static_cast<int>(blockIdx.y);
    const uint16_t* const src = (kv == 0) ? k_src : v_src;
    const uint16_t* const win = (kv == 0) ? k_win : v_win;
    char* const cache = (kv == 0) ? k_cache : v_cache;

    const int h = idx % k_gqa_halves;
    const int tmp = idx / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int64_t bi = b_start + (tmp / kv_heads);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    auto* const s_rows = reinterpret_cast<uint16_t*>(smc + S::k_rows_off);
    auto* const s_mu = reinterpret_cast<float*>(smc + S::k_mu_off);

    for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) {
        const int64_t t = bi * k_seal_blk + slot;
        if (t < pos0) {
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            const uint2 u = *reinterpret_cast<const uint2*>(
                win + (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 +
                4 * lane);
            *reinterpret_cast<uint2*>(s_rows + slot * 128 + 4 * lane) = u;
        } else {
            float x[4];
            load_bf16x4(src + (static_cast<std::size_t>(t - pos0) * kv_heads + g) * k_gqa_d +
                            h * 128 + 4 * lane,
                        x);
            rotate_seal(x, lane);
            store_bf16x4(s_rows + slot * 128 + 4 * lane, x);
        }
    }
    __syncthreads();

    const std::size_t hb = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves + h;
    if (warp == 0) {
        float mu[4], mu_hat[4];
        pairwise_mean_16_strided(s_rows, 128, lane, mu);
        uint16_t m_bf16 = 0u;
        uint16_t u_pack = 0u;
        quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);
        write_bms_aux(aux_cache + hb * k_seal_aux_bytes, kv, u_pack, m_bf16, lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) s_mu[4 * lane + e] = mu_hat[e];
    }
    __syncthreads();

    float mu_hat[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) mu_hat[e] = s_mu[4 * lane + e];

    char* const blk = cache + hb * k_blk_bytes;
    char* const vit_smem = smc + S::k_vit_off + warp * ViterbiWarpSmem<B>::k_bytes;
    for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) {
        float x[4], z[4];
        load_bf16x4(s_rows + slot * 128 + 4 * lane, x);
        uint16_t a_bf16 = 0u;
        prepare_residual(x, mu_hat, z, a_bf16);
        auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
        seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
        if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
    }
}

__global__ void __launch_bounds__(256)
pack_gqa_seal_tail_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                          int tokens, int kv_heads, int64_t pos0_val,
                          const int64_t* __restrict__ pos_dev, uint16_t* __restrict__ k_sink,
                          uint16_t* __restrict__ v_sink, uint16_t* __restrict__ k_win,
                          uint16_t* __restrict__ v_win) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x) * 8 + warp;

    const int64_t pos0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int64_t n_end = pos0 + tokens;

    const int64_t sink_lo = pos0 < k_seal_sink ? pos0 : k_seal_sink;
    const int64_t sink_hi = n_end < k_seal_sink ? n_end : k_seal_sink;
    const int sink_n = static_cast<int>(sink_hi > sink_lo ? (sink_hi - sink_lo) : 0);

    const int64_t ring_min = n_end - k_seal_ring;
    const int64_t ring_base = ring_min > k_seal_sink ? ring_min : k_seal_sink;
    const int64_t ring_lo = pos0 > ring_base ? pos0 : ring_base;
    const int ring_n = static_cast<int>(n_end > ring_lo ? (n_end - ring_lo) : 0);

    const int total_items = (sink_n + ring_n) * kv_heads * k_gqa_halves;
    if (item >= total_items) return;

    const int h = item % k_gqa_halves;
    const int tmp = item / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int tok_idx = tmp / kv_heads;
    const bool is_sink = (tok_idx < sink_n);
    const int64_t t = is_sink ? (sink_lo + tok_idx) : (ring_lo + (tok_idx - sink_n));

    const std::size_t src_off =
        (static_cast<std::size_t>(t - pos0) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
    float xk[4], xv[4];
    load_bf16x4(k_src + src_off, xk);
    load_bf16x4(v_src + src_off, xv);
    rotate_seal(xk, lane);
    rotate_seal(xv, lane);

    if (is_sink) {
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(t)) * k_gqa_d +
            h * 128 + 4 * lane;
        store_bf16x4(k_sink + dst_off, xk);
        store_bf16x4(v_sink + dst_off, xv);
    } else {
        const std::size_t rslot = static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d + h * 128 + 4 * lane;
        store_bf16x4(k_win + dst_off, xk);
        store_bf16x4(v_win + dst_off, xv);
    }
}

struct GqaSealStepParams {
    const int64_t* pos;
    int m;
    int kv_base;
    int count;
    int kv_heads;
    void* cache[2][k_seal_batch_layers];
    void* aux[k_seal_batch_layers];
    const void* win[2][k_seal_batch_layers];
};

template <int B>
__global__ void __launch_bounds__(32, 8) gqa_seal_step_kernel(const GqaSealStepParams p) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];

    const int64_t p0 = *p.pos;
    if (p0 - k_seal_delta + p.m - 1 < k_seal_sink) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int item = static_cast<int>(blockIdx.x);
    const int kv_slot = static_cast<int>(blockIdx.y);
    const int kv = p.kv_base + kv_slot;
    const int gh_count = p.kv_heads * k_gqa_halves;
    const int total = p.m * p.count * gh_count;
    if (item >= total) return;

    const int gh = item % gh_count;
    const int h = gh % k_gqa_halves;
    const int g = gh / k_gqa_halves;
    const int tmp = item / gh_count;
    const int li = tmp % p.count;
    const int k = tmp / p.count;

    const int64_t t = p0 - k_seal_delta + k;
    if (t < k_seal_sink) return;

    const int64_t bi = t >> 4;
    const int slot = static_cast<int>(t & 15);
    const int rbase = static_cast<int>((bi * k_seal_blk - k_seal_sink) & (k_seal_ring - 1));
    const auto* const win_blk =
        static_cast<const uint16_t*>(p.win[kv_slot][li]) +
        (static_cast<std::size_t>(g) * k_seal_ring + rbase) * k_gqa_d + h * 128;

    float mu[4], mu_hat[4];
    pairwise_mean_16_strided(win_blk, k_gqa_d, lane, mu);
    uint16_t m_bf16 = 0u;
    uint16_t u_pack = 0u;
    quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);

    const std::size_t hb = (static_cast<std::size_t>(bi) * p.kv_heads + g) * k_gqa_halves + h;
    if (slot == 0) {
        write_bms_aux(static_cast<char*>(p.aux[li]) + hb * k_seal_aux_bytes, kv, u_pack, m_bf16,
                      lane);
    }

    float x[4], z[4];
    load_bf16x4(win_blk + slot * k_gqa_d + 4 * lane, x);
    uint16_t a_bf16 = 0u;
    prepare_residual(x, mu_hat, z, a_bf16);

    char* const blk = static_cast<char*>(p.cache[kv_slot][li]) + hb * k_blk_bytes;
    auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
    seal_viterbi_warp<B>(z, dst_words, smc, lane);
    if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
}

template <bool IsSeal>
struct GqaMultiSmem {
    static constexpr int k_lut_off = 0;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<2>() : 0;
    static constexpr int k_q_off = k_lut_off + k_lut_bytes;
    static constexpr int k_q_bytes = k_gqa_max_m * 8 * k_multi_stride * 2;
    static constexpr int k_k_off = k_q_off + k_q_bytes;
    static constexpr int k_k_bytes = k_multi_tile * k_multi_stride * 2;
    static constexpr int k_v_off = k_k_off + k_k_bytes;
    static constexpr int k_v_bytes = k_multi_tile * k_multi_stride * 2;
    static constexpr int k_bytes = k_v_off + k_v_bytes;
};

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_decode_dense_multi_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                              int gate_head_stride, int gate_row_stride,
                              const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                              const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                              const void* __restrict__ v_sink, const void* __restrict__ k_win,
                              const void* __restrict__ v_win, int q_heads, int kv_heads, int m,
                              int splits, int64_t pos0_val, const int64_t* __restrict__ pos_dev,
                              float scale_log2e, float* __restrict__ partials,
                              uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs,
                              float* __restrict__ out_q8_ds) {
    using S = GqaMultiSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int cache_len = static_cast<int>(p0 + m);
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(cache_len) : 0;

    const int eff_splits =
        (splits == 1 || cache_len <= k_multi_tile)
            ? 1
            : min(splits, (cache_len + k_multi_tile - 1) / k_multi_tile);
    if (splits > 1 && sp >= eff_splits) {
        if (warp < m && lane < gqa) {
            const int hq = g * gqa + lane;
            float* const p_row =
                partials +
                (static_cast<std::size_t>(warp * q_heads + hq) * splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }

    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);
    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_k = reinterpret_cast<uint16_t*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<uint16_t*>(smc + S::k_v_off);

    if constexpr (Tag::k_is_seal) {
        if (boundary > k_seal_sink) {
            fill_seal_lut<2>(s_lut, tid, k_gqa_nt);
        }
    }

    if (warp < m) {
        for (int ql = 0; ql < 8; ++ql) {
            uint16_t* const dst_q = s_q + (warp * 8 + ql) * k_multi_stride;
            if (ql < gqa) {
                const int hq = g * gqa + ql;
                const std::size_t q_off =
                    (static_cast<std::size_t>(warp) * q_heads + hq) * k_gqa_d;
                if constexpr (Tag::k_is_seal) {
                    float q0[4], q1[4];
                    load_bf16x4(q + q_off + 4 * lane, q0);
                    load_bf16x4(q + q_off + 128 + 4 * lane, q1);
                    rotate_seal(q0, lane);
                    rotate_seal(q1, lane);
                    store_bf16x4(dst_q + 4 * lane, q0);
                    store_bf16x4(dst_q + 128 + 4 * lane, q1);
                } else {
                    *reinterpret_cast<uint4*>(dst_q + 8 * lane) =
                        __ldg(reinterpret_cast<const uint4*>(q + q_off + 8 * lane));
                }
            } else {
                *reinterpret_cast<uint4*>(dst_q + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    const int chunk = (cache_len + eff_splits - 1) / eff_splits;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < cache_len) ? (s_lo + chunk) : cache_len;
    const int ctx_len_w = static_cast<int>(p0 + warp + 1);

    float acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc[dt][0] = 0.0f;
        acc[dt][1] = 0.0f;
        acc[dt][2] = 0.0f;
        acc[dt][3] = 0.0f;
    }
    float m0 = k_neg_init;
    float m1 = k_neg_init;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const int k_ldm_row = lane & 15;
    const int k_ldm_sub = (lane >> 4) << 3;
    const int q_ldm_row = warp * 8 + (lane & 7);
    const int q_ldm_sub = ((lane >> 3) & 1) << 3;
    const int v_ldm_row = ((lane >> 4) << 3) | (lane & 7);
    const int v_ldm_sub = ((lane >> 3) & 1) << 3;

    for (int base = s_lo; base < s_hi; base += k_multi_tile) {
        const int n_tile = (s_hi - base < k_multi_tile) ? (s_hi - base) : k_multi_tile;
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            const int slot = warp + rep * 8;
            uint16_t* const dk = s_k + slot * k_multi_stride;
            uint16_t* const dv = s_v + slot * k_multi_stride;
            if (slot < n_tile) {
                load_gqa_kv_token_bf16<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win,
                                            v_win, kv_heads, g, base + slot, boundary, s_lut, lane,
                                            dk, dv);
            } else {
                *reinterpret_cast<uint4*>(dk + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dv + 8 * lane) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (warp < m && base < ctx_len_w) {
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                uint32_t ak[4];
                uint32_t qb[2];
                ldmatrix_x4(ak, s_k + k_ldm_row * k_multi_stride + ks * 16 + k_ldm_sub);
                ldmatrix_x2(qb, s_q + q_ldm_row * k_multi_stride + ks * 16 + q_ldm_sub);
                mma_m16n8k16_bf16(sc, ak, qb[0], qb[1]);
            }

            const int tok0 = base + gid;
            const int tok1 = base + gid + 8;
            const bool v0 = (tok0 < s_hi) && (tok0 < ctx_len_w);
            const bool v1 = (tok1 < s_hi) && (tok1 < ctx_len_w);
            sc[0] = v0 ? (sc[0] * scale_log2e) : k_neg_init;
            sc[1] = v0 ? (sc[1] * scale_log2e) : k_neg_init;
            sc[2] = v1 ? (sc[2] * scale_log2e) : k_neg_init;
            sc[3] = v1 ? (sc[3] * scale_log2e) : k_neg_init;

            float mx0 = fmaxf(sc[0], sc[2]);
            float mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, o));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, o));
            }
            const float mn0 = fmaxf(m0, mx0);
            const float mn1 = fmaxf(m1, mx1);
            const float fac0 = (mn0 > m0) ? ex2_approx_ftz(m0 - mn0) : 1.0f;
            const float fac1 = (mn1 > m1) ? ex2_approx_ftz(m1 - mn1) : 1.0f;
            if (__any_sync(0xFFFFFFFFu, (mn0 > m0) || (mn1 > m1))) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    acc[dt][0] *= fac0;
                    acc[dt][1] *= fac1;
                    acc[dt][2] *= fac0;
                    acc[dt][3] *= fac1;
                }
            }
            l0 *= fac0;
            l1 *= fac1;
            m0 = mn0;
            m1 = mn1;

            const float p0v = (sc[0] > -1e20f) ? ex2_approx_ftz(sc[0] - m0) : 0.0f;
            const float p1v = (sc[1] > -1e20f) ? ex2_approx_ftz(sc[1] - m1) : 0.0f;
            const float p2v = (sc[2] > -1e20f) ? ex2_approx_ftz(sc[2] - m0) : 0.0f;
            const float p3v = (sc[3] > -1e20f) ? ex2_approx_ftz(sc[3] - m1) : 0.0f;
            l0 += p0v + p2v;
            l1 += p1v + p3v;

            const uint32_t pb0 = movmatrix_x1(pack_bf16x2(p0v, p1v));
            const uint32_t pb1 = movmatrix_x1(pack_bf16x2(p2v, p3v));

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t av[4];
                ldmatrix_x4_trans(av, s_v + v_ldm_row * k_multi_stride + dt * 16 + v_ldm_sub);
                mma_m16n8k16_bf16(acc[dt], av, pb0, pb1);
            }
        }
        __syncthreads();
    }

    if (warp >= m) return;

#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        l0 += __shfl_xor_sync(0xFFFFFFFFu, l0, o);
        l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, o);
    }

    float* const s_out = reinterpret_cast<float*>(s_k) + warp * k_gqa_d;
#pragma unroll
    for (int ql = 0; ql < 8; ++ql) {
        if (ql >= gqa) break;
        const int owner_t4 = ql >> 1;
        const bool is_hi = (ql & 1) != 0;
        if (t4 == owner_t4) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                s_out[dt * 16 + gid] = is_hi ? acc[dt][1] : acc[dt][0];
                s_out[dt * 16 + gid + 8] = is_hi ? acc[dt][3] : acc[dt][2];
            }
        }
        __syncwarp();
        const float mh = __shfl_sync(0xFFFFFFFFu, is_hi ? m1 : m0, owner_t4);
        const float lh = __shfl_sync(0xFFFFFFFFu, is_hi ? l1 : l0, owner_t4);
        const int hq = g * gqa + ql;
        if (splits == 1) {
            const float inv_l = lh > 0.0f ? __fdividef(1.0f, lh) : 0.0f;
            float o0[4], o1[4];
            const float4 f0 = *reinterpret_cast<const float4*>(s_out + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(s_out + 128 + 4 * lane);
            o0[0] = f0.x; o0[1] = f0.y; o0[2] = f0.z; o0[3] = f0.w;
            o1[0] = f1.x; o1[1] = f1.y; o1[2] = f1.z; o1[3] = f1.w;
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(warp) * gate_row_stride +
                       static_cast<std::size_t>(hq) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr =
                out + (static_cast<std::size_t>(warp) * q_heads + hq) * k_gqa_d;
            gqa_store_out<Tag::k_is_seal>(o0, o1, inv_l, gate_ptr, out_ptr, lane, out_q8_qs,
                                          out_q8_ds, warp * q_heads + hq);
        } else {
            float* const p_row =
                partials +
                (static_cast<std::size_t>(warp * q_heads + hq) * splits + sp) * k_part_stride;
            *reinterpret_cast<float4*>(p_row + 4 * lane) =
                *reinterpret_cast<const float4*>(s_out + 4 * lane);
            *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
                *reinterpret_cast<const float4*>(s_out + 128 + 4 * lane);
            if (lane == 0) {
                p_row[k_gqa_d] = mh;
                p_row[k_gqa_d + 1] = lh;
            }
        }
        __syncwarp();
    }
}

template <class Tag>
__global__ void __launch_bounds__(k_gqa_nt, 2)
gqa_decode_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                  int gate_head_stride, int gate_row_stride, const void* __restrict__ k_cache,
                  const void* __restrict__ v_cache, const void* __restrict__ aux_cache,
                  const void* __restrict__ k_sink, const void* __restrict__ v_sink,
                  const void* __restrict__ k_win, const void* __restrict__ v_win, int q_heads,
                  int kv_heads, int m, int splits, int64_t pos0_val,
                  const int64_t* __restrict__ pos_dev, const int32_t* __restrict__ selected_blocks,
                  int top_blocks, int compress_ratio, int budget_tokens, float scale_log2e,
                  float* __restrict__ partials, uint16_t* __restrict__ out,
                  int32_t* __restrict__ out_q8_qs, float* __restrict__ out_q8_ds) {
    using S = GqaSmem<Tag::k_is_seal>;
    extern __shared__ __align__(16) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int sp = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
    const int mi = static_cast<int>(blockIdx.z) / q_groups;
    const int q_group = static_cast<int>(blockIdx.z) % q_groups;
    const int q_local = q_group * k_gqa_nw + warp;
    const bool active_q = (q_local < gqa);
    const int hq = g * gqa + q_local;

    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);
    auto* const s_k = reinterpret_cast<float*>(smc + S::k_k_off);
    auto* const s_v = reinterpret_cast<float*>(smc + S::k_v_off);
    auto* const s_scores = reinterpret_cast<float*>(smc + S::k_scores_off);
    auto* const s_toks = reinterpret_cast<int32_t*>(smc + S::k_toks_off);

    const int64_t p0 = pos_dev != nullptr ? *pos_dev : pos0_val;
    const int ctx_len = static_cast<int>(p0 + mi + 1);
    const int cache_len = static_cast<int>(p0 + m);
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(cache_len) : 0;

    const bool is_sparse =
        (selected_blocks != nullptr && top_blocks > 0 && ctx_len > budget_tokens);
    const int n_pool_blocks = ctx_len / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = ctx_len - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = is_sparse ? (sel_tokens + tail_len) : ctx_len;

    const int eff_splits =
        (splits == 1 || total_slots <= 16)
            ? 1
            : min(splits, (total_slots + 15) / 16);
    if (splits > 1 && sp >= eff_splits) {
        if (active_q && lane == 0) {
            float* const p_row =
                partials +
                (static_cast<std::size_t>(mi * q_heads + hq) * splits + sp) * k_part_stride;
            p_row[k_gqa_d] = k_neg_init;
            p_row[k_gqa_d + 1] = 0.0f;
        }
        return;
    }

    if constexpr (Tag::k_is_seal) {
        if (boundary > k_seal_sink) {
            fill_seal_lut<2>(s_lut, tid, k_gqa_nt);
            __syncthreads();
        }
    }

    float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active_q) {
        const std::size_t q_off =
            (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        load_bf16x4(q + q_off + 4 * lane, q0);
        load_bf16x4(q + q_off + 128 + 4 * lane, q1);
        if constexpr (Tag::k_is_seal) {
            rotate_seal(q0, lane);
            rotate_seal(q1, lane);
        }
    }

    const int chunk = (total_slots + eff_splits - 1) / eff_splits;
    const int s_lo = sp * chunk;
    const int s_hi = (s_lo + chunk < total_slots) ? (s_lo + chunk) : total_slots;
    const int32_t* const sel_row =
        is_sparse ? (selected_blocks + static_cast<std::size_t>(mi) * top_blocks) : nullptr;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = k_neg_init;
    float l_sum = 0.0f;

    for (int base = s_lo; base < s_hi; base += k_gqa_tile) {
        const int n_raw = (s_hi - base < k_gqa_tile) ? (s_hi - base) : k_gqa_tile;
        int n_tile = n_raw;
        if (is_sparse) {
            if (tid == 0) {
                int cnt = 0;
                for (int j = 0; j < n_raw; ++j) {
                    const int u = base + j;
                    int tok = -1;
                    if (u < sel_tokens) {
                        const int blk_id = sel_row[u / compress_ratio];
                        if (blk_id >= 0 && blk_id < n_pool_blocks) {
                            tok = blk_id * compress_ratio + (u % compress_ratio);
                        }
                    } else {
                        tok = tail_start + (u - sel_tokens);
                    }
                    if (tok >= 0 && tok < ctx_len) s_toks[cnt++] = tok;
                }
                while (cnt < k_gqa_tile) s_toks[cnt++] = -1;
            }
            __syncthreads();
            n_tile = 0;
            while (n_tile < n_raw && s_toks[n_tile] >= 0) ++n_tile;
        }

        if (n_tile > 0) {
            if (warp < n_tile) {
                const int kv_tok = is_sparse ? s_toks[warp] : (base + warp);
                load_gqa_kv_token<Tag>(k_cache, v_cache, aux_cache, k_sink, v_sink, k_win, v_win,
                                       kv_heads, g, kv_tok, boundary, s_lut, lane,
                                       s_k + warp * k_gqa_d, s_v + warp * k_gqa_d);
            }
            __syncthreads();

            if (active_q) {
                gqa_attend_tile(q0, q1, s_k, s_v, s_scores + warp * k_gqa_tile, n_tile, scale_log2e,
                                lane, m_max, l_sum, acc0, acc1);
            }
        }
        __syncthreads();
    }

    if (!active_q) return;

    if (splits == 1) {
        const float inv_l = l_sum > 0.0f ? __fdividef(1.0f, l_sum) : 0.0f;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
                   static_cast<std::size_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr =
            out + (static_cast<std::size_t>(mi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<Tag::k_is_seal>(acc0, acc1, inv_l, gate_ptr, out_ptr, lane, out_q8_qs,
                                      out_q8_ds, mi * q_heads + hq);
    } else {
        float* const p_row =
            partials +
            (static_cast<std::size_t>(mi * q_heads + hq) * splits + sp) * k_part_stride;
        *reinterpret_cast<float4*>(p_row + 4 * lane) =
            make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *reinterpret_cast<float4*>(p_row + 128 + 4 * lane) =
            make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
        if (lane == 0) {
            p_row[k_gqa_d] = m_max;
            p_row[k_gqa_d + 1] = l_sum;
        }
    }
}

template <bool IsSeal>
__global__ void __launch_bounds__(128, 4)
gqa_reduce_splits_kernel(const float* __restrict__ partials, const uint16_t* __restrict__ gate,
                         int gate_head_stride, int gate_row_stride, int q_heads, int splits,
                         uint16_t* __restrict__ out, int32_t* __restrict__ out_q8_qs,
                         float* __restrict__ out_q8_ds) {
    const int item = static_cast<int>(blockIdx.x);
    const int mi = item / q_heads;
    const int hq = item % q_heads;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);

    const float* const base =
        partials + static_cast<std::size_t>(item) * splits * k_part_stride;

    __shared__ float s_w[k_gqa_max_splits];
    __shared__ float s_l[4];
    __shared__ float s_o[4][k_gqa_d];

    if (warp == 0) {
        float m_loc = k_neg_init;
        float ls_loc = 0.0f;
        float ms_loc = k_neg_init;
        if (lane < splits) {
            const float* const row = base + static_cast<std::size_t>(lane) * k_part_stride;
            ls_loc = row[k_gqa_d + 1];
            ms_loc = row[k_gqa_d];
            if (ls_loc > 0.0f) m_loc = ms_loc;
        }
        const float m_max = warp_reduce_max(m_loc);
        if (lane < splits) {
            s_w[lane] = (ls_loc > 0.0f) ? ex2_approx_ftz(ms_loc - m_max) : 0.0f;
        }
    }
    __syncthreads();

    float l_part = 0.0f;
    float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = warp; sp < splits; sp += 4) {
        const float w = s_w[sp];
        if (w <= 0.0f) continue;
        const float* const row = base + static_cast<std::size_t>(sp) * k_part_stride;
        if (lane == 0) l_part += row[k_gqa_d + 1] * w;
        const float4 a0 = *reinterpret_cast<const float4*>(row + 4 * lane);
        const float4 a1 = *reinterpret_cast<const float4*>(row + 128 + 4 * lane);
        o0[0] = fmaf(w, a0.x, o0[0]);
        o0[1] = fmaf(w, a0.y, o0[1]);
        o0[2] = fmaf(w, a0.z, o0[2]);
        o0[3] = fmaf(w, a0.w, o0[3]);
        o1[0] = fmaf(w, a1.x, o1[0]);
        o1[1] = fmaf(w, a1.y, o1[1]);
        o1[2] = fmaf(w, a1.z, o1[2]);
        o1[3] = fmaf(w, a1.w, o1[3]);
    }
    *reinterpret_cast<float4*>(s_o[warp] + 4 * lane) = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(s_o[warp] + 128 + 4 * lane) =
        make_float4(o1[0], o1[1], o1[2], o1[3]);
    if (lane == 0) s_l[warp] = l_part;
    __syncthreads();

    if (warp != 0) return;

    const float l_tot = (s_l[0] + s_l[1]) + (s_l[2] + s_l[3]);
    const float4 r10 = *reinterpret_cast<const float4*>(s_o[1] + 4 * lane);
    const float4 r20 = *reinterpret_cast<const float4*>(s_o[2] + 4 * lane);
    const float4 r30 = *reinterpret_cast<const float4*>(s_o[3] + 4 * lane);
    const float4 r11 = *reinterpret_cast<const float4*>(s_o[1] + 128 + 4 * lane);
    const float4 r21 = *reinterpret_cast<const float4*>(s_o[2] + 128 + 4 * lane);
    const float4 r31 = *reinterpret_cast<const float4*>(s_o[3] + 128 + 4 * lane);
    o0[0] = (o0[0] + r10.x) + (r20.x + r30.x);
    o0[1] = (o0[1] + r10.y) + (r20.y + r30.y);
    o0[2] = (o0[2] + r10.z) + (r20.z + r30.z);
    o0[3] = (o0[3] + r10.w) + (r20.w + r30.w);
    o1[0] = (o1[0] + r11.x) + (r21.x + r31.x);
    o1[1] = (o1[1] + r11.y) + (r21.y + r31.y);
    o1[2] = (o1[2] + r11.z) + (r21.z + r31.z);
    o1[3] = (o1[3] + r11.w) + (r21.w + r31.w);

    const float inv_l = l_tot > 0.0f ? __fdividef(1.0f, l_tot) : 0.0f;
    const uint16_t* const gate_ptr =
        gate != nullptr
            ? (gate + static_cast<std::size_t>(mi) * gate_row_stride +
               static_cast<std::size_t>(hq) * gate_head_stride)
            : nullptr;
    uint16_t* const out_ptr =
        out + static_cast<std::size_t>(item) * k_gqa_d;
    gqa_store_out<IsSeal>(o0, o1, inv_l, gate_ptr, out_ptr, lane, out_q8_qs, out_q8_ds, item);
}

template <int B>
void launch_pack_gqa_seal_blocks(const uint16_t* k_src, const uint16_t* k_win,
                                 const uint16_t* v_src, const uint16_t* v_win, int kv_heads,
                                 int64_t pos0, int64_t b_start, int n_blocks, int kv_base,
                                 int kv_count, char* k_cache, char* v_cache, char* aux_cache,
                                 cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaPackBlockSmem<B>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(pack_gqa_seal_blocks_kernel<B>, k_smem);
        return true;
    });
    const dim3 grid(static_cast<unsigned>(n_blocks * kv_heads * k_gqa_halves),
                    static_cast<unsigned>(kv_count));
    pack_gqa_seal_blocks_kernel<B><<<grid, k_pack_nt, k_smem, stream>>>(
        k_src, k_win, v_src, v_win, kv_heads, pos0, b_start, n_blocks, kv_base, k_cache, v_cache,
        aux_cache);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_pack_gqa_seal(const GqaPackKv& args, cudaStream_t stream) {
    const int kv_heads = args.shape.kv_heads;
    if (args.pos_dev == nullptr) {
        const int64_t n_end = args.pos0 + args.tokens;
        const int64_t earliest = std::max<int64_t>(k_seal_sink, args.pos0 - k_seal_delta);
        const int64_t b_start = earliest / k_seal_blk;
        const int64_t seal_hi =
            std::max<int64_t>(k_seal_sink, n_end - k_seal_delta + k_seal_blk - 1);
        const int64_t b_end = seal_hi / k_seal_blk;
        if (b_end > b_start) {
            const int n_blocks = static_cast<int>(b_end - b_start);
            const auto* const ks = static_cast<const uint16_t*>(args.k);
            const auto* const kw = static_cast<const uint16_t*>(args.k_win);
            const auto* const vs = static_cast<const uint16_t*>(args.v);
            const auto* const vw = static_cast<const uint16_t*>(args.v_win);
            auto* const kc = static_cast<char*>(args.k_cache);
            auto* const vc = static_cast<char*>(args.v_cache);
            auto* const ac = static_cast<char*>(args.aux_cache);
            if constexpr (B_K == B_V) {
                launch_pack_gqa_seal_blocks<B_K>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 0, 2, kc, vc, ac, stream);
            } else {
                launch_pack_gqa_seal_blocks<B_K>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 0, 1, kc, vc, ac, stream);
                launch_pack_gqa_seal_blocks<B_V>(ks, kw, vs, vw, kv_heads, args.pos0, b_start,
                                                 n_blocks, 1, 1, kc, vc, ac, stream);
            }
        }
    }

    const int max_tail_toks = args.pos_dev != nullptr ? args.tokens : std::min(args.tokens, k_seal_sink + k_seal_ring);
    if (max_tail_toks > 0) {
        const unsigned grid =
            static_cast<unsigned>((max_tail_toks * kv_heads * k_gqa_halves + 7) / 8);
        pack_gqa_seal_tail_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            kv_heads, args.pos0, args.pos_dev, static_cast<uint16_t*>(args.k_sink),
            static_cast<uint16_t*>(args.v_sink), static_cast<uint16_t*>(args.k_win),
            static_cast<uint16_t*>(args.v_win));
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int B>
void launch_gqa_seal_step(const GqaSealStepParams& p, int kv_count, cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(ViterbiWarpSmem<B>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(gqa_seal_step_kernel<B>, k_smem);
        return true;
    });
    const int total_warps = p.m * p.count * p.kv_heads * k_gqa_halves;
    const dim3 grid(static_cast<unsigned>(total_warps), static_cast<unsigned>(kv_count));
    gqa_seal_step_kernel<B><<<grid, 32, k_smem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_gqa_seal_step(const GqaSealStep& args, cudaStream_t stream) {
    for (int base = 0; base < args.layers; base += k_seal_batch_layers) {
        const int n = std::min(k_seal_batch_layers, args.layers - base);
        if constexpr (B_K == B_V) {
            GqaSealStepParams p{};
            p.pos = args.pos;
            p.m = args.m;
            p.kv_base = 0;
            p.count = n;
            p.kv_heads = args.shape.kv_heads;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                p.cache[0][i] = args.k_cache[src];
                p.cache[1][i] = args.v_cache[src];
                p.aux[i] = args.aux_cache[src];
                p.win[0][i] = args.k_win[src];
                p.win[1][i] = args.v_win[src];
            }
            launch_gqa_seal_step<B_K>(p, 2, stream);
        } else {
            GqaSealStepParams pk{};
            pk.pos = args.pos;
            pk.m = args.m;
            pk.kv_base = 0;
            pk.count = n;
            pk.kv_heads = args.shape.kv_heads;
            GqaSealStepParams pv = pk;
            pv.kv_base = 1;
            for (int i = 0; i < n; ++i) {
                const int src = base + i;
                pk.cache[0][i] = args.k_cache[src];
                pk.aux[i] = args.aux_cache[src];
                pk.win[0][i] = args.k_win[src];
                pv.cache[0][i] = args.v_cache[src];
                pv.aux[i] = args.aux_cache[src];
                pv.win[0][i] = args.v_win[src];
            }
            launch_gqa_seal_step<B_K>(pk, 1, stream);
            launch_gqa_seal_step<B_V>(pv, 1, stream);
        }
    }
}

template <class Tag>
void run_gqa_decode(const GqaDecode& args, int splits, bool use_shared_multi, int gate_hs,
                    int gate_rs, float scale_log2e, cudaStream_t stream) {
    if (use_shared_multi) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaMultiSmem<Tag::k_is_seal>::k_bytes);
        static cuda::DeviceCache<bool> attr_ok;
        (void)attr_ok.get([] {
            configure_max_smem(gqa_decode_dense_multi_kernel<Tag>, k_smem);
            return true;
        });
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        1u);
        gqa_decode_dense_multi_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, scale_log2e, static_cast<float*>(args.scratch),
            static_cast<uint16_t*>(args.out), args.out_q8_qs, args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    } else {
        constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSmem<Tag::k_is_seal>::k_bytes);
        if constexpr (Tag::k_is_seal) {
            static cuda::DeviceCache<bool> attr_ok;
            (void)attr_ok.get([] {
                configure_max_smem(gqa_decode_kernel<Tag>, k_smem);
                return true;
            });
        }

        const int gqa = args.shape.gqa();
        const int q_groups = (gqa + k_gqa_nw - 1) / k_gqa_nw;
        const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(args.m * q_groups));
        gqa_decode_kernel<Tag><<<grid, k_gqa_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, args.m, splits,
            args.pos0, args.pos_dev, args.selected_blocks, args.top_blocks, args.compress_ratio,
            args.budget_tokens, scale_log2e, static_cast<float*>(args.scratch),
            static_cast<uint16_t*>(args.out), args.out_q8_qs, args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    }

    if (splits > 1) {
        const unsigned rgrid = static_cast<unsigned>(args.m * args.shape.q_heads);
        gqa_reduce_splits_kernel<Tag::k_is_seal><<<rgrid, 128, 0, stream>>>(
            static_cast<const float*>(args.scratch), static_cast<const uint16_t*>(args.gate),
            gate_hs, gate_rs, args.shape.q_heads, splits, static_cast<uint16_t*>(args.out),
            args.out_q8_qs, args.out_q8_ds);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

void gqa_pack_kv(const GqaPackKv& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_pack_kv: invalid shape");
    SEPPIA_CHECK(args.k != nullptr && args.v != nullptr, "gqa_pack_kv: null k/v");
    auto s = static_cast<cudaStream_t>(stream);

    if (args.format == kv::Format::bf16) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_pack_kv: null bf16 cache");
        const unsigned grid =
            static_cast<unsigned>((args.tokens * args.shape.kv_heads + 7) / 8);
        pack_gqa_bf16_kernel<<<grid, 256, 0, s>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            args.shape.kv_heads, args.pos0, args.pos_dev, static_cast<uint16_t*>(args.k_cache),
            static_cast<uint16_t*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (args.format == kv::Format::fp8) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_pack_kv: null fp8 cache");
        const unsigned grid =
            static_cast<unsigned>((args.tokens * args.shape.kv_heads + 7) / 8);
        pack_gqa_fp8_kernel<<<grid, 256, 0, s>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v), args.tokens,
            args.shape.kv_heads, args.pos0, args.pos_dev, static_cast<uint8_t*>(args.k_cache),
            static_cast<uint8_t*>(args.v_cache));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(kv::is_sealed(args.format), "gqa_pack_kv: unsupported format");
    SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                     args.v_win != nullptr,
                 "gqa_pack_kv: null seal sink/win");
    dispatch_seal_format(args.format, [&](auto tag) {
        run_pack_gqa_seal<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

void gqa_seal_step(const GqaSealStep& args, Stream stream) {
    if (args.m <= 0 || args.layers <= 0) return;
    validate_gqa_shape(args.shape, "gqa_seal_step: invalid shape");
    SEPPIA_CHECK(args.pos != nullptr && args.m <= k_gqa_max_m &&
                     args.layers <= kv::k_max_full_visits,
                 "gqa_seal_step: invalid args");
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        run_gqa_seal_step<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

std::size_t gqa_decode_scratch_bytes(int max_m, const GqaShape& shape) noexcept {
    if (max_m <= 0 || shape.q_heads <= 0) return 0;
    return static_cast<std::size_t>(max_m) * static_cast<std::size_t>(shape.q_heads) *
           k_gqa_max_splits * k_part_stride * sizeof(float);
}

void gqa_decode(const GqaDecode& args, Stream stream) {
    validate_gqa_shape(args.shape, "gqa_decode: invalid shape");
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_gqa_max_m, "gqa_decode: invalid m");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_decode: null q/out");
    SEPPIA_CHECK(args.compress_ratio >= 1, "gqa_decode: invalid compress_ratio");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_decode: null seal sink/win");
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_decode: null kv cache");
    }

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs = args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    const std::size_t need_scratch = gqa_decode_scratch_bytes(args.m, args.shape);
    const bool has_scratch = (args.scratch != nullptr && args.scratch_bytes >= need_scratch);

    int eff_keys = 0;
    if (args.pos_dev != nullptr) {
        eff_keys = args.selected_blocks != nullptr && args.top_blocks > 0
                       ? std::max(args.budget_tokens, args.top_blocks * args.compress_ratio)
                       : (args.max_ctx_tokens > 0 ? args.max_ctx_tokens : 2048);
    } else {
        const int ctx_hi = static_cast<int>(args.pos0 + args.m);
        const bool sparse_now =
            (args.selected_blocks != nullptr && args.top_blocks > 0 && ctx_hi > args.budget_tokens);
        eff_keys = sparse_now ? (args.top_blocks * args.compress_ratio + args.compress_ratio)
                              : ctx_hi;
    }

    const bool use_shared_multi =
        (args.m >= 2 && args.m <= k_gqa_max_m && args.selected_blocks == nullptr &&
         args.shape.gqa() <= 8);
    const int q_groups = (args.shape.gqa() + k_gqa_nw - 1) / k_gqa_nw;
    const int base_ctas =
        use_shared_multi ? std::max(1, args.shape.kv_heads)
                         : std::max(1, args.m * args.shape.kv_heads * q_groups);
    const int max_sp = std::clamp(128 / base_ctas, 1, k_gqa_max_splits);

    int splits = 1;
    if (has_scratch && eff_keys > 16) {
        splits = std::min(max_sp, (eff_keys + 15) / 16);
    }

    auto s = static_cast<cudaStream_t>(stream);
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_decode<decltype(tag)>(args, splits, use_shared_multi, gate_hs, gate_rs,
                                      scale_log2e, s);
    });
}

}  // namespace seppia::kernels::attn
