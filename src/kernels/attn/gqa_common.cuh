#pragma once

#include "core/cuda/device_cache.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/attn/seal_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::attn::detail {

inline constexpr int k_gqa_nw = 8;
inline constexpr int k_gqa_nt = k_gqa_nw * 32;
inline constexpr int k_gqa_tile = 8;
inline constexpr int k_gqa_d = k_gqa_head_dim;
inline constexpr int k_gqa_halves = k_gqa_seal_halves;

enum class GqaKvKind : int { bf16 = 0, fp8 = 1, seal = 2 };

template <GqaKvKind Kind, int BK = 0, int BV = 0>
struct GqaFmtTag {
    static constexpr GqaKvKind k_kind = Kind;
    static constexpr int k_bk = BK;
    static constexpr int k_bv = BV;
    static constexpr bool k_is_seal = (Kind == GqaKvKind::seal);
};

template <bool IsSeal>
struct GqaSmem {
    static constexpr int k_lut_off = 0;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<2>() : 0;
    static constexpr int k_k_off = k_lut_off + k_lut_bytes;
    static constexpr int k_v_off = k_k_off + k_gqa_tile * k_gqa_d * 4;
    static constexpr int k_scores_off = k_v_off + k_gqa_tile * k_gqa_d * 4;
    static constexpr int k_toks_off = k_scores_off + k_gqa_nw * k_gqa_tile * 4;
    static constexpr int k_bytes = k_toks_off + k_gqa_tile * 4;
};

template <int B, int LutMode>
__device__ __forceinline__ void decode_seal_half_token(const char* __restrict__ blk_half,
                                                       const char* __restrict__ aux_half, int kv,
                                                       int slot, const uint16_t* __restrict__ lut,
                                                       int lane, float (&out)[4]) {
    constexpr int k_nw_tok = 4 * B;
    const uint64_t pol = l2::policy<l2::Evict::first>();
    const char* const words_ptr = blk_half + slot * B * 16;
    // Warp-shuffle circular word broadcast avoids local-memory array indexing spills.
    const uint32_t w_lane =
        (lane < k_nw_tok) ? ld_blk4<true, l2::Evict::first>(words_ptr + 4 * lane, pol) : 0u;
    const int bit0 = B * 4 * lane;
    const int wi0 = bit0 >> 5;
    const int rel0 = bit0 & 31;
    const int wi1 = (wi0 + 1 < k_nw_tok) ? (wi0 + 1) : 0;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, w_lane, wi0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, w_lane, wi1);
    uint32_t s2 = 0u;
    if constexpr (B == 3) {
        const int wi2 = (wi1 + 1 < k_nw_tok) ? (wi1 + 1) : 0;
        s2 = __shfl_sync(0xFFFFFFFFu, w_lane, wi2);
    } else {
        (void)s2;
    }

    const float a_sc = bf16_bits_to_f32(l2::ld_u16_hinted<l2::Evict::first>(
        reinterpret_cast<const uint16_t*>(blk_half + B * 256) + slot, pol));
    const uint32_t u_pack = l2::ld_u16_hinted<l2::Evict::first>(
        reinterpret_cast<const uint16_t*>(aux_half + kv * 64 + 2 * lane), pol);
    const float m_val = bf16_bits_to_f32(l2::ld_u16_hinted<l2::Evict::first>(
        reinterpret_cast<const uint16_t*>(aux_half + 128 + kv * 2), pol));

#pragma unroll
    for (int e = 0; e < 4; ++e) {
        uint32_t w10;
        if constexpr (B != 3) {
            w10 = __funnelshift_r(s0, s1, rel0 + B * e) & 0x3FFu;
        } else {
            w10 = extract_w10<B>(s0, s1, s2, rel0 + B * e);
        }
        const uint16_t h16 = read_seal_lut<LutMode>(lut, w10, lane);
        const float mu = m_val * static_cast<float>(static_cast<int>((u_pack >> (4 * e)) & 0xFu) - 8);
        out[e] = fmaf(a_sc, __half2float(__ushort_as_half(h16)), mu);
    }
}

template <class Tag>
__device__ __forceinline__ void load_gqa_kv_token(const void* __restrict__ k_cache,
                                                  const void* __restrict__ v_cache,
                                                  const void* __restrict__ aux_cache,
                                                  const void* __restrict__ k_sink,
                                                  const void* __restrict__ v_sink,
                                                  const void* __restrict__ k_win,
                                                  const void* __restrict__ v_win, int kv_heads,
                                                  int g, int tok, int boundary,
                                                  const uint16_t* __restrict__ lut, int lane,
                                                  float* __restrict__ dst_k,
                                                  float* __restrict__ dst_v) {
    float k0[4], k1[4], v0[4], v1[4];
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const std::size_t base =
            (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint16_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint16_t*>(v_cache) + base;
        load_bf16x4(kc + 4 * lane, k0);
        load_bf16x4(kc + 128 + 4 * lane, k1);
        load_bf16x4(vc + 4 * lane, v0);
        load_bf16x4(vc + 128 + 4 * lane, v1);
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        const std::size_t base =
            (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint8_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint8_t*>(v_cache) + base;
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 4 * lane), k0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(kc + 128 + 4 * lane), k1);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 4 * lane), v0);
        fp8x::unpack_e4m3x4(*reinterpret_cast<const uint32_t*>(vc + 128 + 4 * lane), v1);
    } else {
        if (tok < k_seal_sink) {
            const std::size_t base =
                (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d;
            const auto* const ks = static_cast<const uint16_t*>(k_sink) + base;
            const auto* const vs = static_cast<const uint16_t*>(v_sink) + base;
            load_bf16x4(ks + 4 * lane, k0);
            load_bf16x4(ks + 128 + 4 * lane, k1);
            load_bf16x4(vs + 4 * lane, v0);
            load_bf16x4(vs + 128 + 4 * lane, v1);
        } else if (tok >= boundary) {
            const int rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
            const std::size_t base =
                (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d;
            const auto* const kw = static_cast<const uint16_t*>(k_win) + base;
            const auto* const vw = static_cast<const uint16_t*>(v_win) + base;
            load_bf16x4(kw + 4 * lane, k0);
            load_bf16x4(kw + 128 + 4 * lane, k1);
            load_bf16x4(vw + 4 * lane, v0);
            load_bf16x4(vw + 128 + 4 * lane, v1);
        } else {
            constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
            constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
            const int bi = tok >> 4;
            const int slot = tok & 15;
            const std::size_t hb0 = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves;
            const std::size_t hb1 = hb0 + 1;
            const auto* const kc = static_cast<const char*>(k_cache);
            const auto* const vc = static_cast<const char*>(v_cache);
            const auto* const ac = static_cast<const char*>(aux_cache);
            decode_seal_half_token<Tag::k_bk, 2>(kc + hb0 * k_kb, ac + hb0 * k_seal_aux_bytes, 0,
                                                 slot, lut, lane, k0);
            decode_seal_half_token<Tag::k_bk, 2>(kc + hb1 * k_kb, ac + hb1 * k_seal_aux_bytes, 0,
                                                 slot, lut, lane, k1);
            decode_seal_half_token<Tag::k_bv, 2>(vc + hb0 * k_vb, ac + hb0 * k_seal_aux_bytes, 1,
                                                 slot, lut, lane, v0);
            decode_seal_half_token<Tag::k_bv, 2>(vc + hb1 * k_vb, ac + hb1 * k_seal_aux_bytes, 1,
                                                 slot, lut, lane, v1);
        }
    }

    *reinterpret_cast<float4*>(dst_k + 4 * lane) = make_float4(k0[0], k0[1], k0[2], k0[3]);
    *reinterpret_cast<float4*>(dst_k + 128 + 4 * lane) = make_float4(k1[0], k1[1], k1[2], k1[3]);
    *reinterpret_cast<float4*>(dst_v + 4 * lane) = make_float4(v0[0], v0[1], v0[2], v0[3]);
    *reinterpret_cast<float4*>(dst_v + 128 + 4 * lane) = make_float4(v1[0], v1[1], v1[2], v1[3]);
}

template <class Tag>
__device__ __forceinline__ void load_gqa_kv_token_bf16(
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
    const void* __restrict__ v_sink, const void* __restrict__ k_win,
    const void* __restrict__ v_win, int kv_heads, int g, int tok, int boundary,
    const uint16_t* __restrict__ lut, int lane, uint16_t* __restrict__ dst_k,
    uint16_t* __restrict__ dst_v) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        const uint64_t pol = l2::policy<l2::Evict::first>();
        const std::size_t base =
            (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const uint16_t*>(k_cache) + base;
        const auto* const vc = static_cast<const uint16_t*>(v_cache) + base;
        *reinterpret_cast<uint4*>(dst_k + 8 * lane) =
            l2::ld_kv<l2::Evict::first>(kc + 8 * lane, pol);
        *reinterpret_cast<uint4*>(dst_v + 8 * lane) =
            l2::ld_kv<l2::Evict::first>(vc + 8 * lane, pol);
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        const uint64_t pol = l2::policy<l2::Evict::first>();
        const std::size_t base =
            (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d;
        const auto* const kc = static_cast<const char*>(k_cache) + base;
        const auto* const vc = static_cast<const char*>(v_cache) + base;
        float k0[4], k1[4], v0[4], v1[4];
        fp8x::unpack_e4m3x4(ld_blk4<true, l2::Evict::first>(kc + 4 * lane, pol), k0);
        fp8x::unpack_e4m3x4(ld_blk4<true, l2::Evict::first>(kc + 128 + 4 * lane, pol), k1);
        fp8x::unpack_e4m3x4(ld_blk4<true, l2::Evict::first>(vc + 4 * lane, pol), v0);
        fp8x::unpack_e4m3x4(ld_blk4<true, l2::Evict::first>(vc + 128 + 4 * lane, pol), v1);
        store_bf16x4(dst_k + 4 * lane, k0);
        store_bf16x4(dst_k + 128 + 4 * lane, k1);
        store_bf16x4(dst_v + 4 * lane, v0);
        store_bf16x4(dst_v + 128 + 4 * lane, v1);
    } else {
        if (tok < k_seal_sink) {
            const std::size_t base =
                (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d;
            const auto* const ks = static_cast<const uint16_t*>(k_sink) + base;
            const auto* const vs = static_cast<const uint16_t*>(v_sink) + base;
            *reinterpret_cast<uint4*>(dst_k + 8 * lane) =
                __ldg(reinterpret_cast<const uint4*>(ks + 8 * lane));
            *reinterpret_cast<uint4*>(dst_v + 8 * lane) =
                __ldg(reinterpret_cast<const uint4*>(vs + 8 * lane));
        } else if (tok >= boundary) {
            const int rslot = (tok - k_seal_sink) & (k_seal_ring - 1);
            const std::size_t base =
                (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_gqa_d;
            const auto* const kw = static_cast<const uint16_t*>(k_win) + base;
            const auto* const vw = static_cast<const uint16_t*>(v_win) + base;
            *reinterpret_cast<uint4*>(dst_k + 8 * lane) =
                __ldg(reinterpret_cast<const uint4*>(kw + 8 * lane));
            *reinterpret_cast<uint4*>(dst_v + 8 * lane) =
                __ldg(reinterpret_cast<const uint4*>(vw + 8 * lane));
        } else {
            constexpr std::size_t k_kb = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
            constexpr std::size_t k_vb = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
            const int bi = tok >> 4;
            const int slot = tok & 15;
            const std::size_t hb0 = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves;
            const std::size_t hb1 = hb0 + 1;
            const auto* const kc = static_cast<const char*>(k_cache);
            const auto* const vc = static_cast<const char*>(v_cache);
            const auto* const ac = static_cast<const char*>(aux_cache);
            float k0[4], k1[4], v0[4], v1[4];
            decode_seal_half_token<Tag::k_bk, 2>(kc + hb0 * k_kb, ac + hb0 * k_seal_aux_bytes, 0,
                                                 slot, lut, lane, k0);
            decode_seal_half_token<Tag::k_bk, 2>(kc + hb1 * k_kb, ac + hb1 * k_seal_aux_bytes, 0,
                                                 slot, lut, lane, k1);
            decode_seal_half_token<Tag::k_bv, 2>(vc + hb0 * k_vb, ac + hb0 * k_seal_aux_bytes, 1,
                                                 slot, lut, lane, v0);
            decode_seal_half_token<Tag::k_bv, 2>(vc + hb1 * k_vb, ac + hb1 * k_seal_aux_bytes, 1,
                                                 slot, lut, lane, v1);
            store_bf16x4(dst_k + 4 * lane, k0);
            store_bf16x4(dst_k + 128 + 4 * lane, k1);
            store_bf16x4(dst_v + 4 * lane, v0);
            store_bf16x4(dst_v + 128 + 4 * lane, v1);
        }
    }
}

__device__ __forceinline__ void gqa_attend_tile(const float (&q0)[4], const float (&q1)[4],
                                                const float* __restrict__ s_k,
                                                const float* __restrict__ s_v,
                                                float* __restrict__ s_row_scores, int n_tile,
                                                float scale_log2e, int lane, float& m, float& l,
                                                float (&acc0)[4], float (&acc1)[4]) {
    float tile_max = m;
    for (int j = 0; j < n_tile; ++j) {
        const float4 k0 = *reinterpret_cast<const float4*>(s_k + j * k_gqa_d + 4 * lane);
        const float4 k1 = *reinterpret_cast<const float4*>(s_k + j * k_gqa_d + 128 + 4 * lane);
        float d = fmaf(q0[0], k0.x, fmaf(q0[1], k0.y, fmaf(q0[2], k0.z, q0[3] * k0.w)));
        d = fmaf(q1[0], k1.x, fmaf(q1[1], k1.y, fmaf(q1[2], k1.z, fmaf(q1[3], k1.w, d))));
        const float s = warp_reduce_sum(d) * scale_log2e;
        if (lane == 0) s_row_scores[j] = s;
        tile_max = fmaxf(tile_max, s);
    }
    __syncwarp();

    if (tile_max > m) {
        const float alpha = ex2_approx_ftz(m - tile_max);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc0[e] *= alpha;
            acc1[e] *= alpha;
        }
        l *= alpha;
        m = tile_max;
    }

    for (int j = 0; j < n_tile; ++j) {
        const float p = ex2_approx_ftz(s_row_scores[j] - m);
        l += p;
        const float4 v0 = *reinterpret_cast<const float4*>(s_v + j * k_gqa_d + 4 * lane);
        const float4 v1 = *reinterpret_cast<const float4*>(s_v + j * k_gqa_d + 128 + 4 * lane);
        acc0[0] = fmaf(p, v0.x, acc0[0]);
        acc0[1] = fmaf(p, v0.y, acc0[1]);
        acc0[2] = fmaf(p, v0.z, acc0[2]);
        acc0[3] = fmaf(p, v0.w, acc0[3]);
        acc1[0] = fmaf(p, v1.x, acc1[0]);
        acc1[1] = fmaf(p, v1.y, acc1[1]);
        acc1[2] = fmaf(p, v1.z, acc1[2]);
        acc1[3] = fmaf(p, v1.w, acc1[3]);
    }
}

__device__ __forceinline__ int32_t gqa_f32x4_to_i8x4(float a, float b, float c, float d,
                                                     float inv_d) {
    const uint32_t q0 =
        static_cast<uint32_t>(max(-127, min(127, __float2int_rn(a * inv_d)))) & 0xFFu;
    const uint32_t q1 =
        static_cast<uint32_t>(max(-127, min(127, __float2int_rn(b * inv_d)))) & 0xFFu;
    const uint32_t q2 =
        static_cast<uint32_t>(max(-127, min(127, __float2int_rn(c * inv_d)))) & 0xFFu;
    const uint32_t q3 =
        static_cast<uint32_t>(max(-127, min(127, __float2int_rn(d * inv_d)))) & 0xFFu;
    return static_cast<int32_t>(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
}

__device__ __forceinline__ void gqa_emit_q8_block4(const float (&v)[4], int lane, int blk_idx,
                                                   int32_t* __restrict__ q8_qs,
                                                   float* __restrict__ q8_ds) {
    float b[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) b[e] = __bfloat162float(__float2bfloat16_rn(v[e]));
    float amax = fmaxf(fmaxf(fabsf(b[0]), fabsf(b[1])), fmaxf(fabsf(b[2]), fabsf(b[3])));
    const uint32_t gmask = 0xFFu << (lane & ~7);
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f * __frcp_rn(amax)) : 0.0f;
    q8_qs[static_cast<std::size_t>(blk_idx) * 8 + (lane & 7)] =
        gqa_f32x4_to_i8x4(b[0], b[1], b[2], b[3], inv_d);
    if ((lane & 7) == 0) {
        q8_ds[static_cast<std::size_t>(blk_idx) * 2] = d;
        q8_ds[static_cast<std::size_t>(blk_idx) * 2 + 1] = 0.0f;
    }
}

template <bool IsSeal>
__device__ __forceinline__ void gqa_store_out(float (&o0)[4], float (&o1)[4], float inv_l,
                                              const uint16_t* __restrict__ gate_ptr,
                                              uint16_t* __restrict__ out_ptr, int lane,
                                              int32_t* __restrict__ q8_qs = nullptr,
                                              float* __restrict__ q8_ds = nullptr,
                                              int item = 0) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        o0[e] *= inv_l;
        o1[e] *= inv_l;
    }
    if constexpr (IsSeal) {
        unrotate_seal(o0, lane);
        unrotate_seal(o1, lane);
    }
    if (gate_ptr != nullptr) {
        float g0[4], g1[4];
        load_bf16x4(gate_ptr + 4 * lane, g0);
        load_bf16x4(gate_ptr + 128 + 4 * lane, g1);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            o0[e] *= sigmoid_fast(g0[e]);
            o1[e] *= sigmoid_fast(g1[e]);
        }
    }
    store_bf16x4(out_ptr + 4 * lane, o0);
    store_bf16x4(out_ptr + 128 + 4 * lane, o1);
    if (q8_qs != nullptr && q8_ds != nullptr) {
        const int blk_base = item * 8 + (lane >> 3);
        gqa_emit_q8_block4(o0, lane, blk_base, q8_qs, q8_ds);
        gqa_emit_q8_block4(o1, lane, blk_base + 4, q8_qs, q8_ds);
    }
}

template <class Fn>
inline void dispatch_gqa_format(kv::Format fmt, Fn&& fn) {
    switch (fmt) {
        case kv::Format::bf16:   fn(GqaFmtTag<GqaKvKind::bf16>{}); return;
        case kv::Format::fp8:    fn(GqaFmtTag<GqaKvKind::fp8>{}); return;
        case kv::Format::seal4:  fn(GqaFmtTag<GqaKvKind::seal, 4, 4>{}); return;
        case kv::Format::seal42: fn(GqaFmtTag<GqaKvKind::seal, 4, 2>{}); return;
        case kv::Format::seal3:  fn(GqaFmtTag<GqaKvKind::seal, 3, 3>{}); return;
        case kv::Format::seal2:  fn(GqaFmtTag<GqaKvKind::seal, 2, 2>{}); return;
        default: SEPPIA_CHECK(false, "gqa: unsupported KV format");
    }
}

inline void validate_gqa_shape(const GqaShape& shape, const char* tag) {
    SEPPIA_CHECK(shape.head_dim == k_gqa_head_dim, tag);
    SEPPIA_CHECK(shape.kv_heads > 0 && shape.q_heads > 0 && (shape.q_heads % shape.kv_heads) == 0,
                 tag);
}

}  // namespace seppia::kernels::attn::detail
