#include "models/qwen4/qwen4_kernels.h"

#include "core/cuda/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/quant_blocks.cuh"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace seppia::models::qwen4::kernels_q4 {
namespace {

constexpr int k_threads = 256;

struct alignas(16) Bf16x8 {
    __nv_bfloat162 p0;
    __nv_bfloat162 p1;
    __nv_bfloat162 p2;
    __nv_bfloat162 p3;
};
static_assert(sizeof(Bf16x8) == 16 && alignof(Bf16x8) == 16);

inline bool is_aligned_16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline bool is_aligned_4(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ int32_t pack_q8x4(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    return static_cast<int32_t>((static_cast<uint32_t>(q0) & 0xFFu) |
                                ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                                ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                                ((static_cast<uint32_t>(q3) & 0xFFu) << 24));
}

__device__ __forceinline__ void emit_q8_1_lane4(Bf16x8 v, int32_t* dst_qs, float2* dst_ds,
                                                int sub4) {
    const float f0 = __low2float(v.p0), f1 = __high2float(v.p0);
    const float f2 = __low2float(v.p1), f3 = __high2float(v.p1);
    const float f4 = __low2float(v.p2), f5 = __high2float(v.p2);
    const float f6 = __low2float(v.p3), f7 = __high2float(v.p3);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
    const int32_t q0 = qv(f0), q1 = qv(f1), q2 = qv(f2), q3 = qv(f3);
    const int32_t q4 = qv(f4), q5 = qv(f5), q6 = qv(f6), q7 = qv(f7);
    reinterpret_cast<int2*>(dst_qs)[sub4] =
        make_int2(pack_q8x4(q0, q1, q2, q3), pack_q8x4(q4, q5, q6, q7));
    int32_t qsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
    qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
    if (sub4 == 0) *dst_ds = make_float2(d, d * static_cast<float>(qsum));
}

__device__ __forceinline__ void emit_q8_1_warp32(float xf, int32_t* dst_qs, float2* dst_ds,
                                                 int lane) {
    float amax = fabsf(xf);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(xf * inv_d)));
    const uint32_t b0 = static_cast<uint32_t>(q) & 0xFFu;
    const uint32_t b1 = __shfl_xor_sync(0xFFFFFFFFu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xFFFFFFFFu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xFFFFFFFFu, b1, 2);
    if ((lane & 3) == 0) {
        dst_qs[lane >> 2] = static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    int32_t qsum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    if (lane == 0) *dst_ds = make_float2(d, d * static_cast<float>(qsum));
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < (k_threads >> 5)) ? smem[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

template <bool HasShared, bool AccumSs>
__device__ __forceinline__ __nv_bfloat162 combine_pair(__nv_bfloat162 h_pair, float b0, float b1,
                                                       __nv_bfloat162 s_pair, float sh_g,
                                                       float inj, float& ss) {
    float a0 = b0;
    float a1 = b1;
    if constexpr (HasShared) {
        const __nv_bfloat162 sh_blk = __floats2bfloat162_rn(
            fmaf(sh_g, __low2float(s_pair), a0), fmaf(sh_g, __high2float(s_pair), a1));
        a0 = __low2float(sh_blk);
        a1 = __high2float(sh_blk);
    }
    const __nv_bfloat162 h_new = __floats2bfloat162_rn(
        fmaf(inj, a0, __low2float(h_pair)), fmaf(inj, a1, __high2float(h_pair)));
    if constexpr (AccumSs) {
        const float v0 = __low2float(h_new);
        const float v1 = __high2float(h_new);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
    }
    return h_new;
}

__global__ void __launch_bounds__(k_threads)
broadcast_hc_init_vec8_kernel(const Bf16x8* __restrict__ embed, Bf16x8* __restrict__ hc_state,
                              int tokens, int n_vec, int hc_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * n_vec;
    if (idx >= total) return;
    const std::size_t d = idx % static_cast<std::size_t>(n_vec);
    const std::size_t t = idx / (static_cast<std::size_t>(hc_count) * n_vec);
    hc_state[idx] = embed[t * static_cast<std::size_t>(n_vec) + d];
}

__global__ void __launch_bounds__(k_threads)
broadcast_hc_init_kernel(const __nv_bfloat16* __restrict__ embed,
                         __nv_bfloat16* __restrict__ hc_state, int tokens, int hidden,
                         int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
    if (idx >= total) return;
    const std::size_t d = idx % static_cast<std::size_t>(hidden);
    const std::size_t t = idx / (static_cast<std::size_t>(hc_count) * hidden);
    hc_state[idx] = embed[t * static_cast<std::size_t>(hidden) + d];
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_vec8_kernel(const Bf16x8* x, const float4* __restrict__ w,
                                  Bf16x8* out, int groups, int group_dim, float eps) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = group_dim >> 3;
    const std::size_t row_off = static_cast<std::size_t>(tg) * n_vec + tid;

    Bf16x8 xv{};
    float ss = 0.0f;
    if (tid < n_vec) {
        xv = x[row_off];
        const float v0 = __low2float(xv.p0);
        const float v1 = __high2float(xv.p0);
        const float v2 = __low2float(xv.p1);
        const float v3 = __high2float(xv.p1);
        const float v4 = __low2float(xv.p2);
        const float v5 = __high2float(xv.p2);
        const float v6 = __low2float(xv.p3);
        const float v7 = __high2float(xv.p3);
        ss = fmaf(v0, v0, ss);
        ss = fmaf(v1, v1, ss);
        ss = fmaf(v2, v2, ss);
        ss = fmaf(v3, v3, ss);
        ss = fmaf(v4, v4, ss);
        ss = fmaf(v5, v5, ss);
        ss = fmaf(v6, v6, ss);
        ss = fmaf(v7, v7, ss);
    }

    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    if (tid < n_vec) {
        const std::size_t w4_off = (static_cast<std::size_t>(g) * n_vec + tid) * 2;
        const float4 w0 = w[w4_off];
        const float4 w1 = w[w4_off + 1];
        Bf16x8 yv{};
        yv.p0 = __floats2bfloat162_rn(__low2float(xv.p0) * inv_rms * w0.x,
                                      __high2float(xv.p0) * inv_rms * w0.y);
        yv.p1 = __floats2bfloat162_rn(__low2float(xv.p1) * inv_rms * w0.z,
                                      __high2float(xv.p1) * inv_rms * w0.w);
        yv.p2 = __floats2bfloat162_rn(__low2float(xv.p2) * inv_rms * w1.x,
                                      __high2float(xv.p2) * inv_rms * w1.y);
        yv.p3 = __floats2bfloat162_rn(__low2float(xv.p3) * inv_rms * w1.z,
                                      __high2float(xv.p3) * inv_rms * w1.w);
        out[row_off] = yv;
    }
}

__global__ void __launch_bounds__(k_threads)
grouped_rms_norm_bf16_kernel(const __nv_bfloat16* x, const float* __restrict__ w,
                             __nv_bfloat16* out, int groups, int group_dim,
                             float eps) {
    __shared__ float smem[k_threads >> 5];
    const int tg = static_cast<int>(blockIdx.x);
    const int g = tg % groups;
    const std::size_t row_off = static_cast<std::size_t>(tg) * group_dim;
    const std::size_t w_off = static_cast<std::size_t>(g) * group_dim;

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(group_dim) + eps);
    for (int d = static_cast<int>(threadIdx.x); d < group_dim; d += k_threads) {
        const float v = __bfloat162float(x[row_off + d]);
        out[row_off + d] = __float2bfloat16_rn(v * inv_rms * w[w_off + d]);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_silu_div_and_inject_kernel(const __nv_bfloat16* __restrict__ src,
                              const __nv_bfloat16* __restrict__ raw_inject,
                              __nv_bfloat16* __restrict__ lo_out, float* __restrict__ inject_out,
                              int lo_dim, int hc_count, bool merged_inject,
                              int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int src_stride = merged_inject ? (lo_dim + hc_count) : lo_dim;
    const std::size_t src_row = static_cast<std::size_t>(t) * src_stride;
    const std::size_t lo_row = static_cast<std::size_t>(t) * lo_dim;
    const float inv_hc = 1.0f / static_cast<float>(hc_count);

    if (q8_qs != nullptr && lo_dim == k_threads) {
        const float v = __bfloat162float(src[src_row + tid]) * inv_hc;
        const __nv_bfloat16 bf = __float2bfloat16_rn(silu_f32(v));
        lo_out[lo_row + tid] = bf;
        const std::size_t blk = static_cast<std::size_t>(t) * 8 + static_cast<std::size_t>(tid >> 5);
        emit_q8_1_warp32(__bfloat162float(bf), q8_qs + blk * 8, q8_ds + blk, tid & 31);
    } else {
        for (int c = tid; c < lo_dim; c += k_threads) {
            const float v = __bfloat162float(src[src_row + c]) * inv_hc;
            lo_out[lo_row + c] = __float2bfloat16_rn(silu_f32(v));
        }
    }
    if (inject_out != nullptr && (merged_inject || raw_inject != nullptr)) {
        const __nv_bfloat16* const inj_src =
            merged_inject ? (src + src_row + lo_dim)
                          : (raw_inject + static_cast<std::size_t>(t) * hc_count);
        for (int j = tid; j < hc_count; j += k_threads) {
            const float v = __bfloat162float(inj_src[j]) * inv_hc;
            inject_out[static_cast<std::size_t>(t) * hc_count + j] = 2.0f * sigmoid_f32(v);
        }
    }
}

__global__ void __launch_bounds__(64)
hc_pre_mix_wide_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                       __nv_bfloat16* __restrict__ mixed, int hidden, int hc_count,
                       __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                       int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int t = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
                            static_cast<std::size_t>(d);
    const std::size_t base =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(hc_count) *
            static_cast<std::size_t>(hidden) +
        static_cast<std::size_t>(d);
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * static_cast<std::size_t>(hidden);
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(d);
        taps[tap_off] = out;
    }
    if (q8_qs != nullptr) {
        const std::size_t blk = idx >> 5;
        emit_q8_1_warp32(__bfloat162float(out), q8_qs + blk * 8, q8_ds + blk,
                         static_cast<int>(threadIdx.x) & 31);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_vec8_kernel(const Bf16x8* __restrict__ xn, const Bf16x8* __restrict__ gate,
                       Bf16x8* __restrict__ mixed, int tokens, int n_vec, int hc_count,
                       Bf16x8* __restrict__ taps, int num_taps, int tap_slot,
                       int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * n_vec;
    if (idx >= total) return;
    const std::size_t t = idx / static_cast<std::size_t>(n_vec);
    const std::size_t vd = idx - t * static_cast<std::size_t>(n_vec);
    const std::size_t base = t * static_cast<std::size_t>(hc_count) * n_vec + vd;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * n_vec;
        const Bf16x8 xv = xn[off];
        const Bf16x8 gv = gate[off];
        a0 = fmaf(__low2float(xv.p0), sigmoid_f32(__low2float(gv.p0)), a0);
        a1 = fmaf(__high2float(xv.p0), sigmoid_f32(__high2float(gv.p0)), a1);
        a2 = fmaf(__low2float(xv.p1), sigmoid_f32(__low2float(gv.p1)), a2);
        a3 = fmaf(__high2float(xv.p1), sigmoid_f32(__high2float(gv.p1)), a3);
        a4 = fmaf(__low2float(xv.p2), sigmoid_f32(__low2float(gv.p2)), a4);
        a5 = fmaf(__high2float(xv.p2), sigmoid_f32(__high2float(gv.p2)), a5);
        a6 = fmaf(__low2float(xv.p3), sigmoid_f32(__low2float(gv.p3)), a6);
        a7 = fmaf(__high2float(xv.p3), sigmoid_f32(__high2float(gv.p3)), a7);
    }
    const float hc_f = static_cast<float>(hc_count);
    Bf16x8 out{};
    out.p0 = __floats2bfloat162_rn(a0 / hc_f, a1 / hc_f);
    out.p1 = __floats2bfloat162_rn(a2 / hc_f, a3 / hc_f);
    out.p2 = __floats2bfloat162_rn(a4 / hc_f, a5 / hc_f);
    out.p3 = __floats2bfloat162_rn(a6 / hc_f, a7 / hc_f);
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (t * static_cast<std::size_t>(num_taps) + static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(n_vec) +
            vd;
        taps[tap_off] = out;
    }
    if (q8_qs != nullptr) {
        const std::size_t blk = idx >> 2;
        emit_q8_1_lane4(out, q8_qs + blk * 8, q8_ds + blk, static_cast<int>(threadIdx.x) & 3);
    }
}

__global__ void __launch_bounds__(k_threads)
hc_pre_mix_kernel(const __nv_bfloat16* __restrict__ xn, const __nv_bfloat16* __restrict__ gate,
                  __nv_bfloat16* __restrict__ mixed, int tokens, int hidden, int hc_count,
                  __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx - static_cast<std::size_t>(t) * hidden);
    const std::size_t base = static_cast<std::size_t>(t) * hc_count * hidden + d;
    float acc = 0.0f;
    for (int c = 0; c < hc_count; ++c) {
        const std::size_t off = base + static_cast<std::size_t>(c) * hidden;
        const float x = __bfloat162float(xn[off]);
        const float g = sigmoid_f32(__bfloat162float(gate[off]));
        acc = fmaf(x, g, acc);
    }
    const __nv_bfloat16 out = __float2bfloat16_rn(acc / static_cast<float>(hc_count));
    mixed[idx] = out;
    if (taps != nullptr) {
        const std::size_t tap_off =
            (static_cast<std::size_t>(t) * static_cast<std::size_t>(num_taps) +
             static_cast<std::size_t>(tap_slot)) *
                static_cast<std::size_t>(hidden) +
            static_cast<std::size_t>(d);
        taps[tap_off] = out;
    }
}

template <bool HasShared, bool BlockIsF32, bool WithNorm>
__global__ void __launch_bounds__(k_threads)
hc_post_combine_vec8_kernel(Bf16x8* __restrict__ hc_state, const float4* __restrict__ block_f32,
                            const Bf16x8* __restrict__ block_bf16,
                            const Bf16x8* __restrict__ shared_out,
                            const __nv_bfloat16* __restrict__ shared_gate_logit,
                            const float* __restrict__ inject_w,
                            const float4* __restrict__ next_norm_w,
                            Bf16x8* __restrict__ hc_norm_out, int hidden, int hc_count,
                            float eps, int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const int c = tc - t * hc_count;
    const int tid = static_cast<int>(threadIdx.x);
    const int n_vec = hidden >> 3;
    const std::size_t hc_vec_off = static_cast<std::size_t>(tc) * n_vec + tid;
    const std::size_t blk_vec_off = static_cast<std::size_t>(t) * n_vec + tid;

    const float inj = inject_w[tc];
    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    }

    Bf16x8 h_new{};
    float ss = 0.0f;
    if (tid < n_vec) {
        const Bf16x8 h_old = hc_state[hc_vec_off];
        Bf16x8 s_val{};
        if constexpr (HasShared) {
            s_val = shared_out[blk_vec_off];
        }
        if constexpr (BlockIsF32) {
            const std::size_t f4_off = blk_vec_off * 2;
            const float4 b0 = block_f32[f4_off];
            const float4 b1 = block_f32[f4_off + 1];
            h_new.p0 = combine_pair<HasShared, WithNorm>(h_old.p0, b0.x, b0.y, s_val.p0, sh_g, inj,
                                                         ss);
            h_new.p1 = combine_pair<HasShared, WithNorm>(h_old.p1, b0.z, b0.w, s_val.p1, sh_g, inj,
                                                         ss);
            h_new.p2 = combine_pair<HasShared, WithNorm>(h_old.p2, b1.x, b1.y, s_val.p2, sh_g, inj,
                                                         ss);
            h_new.p3 = combine_pair<HasShared, WithNorm>(h_old.p3, b1.z, b1.w, s_val.p3, sh_g, inj,
                                                         ss);
        } else {
            const Bf16x8 b = block_bf16[blk_vec_off];
            h_new.p0 = combine_pair<HasShared, WithNorm>(h_old.p0, __low2float(b.p0),
                                                         __high2float(b.p0), s_val.p0, sh_g, inj,
                                                         ss);
            h_new.p1 = combine_pair<HasShared, WithNorm>(h_old.p1, __low2float(b.p1),
                                                         __high2float(b.p1), s_val.p1, sh_g, inj,
                                                         ss);
            h_new.p2 = combine_pair<HasShared, WithNorm>(h_old.p2, __low2float(b.p2),
                                                         __high2float(b.p2), s_val.p2, sh_g, inj,
                                                         ss);
            h_new.p3 = combine_pair<HasShared, WithNorm>(h_old.p3, __low2float(b.p3),
                                                         __high2float(b.p3), s_val.p3, sh_g, inj,
                                                         ss);
        }
        hc_state[hc_vec_off] = h_new;
    }

    if constexpr (WithNorm) {
        __shared__ float smem[k_threads >> 5];
        const float inv_rms =
            rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(hidden) + eps);
        if (tid < n_vec) {
            const std::size_t w4_off = (static_cast<std::size_t>(c) * n_vec + tid) * 2;
            const float4 w0 = next_norm_w[w4_off];
            const float4 w1 = next_norm_w[w4_off + 1];
            Bf16x8 normed{};
            normed.p0 = __floats2bfloat162_rn(__low2float(h_new.p0) * inv_rms * w0.x,
                                              __high2float(h_new.p0) * inv_rms * w0.y);
            normed.p1 = __floats2bfloat162_rn(__low2float(h_new.p1) * inv_rms * w0.z,
                                              __high2float(h_new.p1) * inv_rms * w0.w);
            normed.p2 = __floats2bfloat162_rn(__low2float(h_new.p2) * inv_rms * w1.x,
                                              __high2float(h_new.p2) * inv_rms * w1.y);
            normed.p3 = __floats2bfloat162_rn(__low2float(h_new.p3) * inv_rms * w1.z,
                                              __high2float(h_new.p3) * inv_rms * w1.w);
            hc_norm_out[hc_vec_off] = normed;
            if (q8_qs != nullptr) {
                const std::size_t blk =
                    static_cast<std::size_t>(tc) * static_cast<std::size_t>(n_vec >> 2) +
                    static_cast<std::size_t>(tid >> 2);
                emit_q8_1_lane4(normed, q8_qs + blk * 8, q8_ds + blk, tid & 3);
            }
        }
    }
}

template <bool HasShared, bool BlockIsF32, bool WithNorm>
__global__ void __launch_bounds__(k_threads)
hc_post_combine_scalar_kernel(__nv_bfloat16* __restrict__ hc_state,
                              const float* __restrict__ block_f32,
                              const __nv_bfloat16* __restrict__ block_bf16,
                              const __nv_bfloat16* __restrict__ shared_out,
                              const __nv_bfloat16* __restrict__ shared_gate_logit,
                              const float* __restrict__ inject_w,
                              const float* __restrict__ next_norm_w,
                              __nv_bfloat16* __restrict__ hc_norm_out, int hidden, int hc_count,
                              float eps) {
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const int c = tc - t * hc_count;
    const std::size_t hc_row = static_cast<std::size_t>(tc) * hidden;
    const std::size_t blk_row = static_cast<std::size_t>(t) * hidden;
    const float inj = inject_w[tc];
    float sh_g = 0.0f;
    if constexpr (HasShared) {
        sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    }

    float ss = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        float blk = BlockIsF32 ? block_f32[blk_row + d] : __bfloat162float(block_bf16[blk_row + d]);
        if constexpr (HasShared) {
            blk = __bfloat162float(
                __float2bfloat16_rn(fmaf(sh_g, __bfloat162float(shared_out[blk_row + d]), blk)));
        }
        const float res = __bfloat162float(hc_state[hc_row + d]);
        const __nv_bfloat16 h_new = __float2bfloat16_rn(fmaf(inj, blk, res));
        hc_state[hc_row + d] = h_new;
        if constexpr (WithNorm) {
            const float v = __bfloat162float(h_new);
            ss = fmaf(v, v, ss);
        }
    }

    if constexpr (WithNorm) {
        __shared__ float smem[k_threads >> 5];
        const float inv_rms =
            rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(hidden) + eps);
        const std::size_t w_off = static_cast<std::size_t>(c) * hidden;
        for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
            const float v = __bfloat162float(hc_state[hc_row + d]);
            hc_norm_out[hc_row + d] = __float2bfloat16_rn(v * inv_rms * next_norm_w[w_off + d]);
        }
    }
}

template <bool HasShared, bool BlockIsF32, bool WithNorm>
bool launch_hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                            const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                            const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                            const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens,
                            int hidden, int hc_count, float eps, cudaStream_t stream,
                            int32_t* q8_qs, float* q8_ds) {
    const unsigned grid = static_cast<unsigned>(tokens * hc_count);
    const bool aligned =
        is_aligned_16(hc_state) &&
        (!BlockIsF32 || is_aligned_16(block_f32)) &&
        (BlockIsF32 || is_aligned_16(block_bf16)) &&
        (!HasShared || is_aligned_16(shared_out)) &&
        (!WithNorm || (is_aligned_16(next_norm_w) && is_aligned_16(hc_norm_out)));
    if (hidden > 0 && hidden <= 8 * k_threads && (hidden & 7) == 0 && aligned) {
        const bool emit_q8 = WithNorm && (q8_qs != nullptr) && (q8_ds != nullptr) &&
                             ((hidden & 255) == 0);
        hc_post_combine_vec8_kernel<HasShared, BlockIsF32, WithNorm>
            <<<grid, k_threads, 0, stream>>>(
                reinterpret_cast<Bf16x8*>(hc_state), reinterpret_cast<const float4*>(block_f32),
                reinterpret_cast<const Bf16x8*>(block_bf16),
                reinterpret_cast<const Bf16x8*>(shared_out), shared_gate_logit, inject_w,
                reinterpret_cast<const float4*>(next_norm_w),
                reinterpret_cast<Bf16x8*>(hc_norm_out), hidden, hc_count, eps,
                emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
        CUDA_CHECK(cudaGetLastError());
        return emit_q8;
    }
    hc_post_combine_scalar_kernel<HasShared, BlockIsF32, WithNorm>
        <<<grid, k_threads, 0, stream>>>(hc_state, block_f32, block_bf16, shared_out,
                                         shared_gate_logit, inject_w, next_norm_w, hc_norm_out,
                                         hidden, hc_count, eps);
    CUDA_CHECK(cudaGetLastError());
    return false;
}

template <bool MoeIsF32>
__global__ void __launch_bounds__(k_threads)
add_gated_shared_vec8_kernel(const float4* __restrict__ moe_f32, const Bf16x8* moe_bf16,
                             const Bf16x8* __restrict__ shared_out,
                             const __nv_bfloat16* __restrict__ shared_gate_logit,
                             Bf16x8* out_bf16, int tokens, int n_vec) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(n_vec);
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(n_vec));
    const float sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    const Bf16x8 s = shared_out[idx];
    Bf16x8 y{};
    if constexpr (MoeIsF32) {
        const float4 b0 = moe_f32[idx * 2];
        const float4 b1 = moe_f32[idx * 2 + 1];
        y.p0 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p0), b0.x),
                                     fmaf(sh_g, __high2float(s.p0), b0.y));
        y.p1 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p1), b0.z),
                                     fmaf(sh_g, __high2float(s.p1), b0.w));
        y.p2 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p2), b1.x),
                                     fmaf(sh_g, __high2float(s.p2), b1.y));
        y.p3 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p3), b1.z),
                                     fmaf(sh_g, __high2float(s.p3), b1.w));
    } else {
        const Bf16x8 b = moe_bf16[idx];
        y.p0 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p0), __low2float(b.p0)),
                                     fmaf(sh_g, __high2float(s.p0), __high2float(b.p0)));
        y.p1 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p1), __low2float(b.p1)),
                                     fmaf(sh_g, __high2float(s.p1), __high2float(b.p1)));
        y.p2 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p2), __low2float(b.p2)),
                                     fmaf(sh_g, __high2float(s.p2), __high2float(b.p2)));
        y.p3 = __floats2bfloat162_rn(fmaf(sh_g, __low2float(s.p3), __low2float(b.p3)),
                                     fmaf(sh_g, __high2float(s.p3), __high2float(b.p3)));
    }
    out_bf16[idx] = y;
}

template <bool MoeIsF32>
__global__ void __launch_bounds__(k_threads)
add_gated_shared_scalar_kernel(const float* __restrict__ moe_f32, const __nv_bfloat16* moe_bf16,
                               const __nv_bfloat16* __restrict__ shared_out,
                               const __nv_bfloat16* __restrict__ shared_gate_logit,
                               __nv_bfloat16* out_bf16, int tokens, int hidden) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const float sh_g = sigmoid_f32(__bfloat162float(shared_gate_logit[t]));
    const float b = MoeIsF32 ? moe_f32[idx] : __bfloat162float(moe_bf16[idx]);
    out_bf16[idx] = __float2bfloat16_rn(fmaf(sh_g, __bfloat162float(shared_out[idx]), b));
}

__global__ void __launch_bounds__(k_threads)
swiglu_split_vec8_kernel(const Bf16x8* gate, const Bf16x8* __restrict__ up,
                         Bf16x8* out, std::size_t n_vec) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= n_vec) return;
    const Bf16x8 gv = gate[idx];
    const Bf16x8 uv = up[idx];
    Bf16x8 yv{};
    yv.p0 = __floats2bfloat162_rn(silu_f32(__low2float(gv.p0)) * __low2float(uv.p0),
                                  silu_f32(__high2float(gv.p0)) * __high2float(uv.p0));
    yv.p1 = __floats2bfloat162_rn(silu_f32(__low2float(gv.p1)) * __low2float(uv.p1),
                                  silu_f32(__high2float(gv.p1)) * __high2float(uv.p1));
    yv.p2 = __floats2bfloat162_rn(silu_f32(__low2float(gv.p2)) * __low2float(uv.p2),
                                  silu_f32(__high2float(gv.p2)) * __high2float(uv.p2));
    yv.p3 = __floats2bfloat162_rn(silu_f32(__low2float(gv.p3)) * __low2float(uv.p3),
                                  silu_f32(__high2float(gv.p3)) * __high2float(uv.p3));
    out[idx] = yv;
}

__global__ void __launch_bounds__(k_threads)
swiglu_split_scalar_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* __restrict__ up,
                           __nv_bfloat16* out, std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= count) return;
    const float g = __bfloat162float(gate[idx]);
    out[idx] = __float2bfloat16_rn(silu_f32(g) * __bfloat162float(up[idx]));
}

__global__ void __launch_bounds__(k_threads)
q_extract_rmsnorm_kernel(const __nv_bfloat16* __restrict__ qg, const float* __restrict__ q_norm_w,
                         __nv_bfloat16* __restrict__ q_out, int head_dim, float eps) {
    __shared__ float smem[k_threads >> 5];
    const int th = static_cast<int>(blockIdx.x);
    const std::size_t src_off = static_cast<std::size_t>(th) * (2 * head_dim);
    const std::size_t dst_off = static_cast<std::size_t>(th) * head_dim;
    const int tid = static_cast<int>(threadIdx.x);

    if (head_dim <= k_threads) {
        const float v = (tid < head_dim) ? __bfloat162float(qg[src_off + tid]) : 0.0f;
        const float inv_rms =
            rsqrtf(block_reduce_sum(v * v, smem) / static_cast<float>(head_dim) + eps);
        if (tid < head_dim) {
            q_out[dst_off + tid] = __float2bfloat16_rn(v * inv_rms * q_norm_w[tid]);
        }
        return;
    }

    float ss = 0.0f;
    for (int d = tid; d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / static_cast<float>(head_dim) + eps);
    for (int d = tid; d < head_dim; d += k_threads) {
        const float v = __bfloat162float(qg[src_off + d]);
        q_out[dst_off + d] = __float2bfloat16_rn(v * inv_rms * q_norm_w[d]);
    }
}

__global__ void __launch_bounds__(k_threads)
split_cols_vec8_kernel(const Bf16x8* __restrict__ src, Bf16x8* __restrict__ dst_a,
                       Bf16x8* __restrict__ dst_b, int tokens, int vec_a, int vec_b) {
    const int stride = vec_a + vec_b;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < vec_a) {
        dst_a[static_cast<std::size_t>(t) * vec_a + c] = src[idx];
    } else {
        dst_b[static_cast<std::size_t>(t) * vec_b + (c - vec_a)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
split_cols_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst_a,
                       __nv_bfloat16* __restrict__ dst_b, int tokens, int cols_a, int cols_b) {
    const int stride = cols_a + cols_b;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < cols_a) {
        dst_a[static_cast<std::size_t>(t) * cols_a + c] = src[idx];
    } else {
        dst_b[static_cast<std::size_t>(t) * cols_b + (c - cols_a)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
split_qkv_vec8_kernel(const Bf16x8* __restrict__ src, Bf16x8* __restrict__ dst_q,
                      Bf16x8* __restrict__ dst_k, Bf16x8* __restrict__ dst_v, int tokens,
                      int vec_q, int vec_k, int vec_v) {
    const int stride = vec_q + vec_k + vec_v;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < vec_q) {
        dst_q[static_cast<std::size_t>(t) * vec_q + c] = src[idx];
    } else if (c < vec_q + vec_k) {
        dst_k[static_cast<std::size_t>(t) * vec_k + (c - vec_q)] = src[idx];
    } else {
        dst_v[static_cast<std::size_t>(t) * vec_v + (c - vec_q - vec_k)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
split_qkv_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst_q,
                      __nv_bfloat16* __restrict__ dst_k, __nv_bfloat16* __restrict__ dst_v,
                      int tokens, int cols_q, int cols_k, int cols_v) {
    const int stride = cols_q + cols_k + cols_v;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(tokens) * stride;
    if (idx >= total) return;
    const int t = static_cast<int>(idx / static_cast<std::size_t>(stride));
    const int c = static_cast<int>(idx - static_cast<std::size_t>(t) * stride);
    if (c < cols_q) {
        dst_q[static_cast<std::size_t>(t) * cols_q + c] = src[idx];
    } else if (c < cols_q + cols_k) {
        dst_k[static_cast<std::size_t>(t) * cols_k + (c - cols_q)] = src[idx];
    } else {
        dst_v[static_cast<std::size_t>(t) * cols_v + (c - cols_q - cols_k)] = src[idx];
    }
}

__global__ void __launch_bounds__(k_threads)
ple_gate_value_kernel(const __nv_bfloat16* __restrict__ key_normed,
                      const __nv_bfloat16* __restrict__ query_normed,
                      const __nv_bfloat16* __restrict__ value,
                      __nv_bfloat16* __restrict__ gated_out, int hc_count, int hidden,
                      float inv_sqrt_hidden) {
    __shared__ float smem[k_threads >> 5];
    const int tc = static_cast<int>(blockIdx.x);
    const int t = tc / hc_count;
    const std::size_t hc_off = static_cast<std::size_t>(tc) * hidden;
    const std::size_t v_off = static_cast<std::size_t>(t) * hidden;

    float dot = 0.0f;
    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        dot = fmaf(__bfloat162float(key_normed[hc_off + d]),
                   __bfloat162float(query_normed[hc_off + d]), dot);
    }
    const float s = block_reduce_sum(dot, smem) * inv_sqrt_hidden;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sg = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = sigmoid_f32(sg * mag);

    for (int d = static_cast<int>(threadIdx.x); d < hidden; d += k_threads) {
        gated_out[hc_off + d] = __float2bfloat16_rn(__bfloat162float(value[v_off + d]) * g);
    }
}

// Explicit 9-slot register shift avoids dynamic local-array indexing (zero spills on K=4, D=3).
__global__ void __launch_bounds__(k_threads)
ple_dilated_conv_k4d3_kernel(const __nv_bfloat16* __restrict__ x_norm,
                             const __nv_bfloat16* __restrict__ gated_val,
                             const float* __restrict__ conv_w, const float* state_in,
                             float* state_out, __nv_bfloat16* __restrict__ hc_state,
                             int tokens, int channels, float* __restrict__ state_snapshots,
                             int commit_tokens) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const std::size_t C = static_cast<std::size_t>(channels);
    const float w0 = conv_w[static_cast<std::size_t>(c) * 4 + 0];
    const float w1 = conv_w[static_cast<std::size_t>(c) * 4 + 1];
    const float w2 = conv_w[static_cast<std::size_t>(c) * 4 + 2];
    const float w3 = conv_w[static_cast<std::size_t>(c) * 4 + 3];

    float s0 = state_in ? state_in[0 * C + c] : 0.0f;
    float s1 = state_in ? state_in[1 * C + c] : 0.0f;
    float s2 = state_in ? state_in[2 * C + c] : 0.0f;
    float s3 = state_in ? state_in[3 * C + c] : 0.0f;
    float s4 = state_in ? state_in[4 * C + c] : 0.0f;
    float s5 = state_in ? state_in[5 * C + c] : 0.0f;
    float s6 = state_in ? state_in[6 * C + c] : 0.0f;
    float s7 = state_in ? state_in[7 * C + c] : 0.0f;
    float s8 = state_in ? state_in[8 * C + c] : 0.0f;

    const int commit_at = (commit_tokens >= 0 && commit_tokens <= tokens) ? commit_tokens : tokens;
    if (commit_at == 0 && state_out != nullptr && state_out != state_in) {
        state_out[0 * C + c] = s0;
        state_out[1 * C + c] = s1;
        state_out[2 * C + c] = s2;
        state_out[3 * C + c] = s3;
        state_out[4 * C + c] = s4;
        state_out[5 * C + c] = s5;
        state_out[6 * C + c] = s6;
        state_out[7 * C + c] = s7;
        state_out[8 * C + c] = s8;
    }

    for (int t = 0; t < tokens; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * C + c;
        const float xt = __bfloat162float(x_norm[off]);
        const float acc = fmaf(w3, xt, fmaf(w2, s6, fmaf(w1, s3, w0 * s0)));
        const float gv = __bfloat162float(gated_val[off]);
        const float h = __bfloat162float(hc_state[off]);
        hc_state[off] = __float2bfloat16_rn(h + gv + silu_f32(acc));

        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = s4;
        s4 = s5;
        s5 = s6;
        s6 = s7;
        s7 = s8;
        s8 = xt;

        if (state_snapshots != nullptr) {
            float* snap = state_snapshots + static_cast<std::size_t>(t) * 9 * C;
            snap[0 * C + c] = s0;
            snap[1 * C + c] = s1;
            snap[2 * C + c] = s2;
            snap[3 * C + c] = s3;
            snap[4 * C + c] = s4;
            snap[5 * C + c] = s5;
            snap[6 * C + c] = s6;
            snap[7 * C + c] = s7;
            snap[8 * C + c] = s8;
        }
        if (state_out != nullptr && (t + 1) == commit_at) {
            state_out[0 * C + c] = s0;
            state_out[1 * C + c] = s1;
            state_out[2 * C + c] = s2;
            state_out[3 * C + c] = s3;
            state_out[4 * C + c] = s4;
            state_out[5 * C + c] = s5;
            state_out[6 * C + c] = s6;
            state_out[7 * C + c] = s7;
            state_out[8 * C + c] = s8;
        }
    }
}

__device__ __forceinline__ float e4m3_to_f32_dev(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t man = b & 0x07u;
    if (exp == 0u) {
        if (man == 0u) return __uint_as_float(sign);
        const float sub = static_cast<float>(man) * (1.0f / 512.0f);
        return sign ? -sub : sub;
    }
    if (exp == 15u && man == 7u) return 0.0f;
    const uint32_t f_exp = (exp + 120u) << 23;
    const uint32_t f_man = man << 20;
    return __uint_as_float(sign | f_exp | f_man);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_fp8_kernel(const uint8_t* __restrict__ src, float scale, int elems,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(e4m3_to_f32_dev(src[idx]) * scale);
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f16_kernel(const __half* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(__half2float(src[idx]));
}

__global__ void __launch_bounds__(k_threads)
dequant_ple_f32_kernel(const float* __restrict__ src, int elems, __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= elems) return;
    dst[idx] = __float2bfloat16_rn(src[idx]);
}

__global__ void __launch_bounds__(k_threads)
select_row_bf16_kernel(const __nv_bfloat16* __restrict__ src, int row_idx, int cols,
                       __nv_bfloat16* __restrict__ dst) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= cols) return;
    dst[idx] = src[static_cast<std::size_t>(row_idx) * cols + idx];
}

__global__ void __launch_bounds__(k_threads)
copy_f32_device_vec4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                            std::size_t elems4) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= elems4) return;
    const uint64_t pol = seppia::kernels::l2::policy<seppia::kernels::l2::Evict::first>();
    const uint4 v = seppia::kernels::l2::ld_stream<seppia::kernels::l2::Evict::first>(src + idx, pol);
    seppia::kernels::l2::st16<seppia::kernels::l2::Evict::first>(dst + idx, v, pol);
}

__global__ void __launch_bounds__(k_threads)
copy_f32_device_kernel(const float* __restrict__ src, float* __restrict__ dst, std::size_t elems) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * k_threads + threadIdx.x;
    if (idx >= elems) return;
    dst[idx] = src[idx];
}

template <seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(512, 2)
hc_down_inject_silu_int8_m1_kernel(const uint4* __restrict__ w_u4,
                                   const float* __restrict__ scales,
                                   const uint4* __restrict__ x_u4, __nv_bfloat16* __restrict__ lo_out,
                                   float* __restrict__ inject_out, int rows, bool merged_inject) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 4;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    uint4 wv[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        wv[r] = (row < rows)
                    ? seppia::kernels::l2::ld_stream_256b<Evict>(
                          w_u4 + static_cast<std::size_t>(row) * 512 + tid, wpol)
                    : make_uint4(0u, 0u, 0u, 0u);
    }

    float xf_lo[8], xf_hi[8];
    seppia::kernels::unpack_bf16x8(__ldg(x_u4 + tid * 2), xf_lo);
    seppia::kernels::unpack_bf16x8(__ldg(x_u4 + tid * 2 + 1), xf_hi);

    __shared__ float sm[16][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float wf[16];
        seppia::kernels::unpack_i8_sm_x16(wv[r], wf);
        float a0 = 0.0f;
        float a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a0 = fmaf(wf[j], xf_lo[j], a0);
            a1 = fmaf(wf[8 + j], xf_hi[j], a1);
        }
        const float part = seppia::kernels::warp_reduce_sum(a0 + a1);
        if (lane == 0) sm[warp][r] = part;
    }
    __syncthreads();

    if (tid < 4) {
        const int row = row0 + tid;
        if (row < rows) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) s += sm[w][tid];
            const float raw =
                seppia::kernels::round_bf16(s * __ldg(scales + row) * seppia::kernels::k_int8_sm_unit);
            const float v = raw * 0.25f;
            if (row < 256) {
                lo_out[row] = __float2bfloat16_rn(silu_f32(v));
            } else if (merged_inject && inject_out != nullptr) {
                inject_out[row - 256] = 2.0f * sigmoid_f32(v);
            }
        }
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
hc_down_inject_silu_int8_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                                    const __nv_bfloat16* __restrict__ x,
                                    __nv_bfloat16* __restrict__ lo_out,
                                    float* __restrict__ inject_out, int rows, bool merged_inject,
                                    float* __restrict__ split_partial,
                                    uint32_t* __restrict__ split_done) {
    constexpr int k_wsk = 8;
    constexpr int k_gsk = 4;
    constexpr int k_ks = 8192 / (k_wsk * k_gsk);
    constexpr int k_nj = k_ks / 64;
    // Stride 17 avoids 2-way bank conflicts during MMA store and reduction read.
    __shared__ float cs[k_wsk][8][17];
    __shared__ uint32_t sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int gsk = static_cast<int>(blockIdx.y);
    const int r0 = bx * 16;
    if (r0 >= rows) return;

    const int ra = r0 + g;
    const int rb = r0 + g + 8;
    const bool la = ra < rows;
    const bool lb = rb < rows;
    const bool lx = g < M;
    const std::size_t c0 = static_cast<std::size_t>((gsk * k_wsk + warp) * k_ks + t * 16);
    const uint8_t* wa = w + static_cast<std::size_t>(la ? ra : 0) * 8192u + c0;
    const uint8_t* wb = w + static_cast<std::size_t>(lb ? rb : 0) * 8192u + c0;
    const __nv_bfloat16* xp = x + static_cast<std::size_t>(lx ? g : 0) * 8192u + c0;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int jb = 0; jb < k_nj; jb += 2) {
        uint4 a_vec[2], b_vec[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * 64u;
            a_vec[u] = la ? seppia::kernels::l2::ld_stream_256b<Evict>(wa + off, wpol)
                          : make_uint4(0u, 0u, 0u, 0u);
            b_vec[u] = lb ? seppia::kernels::l2::ld_stream_256b<Evict>(wb + off, wpol)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::size_t xoff = static_cast<std::size_t>(jb + u) * 64u;
            const uint4 x0 = lx ? __ldg(reinterpret_cast<const uint4*>(xp + xoff))
                                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = lx ? __ldg(reinterpret_cast<const uint4*>(xp + xoff + 8))
                                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t aw[4] = {a_vec[u].x, a_vec[u].y, a_vec[u].z, a_vec[u].w};
            const uint32_t bw[4] = {b_vec[u].x, b_vec[u].y, b_vec[u].z, b_vec[u].w};
            const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t af[4] = {seppia::kernels::i8_sm_lo_to_bf16x2(aw[s]),
                                        seppia::kernels::i8_sm_lo_to_bf16x2(bw[s]),
                                        seppia::kernels::i8_sm_hi_to_bf16x2(aw[s]),
                                        seppia::kernels::i8_sm_hi_to_bf16x2(bw[s])};
                seppia::kernels::mma_m16n8k16_bf16(c, af, xw[2 * s], xw[2 * s + 1]);
            }
        }
    }

    cs[warp][2 * t][g] = c[0];
    cs[warp][2 * t + 1][g] = c[1];
    cs[warp][2 * t][g + 8] = c[2];
    cs[warp][2 * t + 1][g + 8] = c[3];
    __syncthreads();

    if (tid < 16 * M) {
        const int pm = tid >> 4;
        const int pr = tid & 15;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < k_wsk; ++k) s += cs[k][pm][pr];
        __stcg(split_partial +
                   (static_cast<std::size_t>(bx) * k_gsk + static_cast<std::size_t>(gsk)) *
                       (16 * M) +
                   static_cast<std::size_t>(pm) * 16 + pr,
               s);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t ticket;
        // Acquire-release atomic orders prior split_partial stores before last-CTA __ldcg reads.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(split_done + bx)
                     : "memory");
        sm_is_last = ((ticket & (k_gsk - 1u)) == (k_gsk - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (sm_is_last == 0u) return;

    if (tid < 16 * M) {
        const int pm = tid >> 4;
        const int pr = tid & 15;
        const int row = r0 + pr;
        if (row < rows) {
            float total = 0.0f;
            const std::size_t base_off = static_cast<std::size_t>(bx) * k_gsk * (16 * M) +
                                         static_cast<std::size_t>(pm) * 16 + pr;
#pragma unroll
            for (int k = 0; k < k_gsk; ++k) {
                total += __ldcg(split_partial + base_off + static_cast<std::size_t>(k) * (16 * M));
            }
            const float raw = seppia::kernels::round_bf16(total * __ldg(scales + row) *
                                                          seppia::kernels::k_int8_sm_unit);
            const float v = raw * 0.25f;
            if (row < 256) {
                lo_out[static_cast<std::size_t>(pm) * 256 + row] =
                    __float2bfloat16_rn(silu_f32(v));
            } else if (merged_inject && inject_out != nullptr) {
                inject_out[static_cast<std::size_t>(pm) * 4 + (row - 256)] =
                    2.0f * sigmoid_f32(v);
            }
        }
    }
}

template <seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(512, 2)
hc_up_pre_mix_int8_m1_kernel(const uint4* __restrict__ w_u4, const float* __restrict__ scales,
                             const __nv_bfloat16* __restrict__ lo,
                             const __nv_bfloat16* __restrict__ xn,
                             __nv_bfloat16* __restrict__ mixed, int hidden,
                             __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                             int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    (void)num_taps;
    __shared__ float s_lo[256];
    __shared__ float s_sc[4][32];
    __shared__ float s_xn[4][32];
    __shared__ uint16_t s_out[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int g = tid >> 4;
    const int l16 = tid & 15;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int d = blk * 32 + g;
    uint4 wv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const std::size_t row = static_cast<std::size_t>(c) * hidden + d;
        wv[c] = seppia::kernels::l2::ld_stream_256b<Evict>(w_u4 + row * 16 + l16, wpol);
    }

    if (tid < 256) {
        s_lo[tid] = __bfloat162float(__ldg(lo + tid));
    } else if (tid < 384) {
        const int idx = tid - 256;
        const int c = idx >> 5;
        const int dl = idx & 31;
        const std::size_t row = static_cast<std::size_t>(c) * hidden + blk * 32 + dl;
        s_sc[c][dl] = __ldg(scales + row) * seppia::kernels::k_int8_sm_unit;
        s_xn[c][dl] = __bfloat162float(__ldg(xn + row));
    }
    __syncthreads();

    float xl[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) xl[j] = s_lo[l16 * 16 + j];

    float acc_mix = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float wf[16];
        seppia::kernels::unpack_i8_sm_x16(wv[c], wf);
        float d0 = 0.0f;
        float d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 = fmaf(wf[j], xl[j], d0);
            d1 = fmaf(wf[8 + j], xl[8 + j], d1);
        }
        const float dot = seppia::kernels::half_warp_reduce_sum(d0 + d1);
        if (l16 == 0) {
            const float gv = seppia::kernels::round_bf16(dot * s_sc[c][g]);
            acc_mix = fmaf(s_xn[c][g], sigmoid_f32(gv), acc_mix);
        }
    }
    if (l16 == 0) {
        s_out[g] = seppia::kernels::f32_to_bf16_bits(acc_mix * 0.25f);
    }
    __syncthreads();

    if (tid < 32) {
        const int out_d = blk * 32 + tid;
        const uint16_t ob = s_out[tid];
        const __nv_bfloat16 out_bf = __ushort_as_bfloat16(ob);
        mixed[out_d] = out_bf;
        if (taps != nullptr) {
            taps[static_cast<std::size_t>(tap_slot) * hidden + out_d] = out_bf;
        }
        if (q8_qs != nullptr) {
            emit_q8_1_warp32(seppia::kernels::bf16_bits_to_f32(ob),
                             q8_qs + static_cast<std::size_t>(blk) * 8, q8_ds + blk, tid);
        }
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
hc_up_pre_mix_int8_mma_kernel(const uint8_t* __restrict__ w, const float* __restrict__ scales,
                              const __nv_bfloat16* __restrict__ lo,
                              const __nv_bfloat16* __restrict__ xn,
                              __nv_bfloat16* __restrict__ mixed, int hidden,
                              __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                              int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    __shared__ uint4 s_lo[M][32];
    // Stride 33 avoids bank conflicts when warps write 16-col halves and reduce across c=0..3.
    __shared__ float s_mix[4][M][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int blk = static_cast<int>(blockIdx.x);
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const auto* lo_u4 = reinterpret_cast<const uint4*>(lo);
    if (tid < M * 32) {
        s_lo[tid >> 5][tid & 31] = __ldg(lo_u4 + tid);
    }
    __syncthreads();

    const int c_grp = warp >> 1;
    const int half = warp & 1;
    const int d0 = blk * 32 + half * 16;
    const std::size_t row_a = static_cast<std::size_t>(c_grp) * hidden + (d0 + rg);
    const std::size_t row_b = row_a + 8u;
    const std::size_t c0 = static_cast<std::size_t>(t * 16);
    const uint8_t* wa = w + row_a * 256u + c0;
    const uint8_t* wb = w + row_b * 256u + c0;
    const bool lx = rg < M;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int jb = 0; jb < 4; jb += 2) {
        uint4 a_vec[2], b_vec[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const std::size_t off = static_cast<std::size_t>(jb + u) * 64u;
            a_vec[u] = seppia::kernels::l2::ld_stream_256b<Evict>(wa + off, wpol);
            b_vec[u] = seppia::kernels::l2::ld_stream_256b<Evict>(wb + off, wpol);
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int xoff = (jb + u) * 8 + t * 2;
            const uint4 x0 = lx ? s_lo[rg][xoff] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 x1 = lx ? s_lo[rg][xoff + 1] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t aw[4] = {a_vec[u].x, a_vec[u].y, a_vec[u].z, a_vec[u].w};
            const uint32_t bw[4] = {b_vec[u].x, b_vec[u].y, b_vec[u].z, b_vec[u].w};
            const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t af[4] = {seppia::kernels::i8_sm_lo_to_bf16x2(aw[s]),
                                        seppia::kernels::i8_sm_lo_to_bf16x2(bw[s]),
                                        seppia::kernels::i8_sm_hi_to_bf16x2(aw[s]),
                                        seppia::kernels::i8_sm_hi_to_bf16x2(bw[s])};
                seppia::kernels::mma_m16n8k16_bf16(acc, af, xw[2 * s], xw[2 * s + 1]);
            }
        }
    }

    const float sa = __ldg(scales + row_a) * seppia::kernels::k_int8_sm_unit;
    const float sb = __ldg(scales + row_b) * seppia::kernels::k_int8_sm_unit;
    const std::size_t hc_dim = static_cast<std::size_t>(hidden) * 4u;
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        const float ga0 = seppia::kernels::round_bf16(acc[0] * sa);
        const float gb0 = seppia::kernels::round_bf16(acc[2] * sb);
        const float xa0 = __bfloat162float(__ldg(xn + static_cast<std::size_t>(m0) * hc_dim + row_a));
        const float xb0 = __bfloat162float(__ldg(xn + static_cast<std::size_t>(m0) * hc_dim + row_b));
        s_mix[c_grp][m0][half * 16 + rg] = xa0 * sigmoid_f32(ga0);
        s_mix[c_grp][m0][half * 16 + rg + 8] = xb0 * sigmoid_f32(gb0);
    }
    if (m1 < M) {
        const float ga1 = seppia::kernels::round_bf16(acc[1] * sa);
        const float gb1 = seppia::kernels::round_bf16(acc[3] * sb);
        const float xa1 = __bfloat162float(__ldg(xn + static_cast<std::size_t>(m1) * hc_dim + row_a));
        const float xb1 = __bfloat162float(__ldg(xn + static_cast<std::size_t>(m1) * hc_dim + row_b));
        s_mix[c_grp][m1][half * 16 + rg] = xa1 * sigmoid_f32(ga1);
        s_mix[c_grp][m1][half * 16 + rg + 8] = xb1 * sigmoid_f32(gb1);
    }
    __syncthreads();

    if (warp < M) {
        const int d = blk * 32 + lane;
        const float sum = (((s_mix[0][warp][lane] + s_mix[1][warp][lane]) + s_mix[2][warp][lane]) +
                           s_mix[3][warp][lane]) *
                          0.25f;
        const __nv_bfloat16 out_bf = __float2bfloat16_rn(sum);
        mixed[static_cast<std::size_t>(warp) * hidden + d] = out_bf;
        if (taps != nullptr) {
            const std::size_t tap_off =
                (static_cast<std::size_t>(warp) * num_taps + tap_slot) * hidden + d;
            taps[tap_off] = out_bf;
        }
        if (q8_qs != nullptr) {
            const std::size_t blk_idx =
                static_cast<std::size_t>(warp) * static_cast<std::size_t>(hidden >> 5) + blk;
            emit_q8_1_warp32(__bfloat162float(out_bf), q8_qs + blk_idx * 8, q8_ds + blk_idx, lane);
        }
    }
}

template <seppia::kernels::l2::Evict Evict>
void launch_hc_down_inject_silu_int8_evict(const weights::Dense& w, const __nv_bfloat16* xn,
                                           __nv_bfloat16* lo_out, float* inject_out, int tokens,
                                           bool merged_inject, float* split_partial,
                                           uint32_t* split_done, cudaStream_t stream) {
    const auto* w_u8 = static_cast<const uint8_t*>(w.data);
    const auto* sc = static_cast<const float*>(w.scales);
    if (tokens == 1) {
        const unsigned grid = static_cast<unsigned>((w.rows + 3) / 4);
        hc_down_inject_silu_int8_m1_kernel<Evict><<<grid, 512, 0, stream>>>(
            reinterpret_cast<const uint4*>(w_u8), sc, reinterpret_cast<const uint4*>(xn), lo_out,
            inject_out, w.rows, merged_inject);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), 4u);
    switch (tokens) {
        case 2:
            hc_down_inject_silu_int8_mma_kernel<2, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, xn, lo_out, inject_out, w.rows, merged_inject, split_partial, split_done);
            break;
        case 3:
            hc_down_inject_silu_int8_mma_kernel<3, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, xn, lo_out, inject_out, w.rows, merged_inject, split_partial, split_done);
            break;
        case 4:
            hc_down_inject_silu_int8_mma_kernel<4, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, xn, lo_out, inject_out, w.rows, merged_inject, split_partial, split_done);
            break;
        case 5:
            hc_down_inject_silu_int8_mma_kernel<5, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, xn, lo_out, inject_out, w.rows, merged_inject, split_partial, split_done);
            break;
        case 6:
            hc_down_inject_silu_int8_mma_kernel<6, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, xn, lo_out, inject_out, w.rows, merged_inject, split_partial, split_done);
            break;
        case 7:
            hc_down_inject_silu_int8_mma_kernel<7, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, xn, lo_out, inject_out, w.rows, merged_inject, split_partial, split_done);
            break;
        case 8:
            hc_down_inject_silu_int8_mma_kernel<8, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, xn, lo_out, inject_out, w.rows, merged_inject, split_partial, split_done);
            break;
        default:
            SEPPIA_CHECK(false, "qwen4::hc_down_inject_silu_int8: tokens out of range");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <seppia::kernels::l2::Evict Evict>
void launch_hc_up_pre_mix_int8_evict(const weights::Dense& w_up, const __nv_bfloat16* lo,
                                     const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens,
                                     int hidden, __nv_bfloat16* taps, int num_taps, int tap_slot,
                                     int32_t* q8_qs, float2* q8_ds, cudaStream_t stream) {
    const auto* w_u8 = static_cast<const uint8_t*>(w_up.data);
    const auto* sc = static_cast<const float*>(w_up.scales);
    const unsigned grid = static_cast<unsigned>(hidden >> 5);
    if (tokens == 1) {
        hc_up_pre_mix_int8_m1_kernel<Evict><<<grid, 512, 0, stream>>>(
            reinterpret_cast<const uint4*>(w_u8), sc, lo, xn, mixed, hidden, taps, num_taps,
            tap_slot, q8_qs, q8_ds);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    switch (tokens) {
        case 2:
            hc_up_pre_mix_int8_mma_kernel<2, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 3:
            hc_up_pre_mix_int8_mma_kernel<3, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 4:
            hc_up_pre_mix_int8_mma_kernel<4, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 5:
            hc_up_pre_mix_int8_mma_kernel<5, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 6:
            hc_up_pre_mix_int8_mma_kernel<6, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 7:
            hc_up_pre_mix_int8_mma_kernel<7, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 8:
            hc_up_pre_mix_int8_mma_kernel<8, Evict><<<grid, 256, 0, stream>>>(
                w_u8, sc, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        default:
            SEPPIA_CHECK(false, "qwen4::hc_up_pre_mix_int8: tokens out of range");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <seppia::kernels::l2::Evict Evict>
__device__ __forceinline__ uint32_t ld_u32_stream_q8(const void* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    if constexpr (seppia::kernels::l2::k_hinted<Evict>) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                     : "=r"(v)
                     : "l"(ptr), "l"(pol));
    } else {
        asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    }
    return v;
#else
    (void)pol;
    return __ldg(static_cast<const uint32_t*>(ptr));
#endif
}

__device__ __forceinline__ Bf16x8 u4_to_bf16x8(uint4 u) {
    Bf16x8 v{};
    v.p0 = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
    v.p1 = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
    v.p2 = *reinterpret_cast<const __nv_bfloat162*>(&u.z);
    v.p3 = *reinterpret_cast<const __nv_bfloat162*>(&u.w);
    return v;
}

__device__ __forceinline__ float bf16x8_amax(Bf16x8 v) {
    __nv_bfloat162 m = __hmax2(__habs2(v.p0), __habs2(v.p1));
    m = __hmax2(m, __hmax2(__habs2(v.p2), __habs2(v.p3)));
    const float2 fm = __bfloat1622float2(m);
    return fmaxf(fm.x, fm.y);
}

__device__ __forceinline__ void quantize_q8_1_lane4_smem(Bf16x8 v, int32_t* dst_qs, float* dst_d,
                                                         int sub4) {
    float amax = bf16x8_amax(v);
    const uint32_t gmask = 0xFu << ((static_cast<int>(threadIdx.x) & 31) & ~3);
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
    reinterpret_cast<int2*>(dst_qs)[sub4] = make_int2(
        pack_q8x4(qv(__low2float(v.p0)), qv(__high2float(v.p0)), qv(__low2float(v.p1)),
                  qv(__high2float(v.p1))),
        pack_q8x4(qv(__low2float(v.p2)), qv(__high2float(v.p2)), qv(__low2float(v.p3)),
                  qv(__high2float(v.p3))));
    if (sub4 == 0) *dst_d = d;
}

__device__ __forceinline__ void quantize_q8_1_pair16(Bf16x8 v0, Bf16x8 v1, int lane, uint4& xq,
                                                     float& xd) {
    float amax = fmaxf(bf16x8_amax(v0), bf16x8_amax(v1));
    const uint32_t pmask = 0x3u << (lane & ~1);
    amax = fmaxf(amax, __shfl_xor_sync(pmask, amax, 1));
    xd = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
    xq.x = static_cast<uint32_t>(pack_q8x4(qv(__low2float(v0.p0)), qv(__high2float(v0.p0)),
                                           qv(__low2float(v0.p1)), qv(__high2float(v0.p1))));
    xq.y = static_cast<uint32_t>(pack_q8x4(qv(__low2float(v0.p2)), qv(__high2float(v0.p2)),
                                           qv(__low2float(v0.p3)), qv(__high2float(v0.p3))));
    xq.z = static_cast<uint32_t>(pack_q8x4(qv(__low2float(v1.p0)), qv(__high2float(v1.p0)),
                                           qv(__low2float(v1.p1)), qv(__high2float(v1.p1))));
    xq.w = static_cast<uint32_t>(pack_q8x4(qv(__low2float(v1.p2)), qv(__high2float(v1.p2)),
                                           qv(__low2float(v1.p3)), qv(__high2float(v1.p3))));
}

__device__ __forceinline__ uint4 transpose_4x4_u32(uint4 v, int t) {
    const uint32_t s0 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? v.x : v.y, 1);
    const uint32_t s1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? v.z : v.w, 1);
    const uint32_t ux = (t & 1) ? s0 : v.x;
    const uint32_t uy = (t & 1) ? v.y : s0;
    const uint32_t uz = (t & 1) ? s1 : v.z;
    const uint32_t uw = (t & 1) ? v.w : s1;
    const uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? ux : uz, 2);
    const uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? uy : uw, 2);
    return make_uint4((t & 2) ? q0 : ux, (t & 2) ? q1 : uy, (t & 2) ? uz : q0, (t & 2) ? uw : q1);
}

// Stride 132 (4 mod 32, 16B aligned) enables aligned STS.128 writes and conflict-free MMA reads.
struct alignas(16) HcQ8TileStage {
    uint32_t w[16][132];
    float d[16][17];
};

template <int M>
union HcQ8TileSmem {
    HcQ8TileStage q;
    float red[4][M][17];
};

template <int M, bool PreQ>
struct HcDownXSmem {
    alignas(16) int32_t qs[M][16][8];
    float d[M][16];
};

template <int M>
struct HcDownXSmem<M, true> {
    int32_t qs[1][1][1];
    float d[1][1];
};

template <bool PreQ, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
hc_down_inject_silu_q8_split_m1_kernel(const uint4* __restrict__ w_qs_u4,
                                       const uint32_t* __restrict__ w_ds_u32,
                                       const __nv_bfloat16* __restrict__ xn,
                                       const int32_t* __restrict__ x_q8_qs,
                                       const float* __restrict__ x_q8_ds,
                                       __nv_bfloat16* __restrict__ lo_out,
                                       float* __restrict__ inject_out, int rows,
                                       bool merged_inject) {
    __shared__ float sm[8][2];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 2;
    const int row1 = row0 + 1;
    const bool v0_ok = row0 < rows;
    const bool v1_ok = row1 < rows;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();
    const int sb = lane >> 1;
    const int h = lane & 1;
    const int src_d = lane >> 2;
    const bool hi_d = (lane & 2) != 0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int blk_base = (p * 8 + warp) * 16;
        const int b = blk_base + sb;
        const std::size_t qoff = static_cast<std::size_t>(b) * 2u + static_cast<std::size_t>(h);
        const uint4 wv0 =
            v0_ok ? seppia::kernels::l2::ld_stream_256b<Evict>(
                        w_qs_u4 + static_cast<std::size_t>(row0) * 512u + qoff, wpol)
                  : make_uint4(0u, 0u, 0u, 0u);
        const uint4 wv1 =
            v1_ok ? seppia::kernels::l2::ld_stream_256b<Evict>(
                        w_qs_u4 + static_cast<std::size_t>(row1) * 512u + qoff, wpol)
                  : make_uint4(0u, 0u, 0u, 0u);
        const int ds_row = (lane < 8) ? row0 : row1;
        const uint32_t d_pair =
            (lane < 16 && ds_row < rows)
                ? ld_u32_stream_q8<Evict>(
                      w_ds_u32 + static_cast<std::size_t>(ds_row) * 128u +
                          static_cast<std::size_t>(blk_base >> 1) +
                          static_cast<std::size_t>(lane & 7),
                      wpol)
                : 0u;
        uint4 xq{};
        float xd = 0.0f;
        if constexpr (PreQ) {
            (void)xn;
            xq = __ldg(reinterpret_cast<const uint4*>(x_q8_qs + static_cast<std::size_t>(b) * 8u +
                                                      static_cast<std::size_t>(h) * 4u));
            xd = __ldg(x_q8_ds + static_cast<std::size_t>(b) * 2u);
        } else {
            (void)x_q8_qs;
            (void)x_q8_ds;
            const auto* xn_u4 = reinterpret_cast<const uint4*>(xn);
            const std::size_t xoff = static_cast<std::size_t>(b) * 4u + static_cast<std::size_t>(h) * 2u;
            const Bf16x8 xv0 = u4_to_bf16x8(__ldg(xn_u4 + xoff));
            const Bf16x8 xv1 = u4_to_bf16x8(__ldg(xn_u4 + xoff + 1u));
            quantize_q8_1_pair16(xv0, xv1, lane, xq, xd);
        }
        const uint32_t dw0 = __shfl_sync(0xFFFFFFFFu, d_pair, src_d);
        const uint32_t dw1 = __shfl_sync(0xFFFFFFFFu, d_pair, 8 + src_d);
        const float wd0 = seppia::kernels::quant_f16_to_f32(
            static_cast<uint16_t>(hi_d ? (dw0 >> 16) : (dw0 & 0xFFFFu)));
        const float wd1 = seppia::kernels::quant_f16_to_f32(
            static_cast<uint16_t>(hi_d ? (dw1 >> 16) : (dw1 & 0xFFFFu)));
        int dp0 = __dp4a(static_cast<int32_t>(wv0.x), static_cast<int32_t>(xq.x), 0);
        dp0 = __dp4a(static_cast<int32_t>(wv0.y), static_cast<int32_t>(xq.y), dp0);
        dp0 = __dp4a(static_cast<int32_t>(wv0.z), static_cast<int32_t>(xq.z), dp0);
        dp0 = __dp4a(static_cast<int32_t>(wv0.w), static_cast<int32_t>(xq.w), dp0);
        int dp1 = __dp4a(static_cast<int32_t>(wv1.x), static_cast<int32_t>(xq.x), 0);
        dp1 = __dp4a(static_cast<int32_t>(wv1.y), static_cast<int32_t>(xq.y), dp1);
        dp1 = __dp4a(static_cast<int32_t>(wv1.z), static_cast<int32_t>(xq.z), dp1);
        dp1 = __dp4a(static_cast<int32_t>(wv1.w), static_cast<int32_t>(xq.w), dp1);
        acc0 = fmaf(wd0 * xd, static_cast<float>(dp0), acc0);
        acc1 = fmaf(wd1 * xd, static_cast<float>(dp1), acc1);
    }

    const float part0 = seppia::kernels::warp_reduce_sum(acc0);
    const float part1 = seppia::kernels::warp_reduce_sum(acc1);
    if (lane == 0) {
        sm[warp][0] = part0;
        sm[warp][1] = part1;
    }
    __syncthreads();

    if (tid < 2) {
        const int row = row0 + tid;
        if (row < rows) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += sm[w][tid];
            const float raw = seppia::kernels::round_bf16(s);
            const float v = raw * 0.25f;
            if (row < 256) {
                lo_out[row] = __float2bfloat16_rn(silu_f32(v));
            } else if (merged_inject && inject_out != nullptr) {
                inject_out[row - 256] = 2.0f * sigmoid_f32(v);
            }
        }
    }
}

template <int M, bool PreQ, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(128, 4)
hc_down_inject_silu_q8_split_mma_kernel(const uint4* __restrict__ w_qs_u4,
                                        const uint32_t* __restrict__ w_ds_u32,
                                        const __nv_bfloat16* __restrict__ xn,
                                        const int32_t* __restrict__ x_q8_qs,
                                        const float* __restrict__ x_q8_ds,
                                        __nv_bfloat16* __restrict__ lo_out,
                                        float* __restrict__ inject_out, int rows,
                                        bool merged_inject, float* __restrict__ split_partial,
                                        uint32_t* __restrict__ split_done) {
    constexpr int k_gsk = 4;
    constexpr int k_nchunks512 = 16;
    __shared__ HcQ8TileSmem<M> sm;
    __shared__ HcDownXSmem<M, PreQ> sx;
    __shared__ uint32_t sm_is_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int bx = static_cast<int>(blockIdx.x);
    const int gsk = static_cast<int>(blockIdx.y);
    const int r0 = bx * 16;
    if (r0 >= rows) return;

    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();
    int row_ids[4];
    bool row_valid[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r = r0 + warp * 4 + k;
        row_valid[k] = (r < rows);
        row_ids[k] = row_valid[k] ? r : 0;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = gsk; c < k_nchunks512; c += k_gsk) {
        uint4 qw[4];
        uint32_t dp[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const std::size_t gb =
                static_cast<std::size_t>(row_ids[k]) * k_nchunks512 + static_cast<std::size_t>(c);
            qw[k] = row_valid[k]
                        ? seppia::kernels::l2::ld_stream_256b<Evict>(
                              w_qs_u4 + gb * 32u + static_cast<std::size_t>(lane), wpol)
                        : make_uint4(0u, 0u, 0u, 0u);
            dp[k] = (row_valid[k] && lane < 8)
                        ? ld_u32_stream_q8<Evict>(
                              w_ds_u32 + gb * 8u + static_cast<std::size_t>(lane), wpol)
                        : 0u;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r_local = warp * 4 + k;
            *reinterpret_cast<uint4*>(sm.q.w[r_local] + lane * 4) = qw[k];
            if (lane < 8) {
                sm.q.d[r_local][lane * 2] =
                    seppia::kernels::quant_f16_to_f32(static_cast<uint16_t>(dp[k] & 0xFFFFu));
                sm.q.d[r_local][lane * 2 + 1] =
                    seppia::kernels::quant_f16_to_f32(static_cast<uint16_t>(dp[k] >> 16));
            }
        }
        const int blk_base = c << 4;
        if constexpr (!PreQ) {
            const auto* xn_u4 = reinterpret_cast<const uint4*>(xn);
            const int grp = tid >> 2;
            const int sub4 = tid & 3;
            const int total_blks = M * 16;
            for (int bi = grp; bi < total_blks; bi += 32) {
                const int mi = bi >> 4;
                const int sb = bi & 15;
                const std::size_t off =
                    (static_cast<std::size_t>(mi) * 256u + static_cast<std::size_t>(blk_base + sb)) *
                        4u +
                    static_cast<std::size_t>(sub4);
                quantize_q8_1_lane4_smem(u4_to_bf16x8(__ldg(xn_u4 + off)), sx.qs[mi][sb],
                                         &sx.d[mi][sb], sub4);
            }
        } else {
            (void)xn;
            (void)sx;
        }
        __syncthreads();

#pragma unroll
        for (int ws = 0; ws < 4; ++ws) {
            const int sb = warp * 4 + ws;
            const uint32_t a_op[4] = {sm.q.w[rg][sb * 8 + t], sm.q.w[rg + 8][sb * 8 + t],
                                      sm.q.w[rg][sb * 8 + 4 + t], sm.q.w[rg + 8][sb * 8 + 4 + t]};
            uint32_t b0 = 0u;
            uint32_t b1 = 0u;
            if (rg < M) {
                if constexpr (PreQ) {
                    const std::size_t qbase =
                        (static_cast<std::size_t>(rg) * 256u +
                         static_cast<std::size_t>(blk_base + sb)) *
                        8u;
                    b0 = static_cast<uint32_t>(__ldg(x_q8_qs + qbase + static_cast<std::size_t>(t)));
                    b1 = static_cast<uint32_t>(
                        __ldg(x_q8_qs + qbase + static_cast<std::size_t>(4 + t)));
                } else {
                    b0 = static_cast<uint32_t>(sx.qs[rg][sb][t]);
                    b1 = static_cast<uint32_t>(sx.qs[rg][sb][4 + t]);
                }
            }
            int32_t d_int[4] = {0, 0, 0, 0};
            seppia::kernels::mma_m16n8k32_s8(d_int, a_op, b0, b1);
            const float d_a = sm.q.d[rg][sb];
            const float d_b = sm.q.d[rg + 8][sb];
            float xd0 = 0.0f;
            float xd1 = 0.0f;
            if constexpr (PreQ) {
                if (2 * t < M) {
                    xd0 = __ldg(x_q8_ds + (static_cast<std::size_t>(2 * t) * 256u +
                                           static_cast<std::size_t>(blk_base + sb)) *
                                              2u);
                }
                if (2 * t + 1 < M) {
                    xd1 = __ldg(x_q8_ds + (static_cast<std::size_t>(2 * t + 1) * 256u +
                                           static_cast<std::size_t>(blk_base + sb)) *
                                              2u);
                }
            } else {
                (void)x_q8_qs;
                (void)x_q8_ds;
                if (2 * t < M) xd0 = sx.d[2 * t][sb];
                if (2 * t + 1 < M) xd1 = sx.d[2 * t + 1][sb];
            }
            acc[0] = fmaf(d_a * xd0, static_cast<float>(d_int[0]), acc[0]);
            acc[1] = fmaf(d_a * xd1, static_cast<float>(d_int[1]), acc[1]);
            acc[2] = fmaf(d_b * xd0, static_cast<float>(d_int[2]), acc[2]);
            acc[3] = fmaf(d_b * xd1, static_cast<float>(d_int[3]), acc[3]);
        }
        if (c + k_gsk < k_nchunks512) __syncthreads();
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

    if (tid < 16 * M) {
        const int pm = tid >> 4;
        const int pr = tid & 15;
        const float s =
            sm.red[0][pm][pr] + sm.red[1][pm][pr] + sm.red[2][pm][pr] + sm.red[3][pm][pr];
        __stcg(split_partial +
                   (static_cast<std::size_t>(bx) * k_gsk + static_cast<std::size_t>(gsk)) *
                       (16 * M) +
                   static_cast<std::size_t>(pm) * 16u + static_cast<std::size_t>(pr),
               s);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t ticket;
        // Acquire-release atomic orders prior split_partial stores before last-CTA __ldcg reads.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(split_done + bx)
                     : "memory");
        sm_is_last = ((ticket & (k_gsk - 1u)) == (k_gsk - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (sm_is_last == 0u) return;

    if (tid < 16 * M) {
        const int pm = tid >> 4;
        const int pr = tid & 15;
        const int row = r0 + pr;
        if (row < rows) {
            float total = 0.0f;
            const std::size_t base_off = static_cast<std::size_t>(bx) * k_gsk * (16 * M) +
                                         static_cast<std::size_t>(pm) * 16u +
                                         static_cast<std::size_t>(pr);
#pragma unroll
            for (int k = 0; k < k_gsk; ++k) {
                total += __ldcg(split_partial + base_off + static_cast<std::size_t>(k) * (16 * M));
            }
            const float raw = seppia::kernels::round_bf16(total);
            const float v = raw * 0.25f;
            if (row < 256) {
                lo_out[static_cast<std::size_t>(pm) * 256u + static_cast<std::size_t>(row)] =
                    __float2bfloat16_rn(silu_f32(v));
            } else if (merged_inject && inject_out != nullptr) {
                inject_out[static_cast<std::size_t>(pm) * 4u +
                           static_cast<std::size_t>(row - 256)] = 2.0f * sigmoid_f32(v);
            }
        }
    }
}

template <seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(512, 2)
hc_up_pre_mix_q8_split_m1_kernel(const uint4* __restrict__ w_qs_u4,
                                 const uint32_t* __restrict__ w_ds_u32,
                                 const __nv_bfloat16* __restrict__ lo,
                                 const __nv_bfloat16* __restrict__ xn,
                                 __nv_bfloat16* __restrict__ mixed, int hidden,
                                 __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                                 int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    (void)num_taps;
    __shared__ alignas(16) int32_t s_lo_qs[8][8];
    __shared__ float s_lo_d[8];
    __shared__ float s_wd[4][32][8];
    __shared__ float s_xn[4][32];
    __shared__ uint16_t s_out[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int g = tid >> 4;
    const int l16 = tid & 15;
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    const int d = blk * 32 + g;
    uint4 wv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const std::size_t row = static_cast<std::size_t>(c) * hidden + static_cast<std::size_t>(d);
        wv[c] = seppia::kernels::l2::ld_stream_256b<Evict>(
            w_qs_u4 + row * 16u + static_cast<std::size_t>(l16), wpol);
    }

    const int ds_c = tid >> 7;
    const int ds_dl = (tid >> 2) & 31;
    const int ds_p = tid & 3;
    const std::size_t ds_row =
        static_cast<std::size_t>(ds_c) * hidden + static_cast<std::size_t>(blk * 32 + ds_dl);
    const uint32_t dp =
        ld_u32_stream_q8<Evict>(w_ds_u32 + ds_row * 4u + static_cast<std::size_t>(ds_p), wpol);
    s_wd[ds_c][ds_dl][ds_p * 2] =
        seppia::kernels::quant_f16_to_f32(static_cast<uint16_t>(dp & 0xFFFFu));
    s_wd[ds_c][ds_dl][ds_p * 2 + 1] =
        seppia::kernels::quant_f16_to_f32(static_cast<uint16_t>(dp >> 16));

    if (tid < 32) {
        const Bf16x8 lv = u4_to_bf16x8(__ldg(reinterpret_cast<const uint4*>(lo) + tid));
        quantize_q8_1_lane4_smem(lv, s_lo_qs[tid >> 2], &s_lo_d[tid >> 2], tid & 3);
    } else if (tid < 160) {
        const int idx = tid - 32;
        const int c = idx >> 5;
        const int dl = idx & 31;
        const std::size_t row =
            static_cast<std::size_t>(c) * hidden + static_cast<std::size_t>(blk * 32 + dl);
        s_xn[c][dl] = __bfloat162float(__ldg(xn + row));
    }
    __syncthreads();

    const int b = l16 >> 1;
    const int h = l16 & 1;
    const uint4 xq = *reinterpret_cast<const uint4*>(&s_lo_qs[b][h * 4]);
    const float xd = s_lo_d[b];

    float acc_mix = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int qdp = __dp4a(static_cast<int32_t>(wv[c].x), static_cast<int32_t>(xq.x), 0);
        qdp = __dp4a(static_cast<int32_t>(wv[c].y), static_cast<int32_t>(xq.y), qdp);
        qdp = __dp4a(static_cast<int32_t>(wv[c].z), static_cast<int32_t>(xq.z), qdp);
        qdp = __dp4a(static_cast<int32_t>(wv[c].w), static_cast<int32_t>(xq.w), qdp);
        const float term = (s_wd[c][g][b] * xd) * static_cast<float>(qdp);
        const float dot = seppia::kernels::half_warp_reduce_sum(term);
        if (l16 == 0) {
            const float gv = seppia::kernels::round_bf16(dot);
            acc_mix = fmaf(s_xn[c][g], sigmoid_f32(gv), acc_mix);
        }
    }
    if (l16 == 0) {
        s_out[g] = seppia::kernels::f32_to_bf16_bits(acc_mix * 0.25f);
    }
    __syncthreads();

    if (tid < 32) {
        const int out_d = blk * 32 + tid;
        const uint16_t ob = s_out[tid];
        const __nv_bfloat16 out_bf = __ushort_as_bfloat16(ob);
        mixed[out_d] = out_bf;
        if (taps != nullptr) {
            taps[static_cast<std::size_t>(tap_slot) * hidden + static_cast<std::size_t>(out_d)] =
                out_bf;
        }
        if (q8_qs != nullptr) {
            emit_q8_1_warp32(seppia::kernels::bf16_bits_to_f32(ob),
                             q8_qs + static_cast<std::size_t>(blk) * 8u, q8_ds + blk, tid);
        }
    }
}

template <int M, seppia::kernels::l2::Evict Evict>
__global__ void __launch_bounds__(256, 4)
hc_up_pre_mix_q8_split_mma_kernel(const uint4* __restrict__ w_qs_u4,
                                  const uint32_t* __restrict__ w_ds_u32,
                                  const __nv_bfloat16* __restrict__ lo,
                                  const __nv_bfloat16* __restrict__ xn,
                                  __nv_bfloat16* __restrict__ mixed, int hidden,
                                  __nv_bfloat16* __restrict__ taps, int num_taps, int tap_slot,
                                  int32_t* __restrict__ q8_qs, float2* __restrict__ q8_ds) {
    __shared__ alignas(16) int32_t s_lo_qs[M][8][8];
    __shared__ float s_lo_d[M][8];
    // Stride 33 avoids bank conflicts when warps write 16-col halves and reduce across c=0..3.
    __shared__ float s_mix[4][M][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = lane >> 2;
    const int t = lane & 3;
    const int blk = static_cast<int>(blockIdx.x);
    const uint64_t wpol = seppia::kernels::l2::policy<Evict>();

    if (tid < M * 32) {
        const Bf16x8 lv = u4_to_bf16x8(__ldg(reinterpret_cast<const uint4*>(lo) + tid));
        const int mi = tid >> 5;
        const int sb = (tid >> 2) & 7;
        quantize_q8_1_lane4_smem(lv, s_lo_qs[mi][sb], &s_lo_d[mi][sb], tid & 3);
    }
    __syncthreads();

    const int c_grp = warp >> 1;
    const int half = warp & 1;
    const int d0 = blk * 32 + half * 16;
    const std::size_t row_a =
        static_cast<std::size_t>(c_grp) * hidden + static_cast<std::size_t>(d0 + rg);
    const std::size_t row_b = row_a + 8u;

    const uint32_t da_pair =
        ld_u32_stream_q8<Evict>(w_ds_u32 + row_a * 4u + static_cast<std::size_t>(t), wpol);
    const uint32_t db_pair =
        ld_u32_stream_q8<Evict>(w_ds_u32 + row_b * 4u + static_cast<std::size_t>(t), wpol);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (int jb = 0; jb < 4; ++jb) {
        const std::size_t woff = static_cast<std::size_t>(jb * 4 + t);
        const uint4 qa = seppia::kernels::l2::ld_stream_256b<Evict>(w_qs_u4 + row_a * 16u + woff, wpol);
        const uint4 qb = seppia::kernels::l2::ld_stream_256b<Evict>(w_qs_u4 + row_b * 16u + woff, wpol);
        const uint4 ta = transpose_4x4_u32(qa, t);
        const uint4 tb = transpose_4x4_u32(qb, t);
        const uint32_t da_jb = __shfl_sync(0xFFFFFFFFu, da_pair, rg * 4 + jb);
        const uint32_t db_jb = __shfl_sync(0xFFFFFFFFu, db_pair, rg * 4 + jb);

        const int sb0 = jb * 2;
        const uint32_t a_op0[4] = {ta.x, tb.x, ta.y, tb.y};
        const uint32_t b00 = (rg < M) ? static_cast<uint32_t>(s_lo_qs[rg][sb0][t]) : 0u;
        const uint32_t b01 = (rg < M) ? static_cast<uint32_t>(s_lo_qs[rg][sb0][4 + t]) : 0u;
        int32_t d_int0[4] = {0, 0, 0, 0};
        seppia::kernels::mma_m16n8k32_s8(d_int0, a_op0, b00, b01);
        const float d_a0 = seppia::kernels::quant_f16_to_f32(static_cast<uint16_t>(da_jb & 0xFFFFu));
        const float d_b0 = seppia::kernels::quant_f16_to_f32(static_cast<uint16_t>(db_jb & 0xFFFFu));
        const float xd00 = (2 * t < M) ? s_lo_d[2 * t][sb0] : 0.0f;
        const float xd01 = (2 * t + 1 < M) ? s_lo_d[2 * t + 1][sb0] : 0.0f;
        acc[0] = fmaf(d_a0 * xd00, static_cast<float>(d_int0[0]), acc[0]);
        acc[1] = fmaf(d_a0 * xd01, static_cast<float>(d_int0[1]), acc[1]);
        acc[2] = fmaf(d_b0 * xd00, static_cast<float>(d_int0[2]), acc[2]);
        acc[3] = fmaf(d_b0 * xd01, static_cast<float>(d_int0[3]), acc[3]);

        const int sb1 = sb0 + 1;
        const uint32_t a_op1[4] = {ta.z, tb.z, ta.w, tb.w};
        const uint32_t b10 = (rg < M) ? static_cast<uint32_t>(s_lo_qs[rg][sb1][t]) : 0u;
        const uint32_t b11 = (rg < M) ? static_cast<uint32_t>(s_lo_qs[rg][sb1][4 + t]) : 0u;
        int32_t d_int1[4] = {0, 0, 0, 0};
        seppia::kernels::mma_m16n8k32_s8(d_int1, a_op1, b10, b11);
        const float d_a1 = seppia::kernels::quant_f16_to_f32(static_cast<uint16_t>(da_jb >> 16));
        const float d_b1 = seppia::kernels::quant_f16_to_f32(static_cast<uint16_t>(db_jb >> 16));
        const float xd10 = (2 * t < M) ? s_lo_d[2 * t][sb1] : 0.0f;
        const float xd11 = (2 * t + 1 < M) ? s_lo_d[2 * t + 1][sb1] : 0.0f;
        acc[0] = fmaf(d_a1 * xd10, static_cast<float>(d_int1[0]), acc[0]);
        acc[1] = fmaf(d_a1 * xd11, static_cast<float>(d_int1[1]), acc[1]);
        acc[2] = fmaf(d_b1 * xd10, static_cast<float>(d_int1[2]), acc[2]);
        acc[3] = fmaf(d_b1 * xd11, static_cast<float>(d_int1[3]), acc[3]);
    }

    const std::size_t hc_dim = static_cast<std::size_t>(hidden) * 4u;
    const int m0 = 2 * t;
    const int m1 = 2 * t + 1;
    if (m0 < M) {
        const float ga0 = seppia::kernels::round_bf16(acc[0]);
        const float gb0 = seppia::kernels::round_bf16(acc[2]);
        const float xa0 = __bfloat162float(__ldg(xn + static_cast<std::size_t>(m0) * hc_dim + row_a));
        const float xb0 = __bfloat162float(__ldg(xn + static_cast<std::size_t>(m0) * hc_dim + row_b));
        s_mix[c_grp][m0][half * 16 + rg] = xa0 * sigmoid_f32(ga0);
        s_mix[c_grp][m0][half * 16 + rg + 8] = xb0 * sigmoid_f32(gb0);
    }
    if (m1 < M) {
        const float ga1 = seppia::kernels::round_bf16(acc[1]);
        const float gb1 = seppia::kernels::round_bf16(acc[3]);
        const float xa1 = __bfloat162float(__ldg(xn + static_cast<std::size_t>(m1) * hc_dim + row_a));
        const float xb1 = __bfloat162float(__ldg(xn + static_cast<std::size_t>(m1) * hc_dim + row_b));
        s_mix[c_grp][m1][half * 16 + rg] = xa1 * sigmoid_f32(ga1);
        s_mix[c_grp][m1][half * 16 + rg + 8] = xb1 * sigmoid_f32(gb1);
    }
    __syncthreads();

    if (warp < M) {
        const int d = blk * 32 + lane;
        const float sum = (((s_mix[0][warp][lane] + s_mix[1][warp][lane]) + s_mix[2][warp][lane]) +
                           s_mix[3][warp][lane]) *
                          0.25f;
        const __nv_bfloat16 out_bf = __float2bfloat16_rn(sum);
        mixed[static_cast<std::size_t>(warp) * hidden + static_cast<std::size_t>(d)] = out_bf;
        if (taps != nullptr) {
            const std::size_t tap_off =
                (static_cast<std::size_t>(warp) * static_cast<std::size_t>(num_taps) +
                 static_cast<std::size_t>(tap_slot)) *
                    static_cast<std::size_t>(hidden) +
                static_cast<std::size_t>(d);
            taps[tap_off] = out_bf;
        }
        if (q8_qs != nullptr) {
            const std::size_t blk_idx =
                static_cast<std::size_t>(warp) * static_cast<std::size_t>(hidden >> 5) +
                static_cast<std::size_t>(blk);
            emit_q8_1_warp32(__bfloat162float(out_bf), q8_qs + blk_idx * 8u, q8_ds + blk_idx, lane);
        }
    }
}

template <bool PreQ, seppia::kernels::l2::Evict Evict>
void launch_hc_down_inject_silu_q8_split_impl(const weights::Dense& w, const __nv_bfloat16* xn,
                                              const int32_t* x_q8_qs, const float* x_q8_ds,
                                              __nv_bfloat16* lo_out, float* inject_out, int tokens,
                                              bool merged_inject, float* split_partial,
                                              uint32_t* split_done, cudaStream_t stream) {
    const auto* w_qs_u4 = reinterpret_cast<const uint4*>(w.data);
    const auto* w_ds_u32 = reinterpret_cast<const uint32_t*>(w.scales);
    if (tokens == 1) {
        const unsigned grid = static_cast<unsigned>((w.rows + 1) / 2);
        hc_down_inject_silu_q8_split_m1_kernel<PreQ, Evict><<<grid, 256, 0, stream>>>(
            w_qs_u4, w_ds_u32, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, w.rows, merged_inject);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned>((w.rows + 15) / 16), 4u);
    switch (tokens) {
        case 2:
            hc_down_inject_silu_q8_split_mma_kernel<2, PreQ, Evict><<<grid, 128, 0, stream>>>(
                w_qs_u4, w_ds_u32, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, w.rows, merged_inject,
                split_partial, split_done);
            break;
        case 3:
            hc_down_inject_silu_q8_split_mma_kernel<3, PreQ, Evict><<<grid, 128, 0, stream>>>(
                w_qs_u4, w_ds_u32, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, w.rows, merged_inject,
                split_partial, split_done);
            break;
        case 4:
            hc_down_inject_silu_q8_split_mma_kernel<4, PreQ, Evict><<<grid, 128, 0, stream>>>(
                w_qs_u4, w_ds_u32, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, w.rows, merged_inject,
                split_partial, split_done);
            break;
        case 5:
            hc_down_inject_silu_q8_split_mma_kernel<5, PreQ, Evict><<<grid, 128, 0, stream>>>(
                w_qs_u4, w_ds_u32, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, w.rows, merged_inject,
                split_partial, split_done);
            break;
        case 6:
            hc_down_inject_silu_q8_split_mma_kernel<6, PreQ, Evict><<<grid, 128, 0, stream>>>(
                w_qs_u4, w_ds_u32, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, w.rows, merged_inject,
                split_partial, split_done);
            break;
        case 7:
            hc_down_inject_silu_q8_split_mma_kernel<7, PreQ, Evict><<<grid, 128, 0, stream>>>(
                w_qs_u4, w_ds_u32, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, w.rows, merged_inject,
                split_partial, split_done);
            break;
        case 8:
            hc_down_inject_silu_q8_split_mma_kernel<8, PreQ, Evict><<<grid, 128, 0, stream>>>(
                w_qs_u4, w_ds_u32, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, w.rows, merged_inject,
                split_partial, split_done);
            break;
        default:
            SEPPIA_CHECK(false, "qwen4::hc_down_inject_silu_q8_split: tokens out of range");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <seppia::kernels::l2::Evict Evict>
void launch_hc_up_pre_mix_q8_split_evict(const weights::Dense& w_up, const __nv_bfloat16* lo,
                                         const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens,
                                         int hidden, __nv_bfloat16* taps, int num_taps,
                                         int tap_slot, int32_t* q8_qs, float2* q8_ds,
                                         cudaStream_t stream) {
    const auto* w_qs_u4 = reinterpret_cast<const uint4*>(w_up.data);
    const auto* w_ds_u32 = reinterpret_cast<const uint32_t*>(w_up.scales);
    const unsigned grid = static_cast<unsigned>(hidden >> 5);
    if (tokens == 1) {
        hc_up_pre_mix_q8_split_m1_kernel<Evict><<<grid, 512, 0, stream>>>(
            w_qs_u4, w_ds_u32, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    switch (tokens) {
        case 2:
            hc_up_pre_mix_q8_split_mma_kernel<2, Evict><<<grid, 256, 0, stream>>>(
                w_qs_u4, w_ds_u32, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 3:
            hc_up_pre_mix_q8_split_mma_kernel<3, Evict><<<grid, 256, 0, stream>>>(
                w_qs_u4, w_ds_u32, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 4:
            hc_up_pre_mix_q8_split_mma_kernel<4, Evict><<<grid, 256, 0, stream>>>(
                w_qs_u4, w_ds_u32, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 5:
            hc_up_pre_mix_q8_split_mma_kernel<5, Evict><<<grid, 256, 0, stream>>>(
                w_qs_u4, w_ds_u32, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 6:
            hc_up_pre_mix_q8_split_mma_kernel<6, Evict><<<grid, 256, 0, stream>>>(
                w_qs_u4, w_ds_u32, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 7:
            hc_up_pre_mix_q8_split_mma_kernel<7, Evict><<<grid, 256, 0, stream>>>(
                w_qs_u4, w_ds_u32, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        case 8:
            hc_up_pre_mix_q8_split_mma_kernel<8, Evict><<<grid, 256, 0, stream>>>(
                w_qs_u4, w_ds_u32, lo, xn, mixed, hidden, taps, num_taps, tap_slot, q8_qs, q8_ds);
            break;
        default:
            SEPPIA_CHECK(false, "qwen4::hc_up_pre_mix_q8_split: tokens out of range");
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int k_n_threads>
__device__ __forceinline__ float block_reduce_sum_n(float v, float* smem) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float acc = (lane < (k_n_threads >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset);
        }
        if (lane == 0) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float softplus_f32(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

__device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(seppia::kernels::bf16_lo_to_f32(u.x), seppia::kernels::bf16_hi_to_f32(u.x),
                       seppia::kernels::bf16_lo_to_f32(u.y), seppia::kernels::bf16_hi_to_f32(u.y));
}

__device__ __forceinline__ void store_bf16x4_f32(__nv_bfloat16* p, float4 v) {
    const uint2 u =
        make_uint2(seppia::kernels::pack_bf16x2(v.x, v.y), seppia::kernels::pack_bf16x2(v.z, v.w));
    *reinterpret_cast<uint2*>(p) = u;
}

__device__ __forceinline__ float dot4_f32(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ void rope_sincos_cody_waite(int pair, int64_t pos,
                                                       float neg_2_log_theta_over_d, float& s,
                                                       float& c) {
    // Cody-Waite 2*pi reduction before hardware __sincosf avoids libm local-memory stack spills.
    constexpr float k_inv_two_pi = 0.15915494309189533577f;
    constexpr float k_two_pi_hi = 6.28318500518798828125f;
    constexpr float k_two_pi_lo = 3.019915982909033e-7f;
    const float inv_freq = expf(static_cast<float>(pair) * neg_2_log_theta_over_d);
    const float angle = static_cast<float>(pos) * inv_freq;
    const float turns = rintf(angle * k_inv_two_pi);
    const float rem = fmaf(-turns, k_two_pi_lo, fmaf(-turns, k_two_pi_hi, angle));
    __sincosf(rem, &s, &c);
}

template <int k_n_threads>
__device__ __forceinline__ void rmsnorm_neox_rope_head(
    const __nv_bfloat16* __restrict__ src, const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ dst, int head_dim, int rotary_dim, float eps,
    float neg_2_log_theta_over_d, int64_t pos, bool apply_rope, float* smem, float* s_rot) {
    const int tid = static_cast<int>(threadIdx.x);
    const float v = (tid < head_dim) ? __bfloat162float(src[tid]) : 0.0f;
    const float inv_rms =
        rsqrtf(block_reduce_sum_n<k_n_threads>(v * v, smem) / static_cast<float>(head_dim) + eps);
    const float w = (tid < head_dim && norm_w != nullptr) ? norm_w[tid] : 1.0f;
    const __nv_bfloat16 normed =
        (tid < head_dim) ? __float2bfloat16_rn(v * inv_rms * w) : __nv_bfloat16{};

    if (!apply_rope || rotary_dim <= 0) {
        if (tid < head_dim) dst[tid] = normed;
        return;
    }

    if (tid < rotary_dim) s_rot[tid] = __bfloat162float(normed);
    __syncthreads();

    const int half_dim = rotary_dim >> 1;
    if (tid < half_dim) {
        float s = 0.0f;
        float c = 0.0f;
        rope_sincos_cody_waite(tid, pos, neg_2_log_theta_over_d, s, c);
        const float x0 = s_rot[tid];
        const float x1 = s_rot[tid + half_dim];
        dst[tid] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
        dst[tid + half_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
    } else if (tid >= rotary_dim && tid < head_dim) {
        dst[tid] = normed;
    }
}

__global__ void __launch_bounds__(k_threads)
qsa_qkv_prep_bf16_kernel(const __nv_bfloat16* __restrict__ qg, int qg_row_stride,
                         const __nv_bfloat16* k_src, int k_row_stride,
                         const __nv_bfloat16* __restrict__ v_src, int v_row_stride,
                         const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
                         __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* k_out,
                         __nv_bfloat16* __restrict__ v_out, int q_heads, int kv_heads,
                         int total_slots, int head_dim, int rotary_dim, float eps,
                         float neg_2_log_theta_over_d, int64_t pos0,
                         const int64_t* __restrict__ pos_dev, bool apply_rope) {
    __shared__ float smem[k_threads >> 5];
    __shared__ float s_rot[k_threads];

    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk / total_slots;
    const int slot = blk - token * total_slots;
    const int tid = static_cast<int>(threadIdx.x);

    if (slot >= q_heads + kv_heads) {
        const int vh = slot - q_heads - kv_heads;
        if (tid < head_dim) {
            const std::size_t src_off = static_cast<std::size_t>(token) * v_row_stride +
                                        static_cast<std::size_t>(vh) * head_dim + tid;
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * kv_heads + vh) * head_dim + tid;
            v_out[dst_off] = v_src[src_off];
        }
        return;
    }

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    const float* norm_w = nullptr;
    if (slot < q_heads) {
        src = qg + static_cast<std::size_t>(token) * qg_row_stride +
              static_cast<std::size_t>(slot) * (2 * head_dim);
        dst = q_out + (static_cast<std::size_t>(token) * q_heads + slot) * head_dim;
        norm_w = q_norm_w;
    } else {
        const int kh = slot - q_heads;
        src = k_src + static_cast<std::size_t>(token) * k_row_stride +
              static_cast<std::size_t>(kh) * head_dim;
        dst = k_out + (static_cast<std::size_t>(token) * kv_heads + kh) * head_dim;
        norm_w = k_norm_w;
    }

    const int64_t pos = pos_dev != nullptr ? (pos_dev[0] + token) : (pos0 + token);
    rmsnorm_neox_rope_head<k_threads>(src, norm_w, dst, head_dim, rotary_dim, eps,
                                      neg_2_log_theta_over_d, pos, apply_rope, smem, s_rot);
}

constexpr int k_idx_threads = 128;

__global__ void __launch_bounds__(k_idx_threads)
qsa_idx_prep_bf16_kernel(const __nv_bfloat16* qk_src, int src_row_stride,
                         const float* __restrict__ q_norm_w, __nv_bfloat16* q_out,
                         __nv_bfloat16* __restrict__ k_out, int idx_q_heads, int idx_kv_heads,
                         int q_slots, int total_slots, int head_dim, int rotary_dim, float eps,
                         float neg_2_log_theta_over_d, int64_t pos0,
                         const int64_t* __restrict__ pos_dev) {
    __shared__ float smem[k_idx_threads >> 5];
    __shared__ float s_rot[k_idx_threads];

    const int blk = static_cast<int>(blockIdx.x);
    const int token = blk / total_slots;
    const int slot = blk - token * total_slots;
    const int tid = static_cast<int>(threadIdx.x);

    if (slot >= q_slots) {
        const int kh = slot - q_slots;
        if (tid < head_dim) {
            const std::size_t src_off = static_cast<std::size_t>(token) * src_row_stride +
                                        static_cast<std::size_t>(idx_q_heads + kh) * head_dim + tid;
            const std::size_t dst_off =
                (static_cast<std::size_t>(token) * idx_kv_heads + kh) * head_dim + tid;
            k_out[dst_off] = qk_src[src_off];
        }
        return;
    }

    const __nv_bfloat16* src = qk_src + static_cast<std::size_t>(token) * src_row_stride +
                               static_cast<std::size_t>(slot) * head_dim;
    __nv_bfloat16* dst = q_out + (static_cast<std::size_t>(token) * idx_q_heads + slot) * head_dim;

    const int64_t pos = pos_dev != nullptr ? (pos_dev[0] + token) : (pos0 + token);
    rmsnorm_neox_rope_head<k_idx_threads>(src, q_norm_w, dst, head_dim, rotary_dim, eps,
                                          neg_2_log_theta_over_d, pos, true, smem, s_rot);
}

constexpr int k_gdn_prefill_tile_t = 32;
constexpr int k_gdn_decode_max_tokens = 16;

template <int k_conv>
__device__ __forceinline__ void load_conv_w(const float* __restrict__ weight, int c,
                                            float (&w)[k_conv]) {
    if constexpr (k_conv == 4) {
        const float4 v = *reinterpret_cast<const float4*>(weight + static_cast<std::size_t>(c) * 4);
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    } else {
        const std::size_t base = static_cast<std::size_t>(c) * k_conv;
#pragma unroll
        for (int j = 0; j < k_conv; ++j) w[j] = weight[base + j];
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_threads)
gdn_conv1d_decode_strided_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                 const float* __restrict__ weight, const float* state_in,
                                 float* state_out, __nv_bfloat16* __restrict__ out,
                                 float* __restrict__ state_snapshots, int tokens, int channels,
                                 int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float w[k_conv];
    load_conv_w<k_conv>(weight, c, w);

    float hist[k_conv - 1];
    float commit_hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const float v = state_in ? state_in[static_cast<std::size_t>(j) * channels + c] : 0.0f;
        hist[j] = v;
        commit_hist[j] = v;
    }

    for (int t = 0; t < tokens; ++t) {
        const float xt = __bfloat162float(x[static_cast<std::size_t>(t) * x_row_stride + c]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        if (out) {
            out[static_cast<std::size_t>(t) * channels + c] = __float2bfloat16_rn(silu_f32(acc));
        }

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) hist[j] = hist[j + 1];
        hist[k_conv - 2] = xt;

        if (state_snapshots) {
            const std::size_t snap_base =
                static_cast<std::size_t>(t) * (k_conv - 1) * channels + c;
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) {
                state_snapshots[snap_base + static_cast<std::size_t>(j) * channels] = hist[j];
            }
        }
        if (t + 1 == eff_commit) {
#pragma unroll
            for (int j = 0; j < k_conv - 1; ++j) commit_hist[j] = hist[j];
        }
    }

    if (state_out) {
#pragma unroll
        for (int j = 0; j < k_conv - 1; ++j) {
            state_out[static_cast<std::size_t>(j) * channels + c] = commit_hist[j];
        }
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_threads)
gdn_conv1d_prefill_strided_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                  const float* __restrict__ weight,
                                  const float* __restrict__ state_in,
                                  __nv_bfloat16* __restrict__ out, int tokens, int channels) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    const int t_base = static_cast<int>(blockIdx.y) * k_gdn_prefill_tile_t;
    const int t_end = t_base + k_gdn_prefill_tile_t < tokens ? t_base + k_gdn_prefill_tile_t : tokens;

    float w[k_conv];
    load_conv_w<k_conv>(weight, c, w);

    float hist[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = t_base - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            hist[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            hist[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }

    for (int t = t_base; t < t_end; ++t) {
        const float xt = __bfloat162float(x[static_cast<std::size_t>(t) * x_row_stride + c]);
        float acc = w[0] * hist[0];
#pragma unroll
        for (int j = 1; j < k_conv - 1; ++j) {
            acc = fmaf(w[j], hist[j], acc);
        }
        acc = fmaf(w[k_conv - 1], xt, acc);
        out[static_cast<std::size_t>(t) * channels + c] = __float2bfloat16_rn(silu_f32(acc));

#pragma unroll
        for (int j = 0; j < k_conv - 2; ++j) hist[j] = hist[j + 1];
        hist[k_conv - 2] = xt;
    }
}

template <int k_conv>
__global__ void __launch_bounds__(k_threads)
gdn_conv1d_epilogue_strided_kernel(const __nv_bfloat16* __restrict__ x, int x_row_stride,
                                   const float* state_in, float* state_out, int channels,
                                   int eff_commit) {
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (c >= channels) return;

    float next_s[k_conv - 1];
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        const int src_t = eff_commit - (k_conv - 1) + j;
        if (src_t < 0) {
            const int s_row = src_t + (k_conv - 1);
            next_s[j] = state_in ? state_in[static_cast<std::size_t>(s_row) * channels + c] : 0.0f;
        } else {
            next_s[j] = __bfloat162float(x[static_cast<std::size_t>(src_t) * x_row_stride + c]);
        }
    }
#pragma unroll
    for (int j = 0; j < k_conv - 1; ++j) {
        state_out[static_cast<std::size_t>(j) * channels + c] = next_s[j];
    }
}

template <int k_conv>
void launch_gdn_conv1d_strided_k(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                                 const float* state_in, float* state_out, __nv_bfloat16* out,
                                 int tokens, int channels, cudaStream_t stream,
                                 float* state_snapshots, int eff_commit) {
    const int grid_c = math::ceil_div(channels, k_threads);
    if (tokens <= k_gdn_decode_max_tokens || state_snapshots != nullptr || out == nullptr) {
        gdn_conv1d_decode_strided_kernel<k_conv><<<grid_c, k_threads, 0, stream>>>(
            x, x_row_stride, weight, state_in, state_out, out, state_snapshots, tokens, channels,
            eff_commit);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid(static_cast<unsigned>(grid_c),
                    static_cast<unsigned>(math::ceil_div(tokens, k_gdn_prefill_tile_t)));
    gdn_conv1d_prefill_strided_kernel<k_conv>
        <<<grid, k_threads, 0, stream>>>(x, x_row_stride, weight, state_in, out, tokens, channels);
    CUDA_CHECK(cudaGetLastError());

    if (state_out) {
        gdn_conv1d_epilogue_strided_kernel<k_conv>
            <<<grid_c, k_threads, 0, stream>>>(x, x_row_stride, state_in, state_out, channels,
                                               eff_commit);
        CUDA_CHECK(cudaGetLastError());
    }
}

__global__ void __launch_bounds__(k_threads)
gdn_compute_gates_strided_kernel(const __nv_bfloat16* __restrict__ ba, int ba_row_stride,
                                 const float* __restrict__ a_log,
                                 const float* __restrict__ dt_bias, int total, int v_heads,
                                 bool a_is_neg_exp, float* __restrict__ g_out,
                                 float* __restrict__ beta_out) {
    const int idx = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int t = idx / v_heads;
    const int h = idx - t * v_heads;
    const std::size_t row = static_cast<std::size_t>(t) * ba_row_stride;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float a_val = __bfloat162float(ba[row + v_heads + h]) + dt_bias[h];
    g_out[idx] = neg_a * softplus_f32(a_val);
    beta_out[idx] = sigmoid_f32(__bfloat162float(ba[row + h]));
}

constexpr int k_gdn_norm_warps = 8;

template <bool EmitQ8>
__global__ void __launch_bounds__(k_threads)
gdn_rms_norm_gated_sigmoid_128_strided_kernel(const __nv_bfloat16* x,
                                              const __nv_bfloat16* __restrict__ z, int z_row_stride,
                                              const float* __restrict__ weight, int rows,
                                              int v_heads, float eps, __nv_bfloat16* out,
                                              int32_t* __restrict__ q8_qs,
                                              float2* __restrict__ q8_ds) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_gdn_norm_warps + wid;
    if (row >= rows) return;

    const int t = row / v_heads;
    const int h = row - t * v_heads;
    const std::size_t x_off = static_cast<std::size_t>(row) * 128 + static_cast<std::size_t>(lane) * 4;
    const std::size_t z_off = static_cast<std::size_t>(t) * z_row_stride +
                              static_cast<std::size_t>(h) * 128 + static_cast<std::size_t>(lane) * 4;

    const float4 xv = load_bf16x4_f32(x + x_off);
    const float ss = seppia::kernels::warp_reduce_sum(dot4_f32(xv, xv));
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 zv = load_bf16x4_f32(z + z_off);
    const float4 wv = *reinterpret_cast<const float4*>(weight + static_cast<std::size_t>(lane) * 4);

    const float4 yv = make_float4(xv.x * inv * wv.x * sigmoid_f32(zv.x),
                                  xv.y * inv * wv.y * sigmoid_f32(zv.y),
                                  xv.z * inv * wv.z * sigmoid_f32(zv.z),
                                  xv.w * inv * wv.w * sigmoid_f32(zv.w));
    if constexpr (!EmitQ8) {
        (void)q8_qs;
        (void)q8_ds;
        store_bf16x4_f32(out + x_off, yv);
    } else {
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(yv.x, yv.y);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(yv.z, yv.w);
        auto* dst2 = reinterpret_cast<__nv_bfloat162*>(out + x_off);
        dst2[0] = p0;
        dst2[1] = p1;
        const float f0 = __low2float(p0), f1 = __high2float(p0);
        const float f2 = __low2float(p1), f3 = __high2float(p1);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        auto qv = [&](float f) { return max(-127, min(127, __float2int_rn(f * inv_d))); };
        const int32_t q0 = qv(f0), q1 = qv(f1), q2 = qv(f2), q3 = qv(f3);
        const int32_t packed = pack_q8x4(q0, q1, q2, q3);
        const std::size_t blk =
            static_cast<std::size_t>(row) * 4 + static_cast<std::size_t>(lane >> 3);
        const int sub8 = lane & 7;
        q8_qs[blk * 8 + sub8] = packed;
        int32_t qsum = q0 + q1 + q2 + q3;
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 1);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 2);
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, 4);
        if (sub8 == 0) q8_ds[blk] = make_float2(d, d * static_cast<float>(qsum));
    }
}

__global__ void __launch_bounds__(k_threads)
gdn_rms_norm_gated_sigmoid_generic_strided_kernel(const __nv_bfloat16* x,
                                                  const __nv_bfloat16* __restrict__ z,
                                                  int z_row_stride,
                                                  const float* __restrict__ weight, int rows,
                                                  int v_heads, int head_dim, float eps,
                                                  __nv_bfloat16* out) {
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * k_gdn_norm_warps + wid;
    if (row >= rows) return;

    const int t = row / v_heads;
    const int h = row - t * v_heads;
    const std::size_t x_base = static_cast<std::size_t>(row) * head_dim;
    const std::size_t z_base =
        static_cast<std::size_t>(t) * z_row_stride + static_cast<std::size_t>(h) * head_dim;

    float ss = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        const float v = __bfloat162float(x[x_base + d]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(seppia::kernels::warp_reduce_sum(ss) / static_cast<float>(head_dim) + eps);
    for (int d = lane; d < head_dim; d += 32) {
        const float v = __bfloat162float(x[x_base + d]) * inv * weight[d] *
                        sigmoid_f32(__bfloat162float(z[z_base + d]));
        out[x_base + d] = __float2bfloat16_rn(v);
    }
}

template <class SrcT>
__global__ void __launch_bounds__(k_threads)
scale_unpad_vec4_kernel(const SrcT* __restrict__ src, int src_ld, __nv_bfloat16* __restrict__ dst,
                        int dst_ld, const float* __restrict__ row_scales,
                        const float* __restrict__ col_scales, int rows, int cols4) {
    const int r = static_cast<int>(blockIdx.y);
    const int c4 = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (r >= rows || c4 >= cols4) return;
    const int c = c4 << 2;
    const float rs = row_scales[r];
    const float4 cs = *reinterpret_cast<const float4*>(col_scales + c);
    float4 v{};
    if constexpr (std::is_same_v<SrcT, __nv_bfloat16>) {
        v = load_bf16x4_f32(src + static_cast<std::size_t>(r) * src_ld + c);
    } else {
        const int4 iv =
            *reinterpret_cast<const int4*>(src + static_cast<std::size_t>(r) * src_ld + c);
        v = make_float4(static_cast<float>(iv.x), static_cast<float>(iv.y),
                        static_cast<float>(iv.z), static_cast<float>(iv.w));
    }
    store_bf16x4_f32(dst + static_cast<std::size_t>(r) * dst_ld + c,
                     make_float4(v.x * rs * cs.x, v.y * rs * cs.y, v.z * rs * cs.z,
                                 v.w * rs * cs.w));
}

template <class SrcT>
__global__ void __launch_bounds__(k_threads)
scale_unpad_kernel(const SrcT* __restrict__ src, int src_ld, __nv_bfloat16* __restrict__ dst,
                   int dst_ld, const float* __restrict__ row_scales,
                   const float* __restrict__ col_scales, int rows, int cols) {
    const int r = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x) * k_threads + static_cast<int>(threadIdx.x);
    if (r >= rows || c >= cols) return;
    const SrcT raw = src[static_cast<std::size_t>(r) * src_ld + c];
    const float v =
        std::is_same_v<SrcT, __nv_bfloat16> ? __bfloat162float(raw) : static_cast<float>(raw);
    dst[static_cast<std::size_t>(r) * dst_ld + c] =
        __float2bfloat16_rn(v * row_scales[r] * col_scales[c]);
}

template <class SrcT>
void launch_scale_unpad(const SrcT* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                        const float* row_scales, const float* col_scales, int rows, int cols,
                        const char* err, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    SEPPIA_CHECK(src != nullptr && dst != nullptr && row_scales != nullptr &&
                     col_scales != nullptr && src_ld >= cols && dst_ld >= cols,
                 err);
    constexpr std::uintptr_t k_src_mask = std::is_same_v<SrcT, int32_t> ? 15u : 7u;
    if ((cols & 3) == 0 && (src_ld & 3) == 0 && (dst_ld & 3) == 0 &&
        ((reinterpret_cast<std::uintptr_t>(src) & k_src_mask) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u) && is_aligned_16(col_scales)) {
        const int cols4 = cols >> 2;
        const dim3 grid(static_cast<unsigned>(math::ceil_div(cols4, k_threads)),
                        static_cast<unsigned>(rows));
        scale_unpad_vec4_kernel<SrcT><<<grid, k_threads, 0, stream>>>(
            src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols4);
    } else {
        const dim3 grid(static_cast<unsigned>(math::ceil_div(cols, k_threads)),
                        static_cast<unsigned>(rows));
        scale_unpad_kernel<SrcT><<<grid, k_threads, 0, stream>>>(src, src_ld, dst, dst_ld,
                                                                 row_scales, col_scales, rows, cols);
    }
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void broadcast_hc_init(const __nv_bfloat16* embed, __nv_bfloat16* hc_state, int tokens, int hidden,
                       int hc_count, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((hidden & 7) == 0 && is_aligned_16(embed) && is_aligned_16(hc_state)) {
        const int n_vec = hidden >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * n_vec;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        broadcast_hc_init_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(embed), reinterpret_cast<Bf16x8*>(hc_state), tokens,
            n_vec, hc_count);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * hc_count * hidden;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        broadcast_hc_init_kernel<<<grid, k_threads, 0, stream>>>(embed, hc_state, tokens, hidden,
                                                                 hc_count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void grouped_rms_norm_bf16(const __nv_bfloat16* x, const float* w, __nv_bfloat16* out, int tokens,
                           int groups, int group_dim, float eps, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * groups);
    if (group_dim > 0 && group_dim <= 8 * k_threads && (group_dim & 7) == 0 &&
        is_aligned_16(x) && is_aligned_16(w) && is_aligned_16(out)) {
        grouped_rms_norm_bf16_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(x), reinterpret_cast<const float4*>(w),
            reinterpret_cast<Bf16x8*>(out), groups, group_dim, eps);
    } else {
        grouped_rms_norm_bf16_kernel<<<grid, k_threads, 0, stream>>>(x, w, out, groups, group_dim,
                                                                     eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool hc_silu_div_and_inject(const __nv_bfloat16* src, const __nv_bfloat16* raw_inject,
                            __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                            int hc_count, bool merged_inject, cudaStream_t stream,
                            int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && (lo_dim == k_threads);
    hc_silu_div_and_inject_kernel<<<static_cast<unsigned>(tokens), k_threads, 0, stream>>>(
        src, raw_inject, lo_out, inject_out, lo_dim, hc_count, merged_inject,
        emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
    CUDA_CHECK(cudaGetLastError());
    return emit_q8;
}

bool hc_down_inject_silu_int8(const weights::Dense& w, const __nv_bfloat16* xn,
                              __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                              int hc_count, bool merged_inject, bool evict_first,
                              float* split_partial, uint32_t* split_done, cudaStream_t stream) {
    if (tokens <= 0 || tokens > 8 || lo_dim != 256 || hc_count != 4) return false;
    if (w.format != weights::DenseFormat::int8 || w.row_map != nullptr || w.data == nullptr ||
        w.scales == nullptr || w.cols != 8192) {
        return false;
    }
    const int expected_rows = merged_inject ? 260 : 256;
    if (w.rows != expected_rows) return false;
    if (!is_aligned_16(w.data) || !is_aligned_16(xn)) return false;
    if (tokens > 1 && (split_partial == nullptr || split_done == nullptr)) return false;
    if (evict_first) {
        launch_hc_down_inject_silu_int8_evict<seppia::kernels::l2::Evict::first>(
            w, xn, lo_out, inject_out, tokens, merged_inject, split_partial, split_done, stream);
    } else {
        launch_hc_down_inject_silu_int8_evict<seppia::kernels::l2::Evict::none>(
            w, xn, lo_out, inject_out, tokens, merged_inject, split_partial, split_done, stream);
    }
    return true;
}

bool hc_down_inject_silu_q8_split(const weights::Dense& w, const __nv_bfloat16* xn,
                                  __nv_bfloat16* lo_out, float* inject_out, int tokens, int lo_dim,
                                  int hc_count, bool merged_inject, bool evict_first,
                                  float* split_partial, uint32_t* split_done, cudaStream_t stream,
                                  const int32_t* x_q8_qs, const float* x_q8_ds) {
    if (tokens <= 0 || tokens > 8 || lo_dim != 256 || hc_count != 4) return false;
    if (w.format != weights::DenseFormat::q8_0 || w.row_map != nullptr || w.data == nullptr ||
        w.scales == nullptr || w.cols != 8192) {
        return false;
    }
    const int expected_rows = merged_inject ? 260 : 256;
    if (w.rows != expected_rows) return false;
    if (!is_aligned_16(w.data) || !is_aligned_4(w.scales)) return false;
    const bool use_preq = (x_q8_qs != nullptr) && (x_q8_ds != nullptr) && is_aligned_16(x_q8_qs) &&
                          is_aligned_4(x_q8_ds);
    if (!use_preq && (xn == nullptr || !is_aligned_16(xn))) return false;
    if (tokens > 1 && (split_partial == nullptr || split_done == nullptr)) return false;
    if (use_preq) {
        if (evict_first) {
            launch_hc_down_inject_silu_q8_split_impl<true, seppia::kernels::l2::Evict::first>(
                w, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, tokens, merged_inject, split_partial,
                split_done, stream);
        } else {
            launch_hc_down_inject_silu_q8_split_impl<true, seppia::kernels::l2::Evict::none>(
                w, xn, x_q8_qs, x_q8_ds, lo_out, inject_out, tokens, merged_inject, split_partial,
                split_done, stream);
        }
    } else if (evict_first) {
        launch_hc_down_inject_silu_q8_split_impl<false, seppia::kernels::l2::Evict::first>(
            w, xn, nullptr, nullptr, lo_out, inject_out, tokens, merged_inject, split_partial,
            split_done, stream);
    } else {
        launch_hc_down_inject_silu_q8_split_impl<false, seppia::kernels::l2::Evict::none>(
            w, xn, nullptr, nullptr, lo_out, inject_out, tokens, merged_inject, split_partial,
            split_done, stream);
    }
    return true;
}

bool hc_up_pre_mix_int8(const weights::Dense& w_up, const __nv_bfloat16* lo,
                        const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens, int hidden,
                        int hc_count, bool evict_first, cudaStream_t stream, uint16_t* taps,
                        int num_taps, int tap_slot, int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0 || tokens > 8 || hc_count != 4 || hidden <= 0 || (hidden & 31) != 0) {
        return false;
    }
    if (w_up.format != weights::DenseFormat::int8 || w_up.row_map != nullptr ||
        w_up.data == nullptr || w_up.scales == nullptr || w_up.cols != 256 ||
        w_up.rows != hc_count * hidden) {
        return false;
    }
    if (!is_aligned_16(w_up.data) || !is_aligned_16(lo) || !is_aligned_16(xn)) return false;
    const bool write_tap =
        (taps != nullptr) && (num_taps > 0) && (tap_slot >= 0) && (tap_slot < num_taps);
    const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
    auto* tap_ptr = write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr;
    auto* q8_ds2 = emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr;
    if (evict_first) {
        launch_hc_up_pre_mix_int8_evict<seppia::kernels::l2::Evict::first>(
            w_up, lo, xn, mixed, tokens, hidden, tap_ptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, q8_ds2, stream);
    } else {
        launch_hc_up_pre_mix_int8_evict<seppia::kernels::l2::Evict::none>(
            w_up, lo, xn, mixed, tokens, hidden, tap_ptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, q8_ds2, stream);
    }
    return true;
}

bool hc_up_pre_mix_q8_split(const weights::Dense& w_up, const __nv_bfloat16* lo,
                            const __nv_bfloat16* xn, __nv_bfloat16* mixed, int tokens, int hidden,
                            int hc_count, bool evict_first, cudaStream_t stream, uint16_t* taps,
                            int num_taps, int tap_slot, int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0 || tokens > 8 || hc_count != 4 || hidden <= 0 || (hidden & 31) != 0) {
        return false;
    }
    if (w_up.format != weights::DenseFormat::q8_0 || w_up.row_map != nullptr ||
        w_up.data == nullptr || w_up.scales == nullptr || w_up.cols != 256 ||
        w_up.rows != hc_count * hidden) {
        return false;
    }
    if (!is_aligned_16(w_up.data) || !is_aligned_4(w_up.scales) || !is_aligned_16(lo) ||
        !is_aligned_16(xn)) {
        return false;
    }
    const bool write_tap =
        (taps != nullptr) && (num_taps > 0) && (tap_slot >= 0) && (tap_slot < num_taps);
    const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
    auto* tap_ptr = write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr;
    auto* q8_ds2 = emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr;
    if (evict_first) {
        launch_hc_up_pre_mix_q8_split_evict<seppia::kernels::l2::Evict::first>(
            w_up, lo, xn, mixed, tokens, hidden, tap_ptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, q8_ds2, stream);
    } else {
        launch_hc_up_pre_mix_q8_split_evict<seppia::kernels::l2::Evict::none>(
            w_up, lo, xn, mixed, tokens, hidden, tap_ptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, q8_ds2, stream);
    }
    return true;
}

bool hc_pre_mix(const __nv_bfloat16* xn, const __nv_bfloat16* gate, __nv_bfloat16* mixed,
                int tokens, int hidden, int hc_count, cudaStream_t stream,
                uint16_t* taps, int num_taps, int tap_slot,
                int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0 || hidden <= 0) return false;
    const bool write_tap = (taps != nullptr) && (num_taps > 0) && (tap_slot >= 0) &&
                           (tap_slot < num_taps);
    const bool tap_aligned = !write_tap || is_aligned_16(taps);
    if (tokens <= 16 && (hidden & 63) == 0) {
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
        const dim3 grid(static_cast<unsigned>(hidden >> 6), static_cast<unsigned>(tokens));
        hc_pre_mix_wide_kernel<<<grid, 64, 0, stream>>>(
            xn, gate, mixed, hidden, hc_count,
            write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
        CUDA_CHECK(cudaGetLastError());
        return emit_q8;
    }
    if ((hidden & 7) == 0 && is_aligned_16(xn) && is_aligned_16(gate) && is_aligned_16(mixed) &&
        tap_aligned) {
        const int n_vec = hidden >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * n_vec;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        const bool emit_q8 = (q8_qs != nullptr) && (q8_ds != nullptr) && ((hidden & 255) == 0);
        hc_pre_mix_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(xn), reinterpret_cast<const Bf16x8*>(gate),
            reinterpret_cast<Bf16x8*>(mixed), tokens, n_vec, hc_count,
            write_tap ? reinterpret_cast<Bf16x8*>(taps) : nullptr, num_taps, tap_slot,
            emit_q8 ? q8_qs : nullptr, emit_q8 ? reinterpret_cast<float2*>(q8_ds) : nullptr);
        CUDA_CHECK(cudaGetLastError());
        return emit_q8;
    }
    const std::size_t total = static_cast<std::size_t>(tokens) * hidden;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    hc_pre_mix_kernel<<<grid, k_threads, 0, stream>>>(
        xn, gate, mixed, tokens, hidden, hc_count,
        write_tap ? reinterpret_cast<__nv_bfloat16*>(taps) : nullptr, num_taps, tap_slot);
    CUDA_CHECK(cudaGetLastError());
    return false;
}

bool hc_post_combine(__nv_bfloat16* hc_state, const float* block_f32,
                     const __nv_bfloat16* block_bf16, const __nv_bfloat16* shared_out,
                     const __nv_bfloat16* shared_gate_logit, const float* inject_w,
                     const float* next_norm_w, __nv_bfloat16* hc_norm_out, int tokens, int hidden,
                     int hc_count, float eps, cudaStream_t stream,
                     int32_t* q8_qs, float* q8_ds) {
    if (tokens <= 0) return false;
    const bool has_shared = (shared_out != nullptr);
    const bool block_is_f32 = (block_f32 != nullptr);
    const bool with_norm = (next_norm_w != nullptr && hc_norm_out != nullptr);
    SEPPIA_CHECK(block_is_f32 || block_bf16 != nullptr,
                 "qwen4::hc_post_combine: missing block output");
    SEPPIA_CHECK(!has_shared || shared_gate_logit != nullptr,
                 "qwen4::hc_post_combine: missing shared_gate_logit");

    if (has_shared) {
        if (block_is_f32) {
            if (with_norm) {
                return launch_hc_post_combine<true, true, true>(
                    hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                    next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
            }
            return launch_hc_post_combine<true, true, false>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
        }
        if (with_norm) {
            return launch_hc_post_combine<true, false, true>(
                hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
                next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
        }
        return launch_hc_post_combine<true, false, false>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
            next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
    }
    SEPPIA_CHECK(!block_is_f32, "qwen4::hc_post_combine: unexpected f32 block without shared");
    if (with_norm) {
        return launch_hc_post_combine<false, false, true>(
            hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
            next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
    }
    return launch_hc_post_combine<false, false, false>(
        hc_state, block_f32, block_bf16, shared_out, shared_gate_logit, inject_w,
        next_norm_w, hc_norm_out, tokens, hidden, hc_count, eps, stream, q8_qs, q8_ds);
}

void add_gated_shared_bf16(const float* moe_f32, const __nv_bfloat16* moe_bf16,
                           const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_gate_logit,
                           __nv_bfloat16* out_bf16, int tokens, int hidden, cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0) return;
    const bool is_f32 = (moe_f32 != nullptr);
    SEPPIA_CHECK((is_f32 || moe_bf16 != nullptr) && shared_out != nullptr &&
                     shared_gate_logit != nullptr && out_bf16 != nullptr,
                 "qwen4::add_gated_shared_bf16: null pointer");
    const bool aligned = (hidden & 7) == 0 && is_aligned_16(shared_out) && is_aligned_16(out_bf16) &&
                         (is_f32 ? is_aligned_16(moe_f32) : is_aligned_16(moe_bf16));
    if (aligned) {
        const int n_vec = hidden >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(n_vec);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        if (is_f32) {
            add_gated_shared_vec8_kernel<true><<<grid, k_threads, 0, stream>>>(
                reinterpret_cast<const float4*>(moe_f32), nullptr,
                reinterpret_cast<const Bf16x8*>(shared_out), shared_gate_logit,
                reinterpret_cast<Bf16x8*>(out_bf16), tokens, n_vec);
        } else {
            add_gated_shared_vec8_kernel<false><<<grid, k_threads, 0, stream>>>(
                nullptr, reinterpret_cast<const Bf16x8*>(moe_bf16),
                reinterpret_cast<const Bf16x8*>(shared_out), shared_gate_logit,
                reinterpret_cast<Bf16x8*>(out_bf16), tokens, n_vec);
        }
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        if (is_f32) {
            add_gated_shared_scalar_kernel<true><<<grid, k_threads, 0, stream>>>(
                moe_f32, nullptr, shared_out, shared_gate_logit, out_bf16, tokens, hidden);
        } else {
            add_gated_shared_scalar_kernel<false><<<grid, k_threads, 0, stream>>>(
                nullptr, moe_bf16, shared_out, shared_gate_logit, out_bf16, tokens, hidden);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void swiglu_split_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                       std::size_t count, cudaStream_t stream) {
    if (count == 0) return;
    if ((count & 7u) == 0u && is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out)) {
        const std::size_t n_vec = count >> 3;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(n_vec, std::size_t{k_threads}));
        swiglu_split_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(gate), reinterpret_cast<const Bf16x8*>(up),
            reinterpret_cast<Bf16x8*>(out), n_vec);
    } else {
        const unsigned grid = static_cast<unsigned>(math::ceil_div(count, std::size_t{k_threads}));
        swiglu_split_scalar_kernel<<<grid, k_threads, 0, stream>>>(gate, up, out, count);
    }
    CUDA_CHECK(cudaGetLastError());
}

void q_extract_rmsnorm(const __nv_bfloat16* qg, const float* q_norm_w, __nv_bfloat16* q_out,
                       int tokens, int q_heads, int head_dim, float eps, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * q_heads);
    q_extract_rmsnorm_kernel<<<grid, k_threads, 0, stream>>>(qg, q_norm_w, q_out, head_dim, eps);
    CUDA_CHECK(cudaGetLastError());
}

void split_cols_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_a, __nv_bfloat16* dst_b,
                     int tokens, int cols_a, int cols_b, cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((cols_a & 7) == 0 && (cols_b & 7) == 0 && is_aligned_16(src) && is_aligned_16(dst_a) &&
        is_aligned_16(dst_b)) {
        const int vec_a = cols_a >> 3;
        const int vec_b = cols_b >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * (vec_a + vec_b);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_cols_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(src), reinterpret_cast<Bf16x8*>(dst_a),
            reinterpret_cast<Bf16x8*>(dst_b), tokens, vec_a, vec_b);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * (cols_a + cols_b);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_cols_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, dst_a, dst_b, tokens, cols_a,
                                                               cols_b);
    }
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst_q, __nv_bfloat16* dst_k,
                    __nv_bfloat16* dst_v, int tokens, int cols_q, int cols_k, int cols_v,
                    cudaStream_t stream) {
    if (tokens <= 0) return;
    if ((cols_q & 7) == 0 && (cols_k & 7) == 0 && (cols_v & 7) == 0 && is_aligned_16(src) &&
        is_aligned_16(dst_q) && is_aligned_16(dst_k) && is_aligned_16(dst_v)) {
        const int vec_q = cols_q >> 3;
        const int vec_k = cols_k >> 3;
        const int vec_v = cols_v >> 3;
        const std::size_t total = static_cast<std::size_t>(tokens) * (vec_q + vec_k + vec_v);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_qkv_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(src), reinterpret_cast<Bf16x8*>(dst_q),
            reinterpret_cast<Bf16x8*>(dst_k), reinterpret_cast<Bf16x8*>(dst_v), tokens, vec_q,
            vec_k, vec_v);
    } else {
        const std::size_t total = static_cast<std::size_t>(tokens) * (cols_q + cols_k + cols_v);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        split_qkv_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, dst_q, dst_k, dst_v, tokens,
                                                              cols_q, cols_k, cols_v);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ple_gate_value(const __nv_bfloat16* key_normed, const __nv_bfloat16* query_normed,
                    const __nv_bfloat16* value, __nv_bfloat16* gated_out, int tokens, int hc_count,
                    int hidden, cudaStream_t stream) {
    if (tokens <= 0) return;
    const unsigned grid = static_cast<unsigned>(tokens * hc_count);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hidden));
    ple_gate_value_kernel<<<grid, k_threads, 0, stream>>>(
        key_normed, query_normed, value, gated_out, hc_count, hidden, inv_sqrt_h);
    CUDA_CHECK(cudaGetLastError());
}

void ple_dilated_conv1d_silu_add(const __nv_bfloat16* x_norm, const __nv_bfloat16* gated_val,
                                 const float* conv_w, const float* state_in, float* state_out,
                                 __nv_bfloat16* hc_state, int tokens, int channels, int conv_k,
                                 int dilation, cudaStream_t stream, float* state_snapshots,
                                 int commit_tokens) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(conv_k == 4 && dilation == 3,
                 "qwen4: ple_dilated_conv1d_silu_add requires conv_k=4, dilation=3");
    const unsigned grid = static_cast<unsigned>(math::ceil_div(channels, k_threads));
    ple_dilated_conv_k4d3_kernel<<<grid, k_threads, 0, stream>>>(
        x_norm, gated_val, conv_w, state_in, state_out, hc_state, tokens, channels, state_snapshots,
        commit_tokens);
    CUDA_CHECK(cudaGetLastError());
}

void dequant_ple_scalar(const void* src, weights::Storage storage, float scale, int elems,
                        __nv_bfloat16* dst, cudaStream_t stream) {
    if (elems <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(elems, k_threads));
    if (storage == weights::Storage::fp8_e4m3) {
        dequant_ple_fp8_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(src), scale, elems, dst);
    } else if (storage == weights::Storage::f16) {
        dequant_ple_f16_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const __half*>(src), elems, dst);
    } else if (storage == weights::Storage::f32) {
        dequant_ple_f32_kernel<<<grid, k_threads, 0, stream>>>(
            static_cast<const float*>(src), elems, dst);
    } else {
        SEPPIA_CHECK(false, "qwen4: unsupported scalar PLE storage");
    }
    CUDA_CHECK(cudaGetLastError());
}

void select_row_bf16(const __nv_bfloat16* src, int row_idx, int cols, __nv_bfloat16* dst,
                     cudaStream_t stream) {
    if (cols <= 0) return;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(cols, k_threads));
    select_row_bf16_kernel<<<grid, k_threads, 0, stream>>>(src, row_idx, cols, dst);
    CUDA_CHECK(cudaGetLastError());
}

void copy_f32_device(const float* src, float* dst, std::size_t elems, cudaStream_t stream) {
    if (elems == 0) return;
    if ((elems & 3u) == 0u && is_aligned_16(src) && is_aligned_16(dst)) {
        const std::size_t elems4 = elems >> 2;
        const unsigned grid = static_cast<unsigned>(math::ceil_div(elems4, std::size_t{k_threads}));
        copy_f32_device_vec4_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), elems4);
    } else {
        const unsigned grid = static_cast<unsigned>(math::ceil_div(elems, std::size_t{k_threads}));
        copy_f32_device_kernel<<<grid, k_threads, 0, stream>>>(src, dst, elems);
    }
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
imrope_neox_bf16_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                        const int32_t* __restrict__ mrope_thw, int q_heads, int total_heads,
                        int head_dim, int half_dim, float neg_2_log_theta_over_d) {
    const int token = static_cast<int>(blockIdx.x);
    const int idx = static_cast<int>(blockIdx.y) * k_threads + static_cast<int>(threadIdx.x);
    if (idx >= total_heads * half_dim) return;

    const int head = idx / half_dim;
    const int pair = idx - head * half_dim;
    const int32_t pos = mrope_thw[static_cast<std::size_t>(token) * 3 + (pair % 3)];

    float s = 0.0f;
    float c = 0.0f;
    rope_sincos_cody_waite(pair, pos, neg_2_log_theta_over_d, s, c);

    __nv_bfloat16* vec =
        (head < q_heads)
            ? (q + (static_cast<std::size_t>(token) * q_heads + head) * head_dim)
            : (k + (static_cast<std::size_t>(token) * (total_heads - q_heads) + (head - q_heads)) *
                       head_dim);
    const float x0 = __bfloat162float(vec[pair]);
    const float x1 = __bfloat162float(vec[pair + half_dim]);
    vec[pair] = __float2bfloat16_rn(fmaf(x0, c, -x1 * s));
    vec[pair + half_dim] = __float2bfloat16_rn(fmaf(x0, s, x1 * c));
}

void apply_imrope_neox_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const int32_t* mrope_thw,
                            int tokens, int q_heads, int kv_heads, int head_dim, int rotary_dim,
                            float rope_theta, cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(q != nullptr && mrope_thw != nullptr && q_heads > 0 && head_dim > 0 &&
                     rotary_dim > 0 && rotary_dim <= head_dim && (rotary_dim % 2) == 0 &&
                     rope_theta > 1.0f,
                 "qwen4::apply_imrope_neox_bf16: invalid arguments");
    const int active_kv = k != nullptr ? kv_heads : 0;
    const int half_dim = rotary_dim / 2;
    const int total_heads = q_heads + active_kv;
    const float neg_2_log_theta_over_d = static_cast<float>(
        -2.0 * std::log(static_cast<double>(rope_theta)) / static_cast<double>(rotary_dim));
    const unsigned blocks_y = static_cast<unsigned>(
        math::ceil_div(static_cast<std::size_t>(total_heads) * half_dim, std::size_t{k_threads}));
    const dim3 grid(static_cast<unsigned>(tokens), blocks_y);
    imrope_neox_bf16_kernel<<<grid, k_threads, 0, stream>>>(
        q, k, mrope_thw, q_heads, total_heads, head_dim, half_dim, neg_2_log_theta_over_d);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
mtp_concat_eh_vec8_kernel(const Bf16x8* __restrict__ e_norm, const Bf16x8* __restrict__ h_norm,
                          Bf16x8* __restrict__ out, int total_rows, int n_vec, int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total = static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(n_vec);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(n_vec));
    const int v = static_cast<int>(idx % static_cast<std::size_t>(n_vec));
    const int t = row / hc_count;
    const std::size_t out_row = static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * n_vec);
    out[out_row + static_cast<std::size_t>(v)] =
        e_norm[static_cast<std::size_t>(t) * static_cast<std::size_t>(n_vec) +
               static_cast<std::size_t>(v)];
    out[out_row + static_cast<std::size_t>(n_vec + v)] = h_norm[idx];
}

__global__ void __launch_bounds__(k_threads)
mtp_concat_eh_kernel(const __nv_bfloat16* __restrict__ e_norm,
                     const __nv_bfloat16* __restrict__ h_norm, __nv_bfloat16* __restrict__ out,
                     int total_rows, int hidden, int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx % static_cast<std::size_t>(hidden));
    const int t = row / hc_count;
    const std::size_t out_row =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * hidden);
    out[out_row + static_cast<std::size_t>(d)] =
        e_norm[static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) +
               static_cast<std::size_t>(d)];
    out[out_row + static_cast<std::size_t>(hidden + d)] = h_norm[idx];
}

void mtp_concat_eh_bf16(const __nv_bfloat16* e_norm, const __nv_bfloat16* h_norm,
                        __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                        cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || hc_count <= 0) return;
    SEPPIA_CHECK(e_norm != nullptr && h_norm != nullptr && out != nullptr,
                 "qwen4::mtp_concat_eh_bf16: null pointer");
    const int total_rows = tokens * hc_count;
    if ((hidden & 7) == 0 && is_aligned_16(e_norm) && is_aligned_16(h_norm) &&
        is_aligned_16(out)) {
        const int n_vec = hidden >> 3;
        const std::size_t total =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(n_vec);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        mtp_concat_eh_vec8_kernel<<<grid, k_threads, 0, stream>>>(
            reinterpret_cast<const Bf16x8*>(e_norm), reinterpret_cast<const Bf16x8*>(h_norm),
            reinterpret_cast<Bf16x8*>(out), total_rows, n_vec, hc_count);
    } else {
        const std::size_t total =
            static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
        const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
        mtp_concat_eh_kernel<<<grid, k_threads, 0, stream>>>(e_norm, h_norm, out, total_rows,
                                                             hidden, hc_count);
    }
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_threads)
mtp_add_broadcast_kernel(const __nv_bfloat16* __restrict__ h_proj,
                         const __nv_bfloat16* __restrict__ e_proj,
                         __nv_bfloat16* __restrict__ out, int total_rows, int hidden,
                         int hc_count) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    if (idx >= total) return;
    const int row = static_cast<int>(idx / static_cast<std::size_t>(hidden));
    const int d = static_cast<int>(idx % static_cast<std::size_t>(hidden));
    const int t = row / hc_count;
    const float sum = __bfloat162float(h_proj[idx]) +
                      __bfloat162float(e_proj[static_cast<std::size_t>(t) *
                                                  static_cast<std::size_t>(hidden) +
                                              static_cast<std::size_t>(d)]);
    out[idx] = __float2bfloat16_rn(sum);
}

void mtp_add_broadcast_bf16(const __nv_bfloat16* h_proj, const __nv_bfloat16* e_proj,
                            __nv_bfloat16* out, int tokens, int hidden, int hc_count,
                            cudaStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || hc_count <= 0) return;
    SEPPIA_CHECK(h_proj != nullptr && e_proj != nullptr && out != nullptr,
                 "qwen4::mtp_add_broadcast_bf16: null pointer");
    const int total_rows = tokens * hc_count;
    const std::size_t total =
        static_cast<std::size_t>(total_rows) * static_cast<std::size_t>(hidden);
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, std::size_t{k_threads}));
    mtp_add_broadcast_kernel<<<grid, k_threads, 0, stream>>>(h_proj, e_proj, out, total_rows,
                                                             hidden, hc_count);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_qkv_prep_bf16(const __nv_bfloat16* qg, int qg_row_stride, const __nv_bfloat16* k_src,
                       int k_row_stride, const __nv_bfloat16* v_src, int v_row_stride,
                       const float* q_norm_w, const float* k_norm_w, __nv_bfloat16* q_out,
                       __nv_bfloat16* k_out, __nv_bfloat16* v_out, int tokens, int q_heads,
                       int kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool apply_rope,
                       cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(qg != nullptr && k_src != nullptr && q_out != nullptr && k_out != nullptr,
                 "qwen4::qsa_qkv_prep_bf16: null pointer");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_qkv_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!apply_rope || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_qkv_prep_bf16: invalid rope_theta");
    const bool copy_v = (v_out != nullptr && v_src != nullptr && v_out != v_src);
    const int total_slots = q_heads + kv_heads + (copy_v ? kv_heads : 0);
    const float neg_2_log_theta_over_d =
        (apply_rope && rotary_dim > 0)
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                 static_cast<double>(rotary_dim))
            : 0.0f;
    const unsigned grid = static_cast<unsigned>(tokens * total_slots);
    qsa_qkv_prep_bf16_kernel<<<grid, k_threads, 0, stream>>>(
        qg, qg_row_stride, k_src, k_row_stride, v_src, v_row_stride, q_norm_w, k_norm_w, q_out,
        k_out, v_out, q_heads, kv_heads, total_slots, head_dim, rotary_dim, eps,
        neg_2_log_theta_over_d, pos0, pos_dev, apply_rope);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_idx_prep_bf16(const __nv_bfloat16* qk_src, int src_row_stride, const float* q_norm_w,
                       __nv_bfloat16* q_out, __nv_bfloat16* k_out, int tokens, int idx_q_heads,
                       int idx_kv_heads, int head_dim, int rotary_dim, float eps, float rope_theta,
                       int64_t pos0, const int64_t* pos_dev, bool prepare_q, bool copy_k,
                       cudaStream_t stream) {
    if (tokens <= 0) return;
    const int q_slots = prepare_q ? idx_q_heads : 0;
    const int k_slots = copy_k ? idx_kv_heads : 0;
    const int total_slots = q_slots + k_slots;
    if (total_slots <= 0) return;
    SEPPIA_CHECK(qk_src != nullptr && (!prepare_q || q_out != nullptr) &&
                     (!copy_k || k_out != nullptr),
                 "qwen4::qsa_idx_prep_bf16: null pointer");
    SEPPIA_CHECK(head_dim > 0 && head_dim <= k_idx_threads && rotary_dim >= 0 &&
                     rotary_dim <= head_dim && (rotary_dim % 2) == 0,
                 "qwen4::qsa_idx_prep_bf16: invalid head_dim or rotary_dim");
    SEPPIA_CHECK(!prepare_q || rotary_dim == 0 || rope_theta > 1.0f,
                 "qwen4::qsa_idx_prep_bf16: invalid rope_theta");
    const float neg_2_log_theta_over_d =
        (prepare_q && rotary_dim > 0)
            ? static_cast<float>(-2.0 * std::log(static_cast<double>(rope_theta)) /
                                 static_cast<double>(rotary_dim))
            : 0.0f;
    const unsigned grid = static_cast<unsigned>(tokens * total_slots);
    qsa_idx_prep_bf16_kernel<<<grid, k_idx_threads, 0, stream>>>(
        qk_src, src_row_stride, q_norm_w, q_out, k_out, idx_q_heads, idx_kv_heads, q_slots,
        total_slots, head_dim, rotary_dim, eps, neg_2_log_theta_over_d, pos0, pos_dev);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_conv1d_silu_strided(const __nv_bfloat16* x, int x_row_stride, const float* weight,
                             const float* state_in, float* state_out, __nv_bfloat16* out,
                             int tokens, int channels, int conv_k, cudaStream_t stream,
                             float* state_snapshots, int commit_tokens) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && weight != nullptr && channels > 0 && x_row_stride >= channels &&
                     conv_k >= 2 && conv_k <= 4 && commit_tokens <= tokens,
                 "qwen4::gdn_conv1d_silu_strided: invalid arguments");
    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    switch (conv_k) {
        case 2:
            launch_gdn_conv1d_strided_k<2>(x, x_row_stride, weight, state_in, state_out, out,
                                           tokens, channels, stream, state_snapshots, eff_commit);
            break;
        case 3:
            launch_gdn_conv1d_strided_k<3>(x, x_row_stride, weight, state_in, state_out, out,
                                           tokens, channels, stream, state_snapshots, eff_commit);
            break;
        case 4:
            launch_gdn_conv1d_strided_k<4>(x, x_row_stride, weight, state_in, state_out, out,
                                           tokens, channels, stream, state_snapshots, eff_commit);
            break;
    }
}

void gdn_compute_gates_strided(const __nv_bfloat16* ba, int ba_row_stride, const float* a_log,
                               const float* dt_bias, int tokens, int v_heads, float* g_out,
                               float* beta_out, cudaStream_t stream, bool a_is_neg_exp) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(ba != nullptr && a_log != nullptr && dt_bias != nullptr && g_out != nullptr &&
                     beta_out != nullptr && v_heads > 0 && ba_row_stride >= 2 * v_heads,
                 "qwen4::gdn_compute_gates_strided: invalid arguments");
    const int total = tokens * v_heads;
    const unsigned grid = static_cast<unsigned>(math::ceil_div(total, k_threads));
    gdn_compute_gates_strided_kernel<<<grid, k_threads, 0, stream>>>(
        ba, ba_row_stride, a_log, dt_bias, total, v_heads, a_is_neg_exp, g_out, beta_out);
    CUDA_CHECK(cudaGetLastError());
}

void gdn_rms_norm_gated_sigmoid_strided(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                        int z_row_stride, const float* weight, int tokens,
                                        int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                        cudaStream_t stream) {
    if (tokens <= 0) return;
    SEPPIA_CHECK(x != nullptr && z != nullptr && weight != nullptr && out != nullptr &&
                     v_heads > 0 && head_dim > 0 && z_row_stride >= v_heads * head_dim,
                 "qwen4::gdn_rms_norm_gated_sigmoid_strided: invalid arguments");
    const int rows = tokens * v_heads;
    const int blocks = math::ceil_div(rows, k_gdn_norm_warps);
    const bool aligned_8 = ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                           ((z_row_stride & 3) == 0) && is_aligned_16(weight);
    if (head_dim == 128 && aligned_8) {
        gdn_rms_norm_gated_sigmoid_128_strided_kernel<false><<<blocks, k_threads, 0, stream>>>(
            x, z, z_row_stride, weight, rows, v_heads, eps, out, nullptr, nullptr);
    } else {
        gdn_rms_norm_gated_sigmoid_generic_strided_kernel<<<blocks, k_threads, 0, stream>>>(
            x, z, z_row_stride, weight, rows, v_heads, head_dim, eps, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool gdn_rms_norm_gated_sigmoid_strided_q8(const __nv_bfloat16* x, const __nv_bfloat16* z,
                                           int z_row_stride, const float* weight, int tokens,
                                           int v_heads, int head_dim, float eps, __nv_bfloat16* out,
                                           int32_t* q8_qs, float* q8_ds, cudaStream_t stream) {
    if (tokens <= 0) return false;
    SEPPIA_CHECK(x != nullptr && z != nullptr && weight != nullptr && out != nullptr &&
                     v_heads > 0 && head_dim > 0 && z_row_stride >= v_heads * head_dim,
                 "qwen4::gdn_rms_norm_gated_sigmoid_strided_q8: invalid arguments");
    const int rows = tokens * v_heads;
    const bool aligned_8 = ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(z) & 7u) == 0u) &&
                           ((reinterpret_cast<std::uintptr_t>(out) & 7u) == 0u) &&
                           ((z_row_stride & 3) == 0) && is_aligned_16(weight);
    if (head_dim == 128 && aligned_8 && q8_qs != nullptr && q8_ds != nullptr) {
        const int blocks = math::ceil_div(rows, k_gdn_norm_warps);
        gdn_rms_norm_gated_sigmoid_128_strided_kernel<true><<<blocks, k_threads, 0, stream>>>(
            x, z, z_row_stride, weight, rows, v_heads, eps, out, q8_qs,
            reinterpret_cast<float2*>(q8_ds));
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    gdn_rms_norm_gated_sigmoid_strided(x, z, z_row_stride, weight, tokens, v_heads, head_dim, eps,
                                       out, stream);
    return false;
}

void scale_bf16_unpad(const __nv_bfloat16* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                      const float* row_scales, const float* col_scales, int rows, int cols,
                      cudaStream_t stream) {
    launch_scale_unpad(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols,
                       "qwen4::scale_bf16_unpad: invalid arguments", stream);
}

void scale_i32_to_bf16_unpad(const int32_t* src, int src_ld, __nv_bfloat16* dst, int dst_ld,
                             const float* row_scales, const float* col_scales, int rows, int cols,
                             cudaStream_t stream) {
    launch_scale_unpad(src, src_ld, dst, dst_ld, row_scales, col_scales, rows, cols,
                       "qwen4::scale_i32_to_bf16_unpad: invalid arguments", stream);
}

}  // namespace seppia::models::qwen4::kernels_q4
