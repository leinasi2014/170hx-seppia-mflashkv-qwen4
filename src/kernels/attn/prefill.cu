#include "kernels/attn/common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <climits>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_dch = k_d / 8;
constexpr int k_bk = k_prefill_key_tile;
constexpr int k_pf_nt = 128;
constexpr int k_pf_nw = k_pf_nt / 32;
constexpr int k_pf_br = k_pf_nw * 16;
constexpr float k_p_log2_bias = 15.0f;
constexpr int k_bias_w = k_bk + 8;
constexpr int k_bias_ch = k_bias_w / 8;
constexpr int k_rp_cols = 96;
constexpr int k_rp_stride = 24;
constexpr int k_rp_vecs = k_rp_cols / 4;

struct PrefillSmem {
    uint16_t k[k_bk * k_d];
    uint16_t v[k_bk * k_d];
    uint16_t bias[k_pf_nw][16][k_bias_w];
    uint16_t rp[k_rp_cols][k_rp_stride];
    int kpos[2][k_bk];
    int4 bounds[k_prefill_max_tiles];
    int list[k_prefill_max_tiles];
    int nlist;
};

static_assert(sizeof(PrefillSmem) <= 49152);
static_assert(k_pf_br == 64);
static_assert((k_gqa * 1024) % k_pf_br == 0);

__device__ __forceinline__ int bias_window(int qpos, int kmax) {
    return min(max((qpos - kmax) & ~7, 0), k_rel_extent - k_bias_w);
}

__device__ __forceinline__ int rp_window(int qmin, int kmax) {
    return min(max((qmin - kmax) & ~3, 0), k_rel_extent - k_rp_cols);
}

__device__ __forceinline__ uint32_t bf16x2_to_half2(uint32_t u) {
    return pack_f16x2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
}

__device__ __forceinline__ void issue_kv_bf16(uint16_t* dst, const void* src_base, int kv_len,
                                              int g, int j0, int tid) {
    const auto* ptr = static_cast<const uint16_t*>(src_base);
#pragma unroll
    for (int u = 0; u < (k_bk * k_dch) / k_pf_nt; ++u) {
        const int id = tid + u * k_pf_nt;
        const int row = id >> 4;
        const int c = id & 15;
        const int j = j0 + row;
        const int bytes = (j < kv_len) ? 16 : 0;
        const uint16_t* src =
            ptr + static_cast<std::size_t>(min(j, kv_len - 1)) * k_conv_c + g * k_d + c * 8;
        cp_async16(dst + swizzle_chunk<k_dch>(row, c), src, bytes);
    }
}

__device__ __forceinline__ void convert_v_smem_f16(uint16_t* vs, int tid) {
#pragma unroll
    for (int u = 0; u < (k_bk * k_dch) / k_pf_nt; ++u) {
        const int id = tid + u * k_pf_nt;
        const int row = id >> 4;
        const int c = id & 15;
        auto* p = reinterpret_cast<uint4*>(vs + swizzle_chunk<k_dch>(row, c));
        const uint4 raw = *p;
        *p = make_uint4(bf16x2_to_half2(raw.x), bf16x2_to_half2(raw.y),
                        bf16x2_to_half2(raw.z), bf16x2_to_half2(raw.w));
    }
}

template <bool ToF16>
__device__ __forceinline__ void load_kv_fp8_to_smem(uint16_t* dst, const void* src_base, int kv_len,
                                                    int g, int j0, int tid) {
    const auto* ptr = static_cast<const uint8_t*>(src_base);
    auto cvt = [](uint32_t pair) -> uint32_t {
        if constexpr (ToF16) return fp8x::e4m3x2_to_f16x2(pair);
        else return fp8x::e4m3x2_to_bf16x2(pair);
    };
#pragma unroll
    for (int u = 0; u < (k_bk * (k_d / 16)) / k_pf_nt; ++u) {
        const int id = tid + u * k_pf_nt;
        const int row = id >> 3;
        const int c = id & 7;
        const int j = j0 + row;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (j < kv_len) {
            raw = __ldg(reinterpret_cast<const uint4*>(
                ptr + static_cast<std::size_t>(j) * k_conv_c + g * k_d + c * 16));
        }
        *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_dch>(row, 2 * c)) = make_uint4(
            cvt(raw.x & 0xFFFFu), cvt(raw.x >> 16), cvt(raw.y & 0xFFFFu), cvt(raw.y >> 16));
        *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_dch>(row, 2 * c + 1)) = make_uint4(
            cvt(raw.z & 0xFFFFu), cvt(raw.z >> 16), cvt(raw.w & 0xFFFFu), cvt(raw.w >> 16));
    }
}

__device__ __forceinline__ void stage_rp_tile(PrefillSmem& s, const float* rp_ptr, int d_cta,
                                              int tid) {
    // Stride 24 uint16s = 12 banks -> conflict-free MMA B-fragment reads across all 8 gid rows.
#pragma unroll
    for (int u = 0; u < (k_rel_dim * k_rp_vecs) / k_pf_nt; ++u) {
        const int idx = tid + u * k_pf_nt;
        const int j = idx / k_rp_vecs;
        const int c4 = (idx - j * k_rp_vecs) * 4;
        const float4 v = __ldg(reinterpret_cast<const float4*>(rp_ptr + j * k_rel_extent + d_cta + c4));
        s.rp[c4 + 0][j] = f32_to_bf16_bits(v.x);
        s.rp[c4 + 1][j] = f32_to_bf16_bits(v.y);
        s.rp[c4 + 2][j] = f32_to_bf16_bits(v.z);
        s.rp[c4 + 3][j] = f32_to_bf16_bits(v.w);
    }
}

template <bool Fp8, bool Explicit, bool FusedRel>
__global__ void __launch_bounds__(k_pf_nt, 2) prefill_attn_kernel(const Prefill p) {
    extern __shared__ __align__(128) unsigned char smem_raw[];
    auto& s = *reinterpret_cast<PrefillSmem*>(smem_raw);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int g = blockIdx.y;
    const int rows = k_gqa * p.tokens;
    const int r0 = (gridDim.x - 1 - blockIdx.x) * k_pf_br;

    {
        const auto* q_ptr = static_cast<const uint16_t*>(p.q);
#pragma unroll
        for (int u = 0; u < (k_pf_br * k_dch) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int r = id >> 4;
            const int c = id & 15;
            const int row_idx = min(r0 + r, rows - 1);
            const int t = row_idx / k_gqa;
            const int h = g * k_gqa + (row_idx % k_gqa);
            cp_async16(&s.k[swizzle_chunk<k_dch>(r, c)],
                       q_ptr + (static_cast<std::size_t>(t) * k_hq + h) * k_d + c * 8);
        }
        cp_async_commit();
    }

    int qpos[2];
    const uint16_t* relp[2];
    uint32_t rf[4] = {0u, 0u, 0u, 0u};
    const auto* rel_ptr = static_cast<const uint16_t*>(p.rel);
    const float* rp_ptr = p.rel_proj;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row_idx = min(r0 + warp * 16 + gid + r * 8, rows - 1);
        const int t = row_idx / k_gqa;
        const int h = g * k_gqa + (row_idx % k_gqa);
        qpos[r] = p.pos0 + t;
        if constexpr (FusedRel) {
            relp[r] = rel_ptr + (static_cast<std::size_t>(t) * k_hq + h) * k_rel_dim;
        } else {
            relp[r] = rel_ptr + (static_cast<std::size_t>(t) * k_hq + h) * k_rel_extent;
        }
    }
    if constexpr (FusedRel) {
        rf[0] = __ldg(reinterpret_cast<const uint32_t*>(relp[0] + 2 * t4));
        rf[1] = __ldg(reinterpret_cast<const uint32_t*>(relp[1] + 2 * t4));
        rf[2] = __ldg(reinterpret_cast<const uint32_t*>(relp[0] + 2 * t4 + 8));
        rf[3] = __ldg(reinterpret_cast<const uint32_t*>(relp[1] + 2 * t4 + 8));
    }

    const int qmin = p.pos0 + r0 / k_gqa;
    const int qmax = p.pos0 + min(r0 + k_pf_br - 1, rows - 1) / k_gqa;
    const int qwmin = p.pos0 + min(r0 + warp * 16, rows - 1) / k_gqa;

    int first = 0;
    int ntiles = 0;
    if constexpr (Explicit) {
        const auto* bounds = static_cast<const int4*>(p.bounds);
        const int total = (p.kv_len + k_bk - 1) / k_bk;
        if (tid < total) s.bounds[tid] = bounds[tid];
        __syncthreads();
        if (tid == 0) {
            int n = 0;
            for (int i = 0; i < total; ++i) {
                const int4 b = s.bounds[i];
                const bool reach = (b.w != 0) && (qmax - b.x >= 0) &&
                                   (p.window == 0 || qmin - b.y < p.window);
                if (reach) s.list[n++] = i;
            }
            s.nlist = n;
        }
    } else {
        const int lo = p.window ? max(0, qmin - p.window + 1) : 0;
        const int hi = min(qmax, p.kv_len - 1);
        first = lo / k_bk;
        ntiles = hi >= lo ? (hi / k_bk - first + 1) : 0;
    }
    cp_async_wait<0>();
    __syncthreads();
    if constexpr (Explicit) ntiles = s.nlist;

    uint32_t qf[k_dch / 2][4];
#pragma unroll
    for (int kk = 0; kk < k_dch / 2; ++kk) {
        ldmatrix_x4(qf[kk], &s.k[swizzle_chunk<k_dch>(warp * 16 + (lane & 15),
                                                      kk * 2 + (lane >> 4))]);
    }
    __syncthreads();

    auto tile_at = [&](int i) { return Explicit ? s.list[i] : (first + i); };
    auto tile_span = [&](int kt, int& kmin, int& kmax, bool& allv) {
        if constexpr (Explicit) {
            const int4 b = s.bounds[kt];
            kmin = b.x;
            kmax = b.y;
            allv = (b.z != 0);
        } else {
            kmin = kt * k_bk;
            kmax = min(kt * k_bk + k_bk - 1, p.kv_len - 1);
            allv = (kt * k_bk + k_bk <= p.kv_len);
        }
    };
    auto bias_staged = [&](int kmin, int kmax) {
        return (qmin - kmax < k_rel_extent) && (kmax - kmin < k_bk);
    };
    auto load_kpos = [&](int buf, int kt) {
        if constexpr (Explicit) {
            if (tid < k_bk) {
                const int j = kt * k_bk + tid;
                s.kpos[buf][tid] = j < p.kv_len ? __ldg(p.kpos + j) : -1;
            }
        }
    };
    auto stage_bias_gmem = [&](int kt) {
        int kmin, kmax;
        bool allv;
        tile_span(kt, kmin, kmax, allv);
        if (!bias_staged(kmin, kmax)) return;
        for (int j = lane; j < 16 * k_bias_ch; j += 32) {
            const int rr = j / k_bias_ch;
            const int c = j - rr * k_bias_ch;
            const int row_idx = min(r0 + warp * 16 + rr, rows - 1);
            const int t = row_idx / k_gqa;
            const int h = g * k_gqa + (row_idx % k_gqa);
            cp_async16(&s.bias[warp][rr][c * 8],
                       rel_ptr + (static_cast<std::size_t>(t) * k_hq + h) * k_rel_extent +
                           bias_window(p.pos0 + t, kmax) + c * 8);
        }
    };
    auto stage_rp = [&](int kt) {
        int kmin, kmax;
        bool allv;
        tile_span(kt, kmin, kmax, allv);
        if (!bias_staged(kmin, kmax)) return;
        stage_rp_tile(s, rp_ptr, rp_window(qmin, kmax), tid);
    };

    auto stage_k_tile = [&](int kpos_buf, int kt_idx) {
        if constexpr (Fp8) {
            load_kv_fp8_to_smem<false>(s.k, p.k, p.kv_len, g, kt_idx * k_bk, tid);
        } else {
            issue_kv_bf16(s.k, p.k, p.kv_len, g, kt_idx * k_bk, tid);
            cp_async_commit();
        }
        load_kpos(kpos_buf, kt_idx);
        if constexpr (FusedRel) stage_rp(kt_idx);
    };
    auto stage_v_tile = [&](int kt_idx) {
        if constexpr (Fp8) {
            load_kv_fp8_to_smem<true>(s.v, p.v, p.kv_len, g, kt_idx * k_bk, tid);
            if constexpr (!FusedRel) {
                stage_bias_gmem(kt_idx);
                cp_async_commit();
            }
        } else {
            issue_kv_bf16(s.v, p.v, p.kv_len, g, kt_idx * k_bk, tid);
            if constexpr (!FusedRel) stage_bias_gmem(kt_idx);
            cp_async_commit();
        }
    };

    float o[k_d / 8][4];
#pragma unroll
    for (int i = 0; i < k_d / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

    if (ntiles > 0) {
        const int kt0 = tile_at(0);
        stage_k_tile(0, kt0);
        if constexpr (!Fp8) cp_async_wait<0>();
        __syncthreads();
        stage_v_tile(kt0);
    }

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int kt = tile_at(i);
        const int buf = i & 1;

        int kmin, kmax;
        bool allv;
        tile_span(kt, kmin, kmax, allv);
        const int dmin = qmin - kmax;
        const int dmax = qmax - kmin;
        const bool need_mask = !(allv && dmin >= 0 && (p.window == 0 || dmax < p.window));
        const bool need_bias = dmin < k_rel_extent;
        const bool staged = need_bias && bias_staged(kmin, kmax);

        float sc[k_bk / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_bk / 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < k_dch / 2; ++kk) {
            uint32_t b[k_bk / 16][4];
#pragma unroll
            for (int np = 0; np < k_bk / 16; ++np) {
                ldmatrix_x4(b[np], &s.k[swizzle_chunk<k_dch>(np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                                             kk * 2 + ((lane >> 3) & 1))]);
            }
#pragma unroll
            for (int np = 0; np < k_bk / 16; ++np) {
                mma_m16n8k16_bf16(sc[2 * np], qf[kk], b[np][0], b[np][1]);
                mma_m16n8k16_bf16(sc[2 * np + 1], qf[kk], b[np][2], b[np][3]);
            }
        }

        int w_d0 = 0;
        if constexpr (FusedRel) {
            if (staged) {
                const int d_cta = rp_window(qmin, kmax);
                w_d0 = min(max(qwmin - kmax, d_cta), d_cta + k_rp_cols - k_bias_w);
                const int w_off = w_d0 - d_cta;
#pragma unroll
                for (int ng = 0; ng < 3; ++ng) {
                    uint32_t b0[3], b1[3];
#pragma unroll
                    for (int u = 0; u < 3; ++u) {
                        const int col = w_off + (ng * 3 + u) * 8 + gid;
                        b0[u] = *reinterpret_cast<const uint32_t*>(&s.rp[col][2 * t4]);
                        b1[u] = *reinterpret_cast<const uint32_t*>(&s.rp[col][2 * t4 + 8]);
                    }
#pragma unroll
                    for (int u = 0; u < 3; ++u) {
                        float bacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma_m16n8k16_bf16(bacc, rf, b0[u], b1[u]);
                        const int nt = ng * 3 + u;
                        *reinterpret_cast<uint32_t*>(&s.bias[warp][gid][nt * 8 + 2 * t4]) =
                            pack_bf16x2(bacc[0], bacc[1]);
                        *reinterpret_cast<uint32_t*>(&s.bias[warp][gid + 8][nt * 8 + 2 * t4]) =
                            pack_bf16x2(bacc[2], bacc[3]);
                    }
                }
            }
        }

        if constexpr (!Fp8 || !FusedRel) cp_async_wait<0>();
        __syncthreads();

        const int kt_next = (i + 1 < ntiles) ? tile_at(i + 1) : 0;
        if (i + 1 < ntiles) stage_k_tile(buf ^ 1, kt_next);
        if constexpr (!Fp8) convert_v_smem_f16(s.v, tid);
        __syncthreads();

        int ws[2] = {w_d0, w_d0};
        if constexpr (!FusedRel) {
            if (staged) {
                ws[0] = bias_window(qpos[0], kmax);
                ws[1] = bias_window(qpos[1], kmax);
            }
        }
        const uint16_t* sb[2] = {&s.bias[warp][gid][0], &s.bias[warp][gid + 8][0]};
        float rmax[2] = {m[0], m[1]};

        if (!need_mask && staged && dmax < k_rel_extent) {
            const int b0 = qpos[0] - kmin - ws[0];
            const int b1 = qpos[1] - kmin - ws[1];
#pragma unroll
            for (int nt = 0; nt < k_bk / 8; ++nt) {
                const int j0 = nt * 8 + t4 * 2;
                const int j1 = j0 + 1;
                const float x0 = fmaf(bf16_bits_to_f32(sb[0][b0 - j0]), k_log2e, sc[nt][0] * k_q_scale);
                const float x1 = fmaf(bf16_bits_to_f32(sb[0][b0 - j1]), k_log2e, sc[nt][1] * k_q_scale);
                const float x2 = fmaf(bf16_bits_to_f32(sb[1][b1 - j0]), k_log2e, sc[nt][2] * k_q_scale);
                const float x3 = fmaf(bf16_bits_to_f32(sb[1][b1 - j1]), k_log2e, sc[nt][3] * k_q_scale);
                sc[nt][0] = x0;
                sc[nt][1] = x1;
                sc[nt][2] = x2;
                sc[nt][3] = x3;
                rmax[0] = fmaxf(rmax[0], fmaxf(x0, x1));
                rmax[1] = fmaxf(rmax[1], fmaxf(x2, x3));
            }
        } else if (!need_mask && !need_bias) {
#pragma unroll
            for (int nt = 0; nt < k_bk / 8; ++nt) {
                sc[nt][0] *= k_q_scale;
                sc[nt][1] *= k_q_scale;
                sc[nt][2] *= k_q_scale;
                sc[nt][3] *= k_q_scale;
                rmax[0] = fmaxf(rmax[0], fmaxf(sc[nt][0], sc[nt][1]));
                rmax[1] = fmaxf(rmax[1], fmaxf(sc[nt][2], sc[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < k_bk / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = e >> 1;
                    const int jl = nt * 8 + t4 * 2 + (e & 1);
                    const int kp = Explicit ? s.kpos[buf][jl] : (kt * k_bk + jl);
                    const int d = qpos[r] - kp;
                    const bool ok = kp >= 0 && d >= 0 && (p.window == 0 || d < p.window) &&
                                    (Explicit || kp < p.kv_len);
                    float x = sc[nt][e] * k_rsqrt_d;
                    if (need_bias && ok && d < k_rel_extent) {
                        if (staged) {
                            x += bf16_bits_to_f32(sb[r][d - ws[r]]);
                        } else if constexpr (FusedRel) {
                            float bacc = 0.0f;
#pragma unroll
                            for (int j = 0; j < k_rel_dim; ++j) {
                                bacc = fmaf(bf16_bits_to_f32(__ldg(relp[r] + j)),
                                            round_bf16(__ldg(rp_ptr + j * k_rel_extent + d)), bacc);
                            }
                            x += round_bf16(bacc);
                        } else {
                            x += bf16_bits_to_f32(__ldg(relp[r] + d));
                        }
                    }
                    x = ok ? (x * k_log2e) : -INFINITY;
                    sc[nt][e] = x;
                    rmax[r] = fmaxf(rmax[r], x);
                }
            }
        }

        float mref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFu, rmax[r], 2));
            mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
            alpha[r] = ex2_approx_ftz(m[r] - mref[r]);
            m[r] = rmax[r];
            l[r] *= alpha[r];
        }
        if (__any_sync(0xFFFFFFFFu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_d / 8; ++dt) {
                o[dt][0] *= alpha[0]; o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1]; o[dt][3] *= alpha[1];
            }
        }

        // Exact power-of-two shift (+15.0f = * 32768.0f) matches oracle f16 P scaling and cancels in o/l.
        const float mb0 = mref[0] - k_p_log2_bias;
        const float mb1 = mref[1] - k_p_log2_bias;
        uint32_t pa[k_bk / 16][4];
#pragma unroll
        for (int kk = 0; kk < k_bk / 16; ++kk) {
            const float p00 = ex2_approx_ftz(sc[2 * kk][0] - mb0);
            const float p01 = ex2_approx_ftz(sc[2 * kk][1] - mb0);
            const float p02 = ex2_approx_ftz(sc[2 * kk][2] - mb1);
            const float p03 = ex2_approx_ftz(sc[2 * kk][3] - mb1);
            const float p10 = ex2_approx_ftz(sc[2 * kk + 1][0] - mb0);
            const float p11 = ex2_approx_ftz(sc[2 * kk + 1][1] - mb0);
            const float p12 = ex2_approx_ftz(sc[2 * kk + 1][2] - mb1);
            const float p13 = ex2_approx_ftz(sc[2 * kk + 1][3] - mb1);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[kk][0] = pack_f16x2(p00, p01);
            pa[kk][1] = pack_f16x2(p02, p03);
            pa[kk][2] = pack_f16x2(p10, p11);
            pa[kk][3] = pack_f16x2(p12, p13);
        }

#pragma unroll
        for (int kk = 0; kk < k_bk / 16; ++kk) {
#pragma unroll
            for (int dq = 0; dq < k_d / 32; ++dq) {
                uint32_t b[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    ldmatrix_x4_trans(
                        b[h], &s.v[swizzle_chunk<k_dch>(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                                        (2 * dq + h) * 2 + (lane >> 4))]);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    mma_m16n8k16_f16(o[2 * (2 * dq + h)], pa[kk], b[h][0], b[h][1]);
                    mma_m16n8k16_f16(o[2 * (2 * dq + h) + 1], pa[kk], b[h][2], b[h][3]);
                }
            }
        }

        if (i + 1 < ntiles) {
            if constexpr (!Fp8) cp_async_wait<0>();
            __syncthreads();
            stage_v_tile(kt_next);
        }
    }

    const auto* proj = static_cast<const uint16_t*>(p.proj);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float lr = l[r];
        lr += __shfl_xor_sync(0xFFFFFFFFu, lr, 1);
        lr += __shfl_xor_sync(0xFFFFFFFFu, lr, 2);
        const int row_idx = r0 + warp * 16 + gid + r * 8;
        if (row_idx >= rows) continue;
        const int t = row_idx / k_gqa;
        const int h = g * k_gqa + (row_idx % k_gqa);
        const uint16_t* prow = proj + static_cast<std::size_t>(t) * p.proj_ld;
        const float lse = (m[r] + log2f(lr) - k_p_log2_bias) * k_ln2;
        const float factor = 1.0f / (1.0f + expf(-(lse - bf16_bits_to_f32(prow[k_off_sink + h]))));
        const float inv_lr_f = factor / lr;
        auto* out = static_cast<uint16_t*>(p.out) + (static_cast<std::size_t>(t) * k_hq + h) * k_d;
#pragma unroll
        for (int dt = 0; dt < k_d / 8; ++dt) {
            const int col = dt * 8 + t4 * 2;
            const uint32_t gw = *reinterpret_cast<const uint32_t*>(prow + k_off_gate + h * k_d + col);
            const float g0 = bf16_lo_to_f32(gw);
            const float g1 = bf16_hi_to_f32(gw);
            const float a0 = round_bf16(o[dt][2 * r] * inv_lr_f);
            const float a1 = round_bf16(o[dt][2 * r + 1] * inv_lr_f);
            const float s0 = 1.0f / (1.0f + expf(-g0));
            const float s1 = 1.0f / (1.0f + expf(-g1));
            *reinterpret_cast<uint32_t*>(out + col) = pack_bf16x2(a0 * s0, a1 * s1);
        }
    }
}

template <bool Fp8, bool Explicit, bool FusedRel>
void launch_prefill_std(const Prefill& p, cudaStream_t stream) {
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(prefill_attn_kernel<Fp8, Explicit, FusedRel>, sizeof(PrefillSmem));
        return true;
    });
    const dim3 grid(static_cast<unsigned>((k_gqa * p.tokens + k_pf_br - 1) / k_pf_br),
                    static_cast<unsigned>(k_hkv));
    prefill_attn_kernel<Fp8, Explicit, FusedRel><<<grid, k_pf_nt, sizeof(PrefillSmem), stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ float prep_clip_factor(float sumsq, float threshold) {
    return fminf((1.0f / (sqrtf(sumsq) + 1e-6f)) * threshold, 1.0f);
}

__global__ void __launch_bounds__(256) prep_kernel(const Prep p) {
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const auto* row = static_cast<const uint16_t*>(p.proj) + static_cast<std::size_t>(t) * p.proj_ld;
    const float tau = log_scale_tau(p.pos0 + t, true);

#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int h = warp + 8 * i;
        const int d = lane * 4;
        float x[4];
        load_bf16x4(row + h * k_d + d, x);
        const float4 sc = *reinterpret_cast<const float4*>(p.q_scale + h * k_d + d);
        x[0] *= sc.x; x[1] *= sc.y; x[2] *= sc.z; x[3] *= sc.w;
        const float f = prep_clip_factor(
            warp_reduce_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), k_clip_qk);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = round_bf16(x[j] * f);
            if (p.full) x[j] = round_bf16(x[j] * tau);
        }
        store_bf16x4(static_cast<uint16_t*>(p.q_out) + (static_cast<std::size_t>(t) * k_hq + h) * k_d + d, x);
    }

#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int h = warp + 8 * i;
        const int j = lane & 15;
        float x = bf16_bits_to_f32(row[k_off_rel + h * k_rel_dim + j]) * p.r_scale[h * k_rel_dim + j];
        const float ss = half_warp_reduce_sum(x * x);
        x = round_bf16(x * prep_clip_factor(ss, k_clip_rel));
        if (p.full) x = round_bf16(x * tau);
        if (lane < 16) {
            static_cast<uint16_t*>(p.rel_out)[(static_cast<std::size_t>(t) * k_hq + h) * k_rel_dim + j] =
                f32_to_bf16_bits(x);
        }
    }

    const int c = warp * k_d + lane * 4;
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        const int off = kv == 0 ? k_off_k : k_off_v;
        const float* state = kv == 0 ? p.conv_k_state : p.conv_v_state;
        const float* wt = kv == 0 ? p.k_conv : p.v_conv;
        float ext[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int src = t - 3 + j;
            if (src >= 0) {
                load_bf16x4(static_cast<const uint16_t*>(p.proj) + static_cast<std::size_t>(src) * p.proj_ld + off + c,
                            ext[j]);
            } else {
                const float4 s4 = *reinterpret_cast<const float4*>(state + (3 + src) * k_conv_c + c);
                ext[j][0] = s4.x; ext[j][1] = s4.y; ext[j][2] = s4.z; ext[j][3] = s4.w;
            }
        }
        float y[4];
        if (p.full) {
            const int dyn_off = kv == 0 ? k_off_kdyn : k_off_vdyn;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int lag = 0; lag < 4; ++lag) {
                const float dyn = bf16_bits_to_f32(row[dyn_off + warp * 4 + lag]);
                const float4 sw = *reinterpret_cast<const float4*>(wt + lag * k_conv_c + c);
                const float swv[4] = {sw.x, sw.y, sw.z, sw.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc[q] = __fadd_rn(acc[q], __fmul_rn(__fadd_rn(swv[q], dyn), ext[3 - lag][q]));
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) y[q] = round_bf16(__fmul_rn(__fadd_rn(acc[q], ext[3][q]), k_inv_3));
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 w4 = *reinterpret_cast<const float4*>(wt + static_cast<std::size_t>(c + q) * 4);
                float acc = __fmul_rn(w4.x, ext[0][q]);
                acc = __fadd_rn(acc, __fmul_rn(w4.y, ext[1][q]));
                acc = __fadd_rn(acc, __fmul_rn(w4.z, ext[2][q]));
                acc = __fadd_rn(acc, __fmul_rn(w4.w, ext[3][q]));
                y[q] = round_bf16(__fmul_rn(__fadd_rn(acc, ext[3][q]), k_inv_sqrt5));
            }
        }
        const float ss = warp_reduce_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]);
        if (kv == 0) {
            const float f = prep_clip_factor(ss, k_clip_qk);
#pragma unroll
            for (int q = 0; q < 4; ++q) y[q] = round_bf16(y[q] * f);
        } else {
            const float r = rsqrtf(ss * (1.0f / k_d) + 1e-6f);
#pragma unroll
            for (int q = 0; q < 4; ++q) y[q] = round_bf16(y[q] * r);
        }
        void* dst = kv == 0 ? p.k_out : p.v_out;
        if (p.out_fp8) {
            const uint32_t b = fp8x::f32x4_to_e4m3x4(y[0], y[1], y[2], y[3]);
            *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(dst) +
                                         static_cast<std::size_t>(t) * k_conv_c + c) = b;
        } else {
            store_bf16x4(static_cast<uint16_t*>(dst) + static_cast<std::size_t>(t) * k_conv_c + c, y);
        }
    }
}

__global__ void __launch_bounds__(256) rel_logits_kernel(const uint16_t* __restrict__ rel,
                                                         const float* __restrict__ rel_proj,
                                                         int tokens, int tpb,
                                                         uint16_t* __restrict__ out) {
    const int d = threadIdx.x * 4;
    float rp[k_rel_dim][4];
#pragma unroll
    for (int j = 0; j < k_rel_dim; ++j) {
        const float4 v = *reinterpret_cast<const float4*>(rel_proj + j * k_rel_extent + d);
        rp[j][0] = round_bf16(v.x);
        rp[j][1] = round_bf16(v.y);
        rp[j][2] = round_bf16(v.z);
        rp[j][3] = round_bf16(v.w);
    }
    const int t1 = min(tokens, (static_cast<int>(blockIdx.x) + 1) * tpb);
    for (int t = static_cast<int>(blockIdx.x) * tpb; t < t1; ++t) {
        const auto* r4 = reinterpret_cast<const uint4*>(
            rel + (static_cast<std::size_t>(t) * k_hq + blockIdx.y * 8) * k_rel_dim);
        uint4 rv[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) rv[i] = __ldg(r4 + i);
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            const uint32_t w[8] = {
                rv[2 * hh].x, rv[2 * hh].y, rv[2 * hh].z, rv[2 * hh].w,
                rv[2 * hh + 1].x, rv[2 * hh + 1].y, rv[2 * hh + 1].z, rv[2 * hh + 1].w,
            };
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < k_rel_dim; ++j) {
                const float x = (j & 1) ? bf16_hi_to_f32(w[j >> 1]) : bf16_lo_to_f32(w[j >> 1]);
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[q] = fmaf(x, rp[j][q], acc[q]);
            }
            store_bf16x4(out + (static_cast<std::size_t>(t) * k_hq + blockIdx.y * 8 + hh) * k_rel_extent + d,
                         acc);
        }
    }
}

constexpr int k_row_vecs = k_conv_c * 2 / 16;

__global__ void ring_gather_kernel(const uint4* __restrict__ k_ring,
                                   const uint4* __restrict__ v_ring,
                                   const int64_t* __restrict__ ring_pos, int pos0, int tokens,
                                   uint4* __restrict__ k_rows, uint4* __restrict__ v_rows,
                                   int* __restrict__ kpos, int kpos_rows) {
    const int i = blockIdx.x;
    const int slot = (pos0 + i) & (k_rel_extent - 1);
    k_rows[static_cast<std::size_t>(i) * k_row_vecs + threadIdx.x] =
        k_ring[static_cast<std::size_t>(slot) * k_row_vecs + threadIdx.x];
    v_rows[static_cast<std::size_t>(i) * k_row_vecs + threadIdx.x] =
        v_ring[static_cast<std::size_t>(slot) * k_row_vecs + threadIdx.x];
    if (threadIdx.x == 0) kpos[i] = static_cast<int>(ring_pos[slot]);
    for (int r = k_rel_extent + i * k_row_vecs + threadIdx.x; r < kpos_rows;
         r += gridDim.x * k_row_vecs) {
        kpos[r] = (r - k_rel_extent < tokens) ? (pos0 + r - k_rel_extent) : -1;
    }
}

__global__ void ring_update_kernel(const uint4* __restrict__ k_rows,
                                   const uint4* __restrict__ v_rows, int pos0, int tokens,
                                   uint4* __restrict__ k_ring, uint4* __restrict__ v_ring,
                                   int64_t* __restrict__ ring_pos) {
    const int n = min(tokens, k_rel_extent);
    const int c = tokens - n + static_cast<int>(blockIdx.x);
    const int pos = pos0 + c;
    const int slot = pos & (k_rel_extent - 1);
    k_ring[static_cast<std::size_t>(slot) * k_row_vecs + threadIdx.x] =
        k_rows[static_cast<std::size_t>(k_rel_extent + c) * k_row_vecs + threadIdx.x];
    v_ring[static_cast<std::size_t>(slot) * k_row_vecs + threadIdx.x] =
        v_rows[static_cast<std::size_t>(k_rel_extent + c) * k_row_vecs + threadIdx.x];
    if (threadIdx.x == 0) ring_pos[slot] = pos;
}

__global__ void bounds_kernel(const int* __restrict__ kpos, int kv_len,
                              int4* __restrict__ bounds) {
    const int tile = blockIdx.x;
    const int lane = threadIdx.x;
    int lo = INT_MAX;
    int hi = INT_MIN;
    int valid = 0;
#pragma unroll
    for (int i = 0; i < k_bk / 32; ++i) {
        const int j = tile * k_bk + i * 32 + lane;
        const int kp = j < kv_len ? kpos[j] : -1;
        if (kp >= 0) {
            lo = min(lo, kp);
            hi = max(hi, kp);
            ++valid;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, o));
        hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, o));
        valid += __shfl_xor_sync(0xFFFFFFFFu, valid, o);
    }
    if (lane == 0) bounds[tile] = make_int4(lo, hi, valid == k_bk ? 1 : 0, valid > 0 ? 1 : 0);
}

}  // namespace

void prefill_std(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths,
                 Stream stream) {
    (void)facts;
    (void)paths;
    dispatch_bool(args.format == kv::Format::fp8, [&](auto fp8_c) {
        dispatch_bool(args.kpos != nullptr, [&](auto expl_c) {
            dispatch_bool(args.rel_proj != nullptr, [&](auto fused_c) {
                launch_prefill_std<decltype(fp8_c)::value, decltype(expl_c)::value,
                                   decltype(fused_c)::value>(args, stream);
            });
        });
    });
}

void prep_impl(const Prep& args, Stream stream) {
    prep_kernel<<<static_cast<unsigned>(args.tokens), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void rel_logits_impl(const void* rel_bf16, const float* rel_proj, int tokens, void* out_bf16,
                     Stream stream) {
    const int tpb = std::min(16, std::max(1, tokens / 128));
    rel_logits_kernel<<<dim3(static_cast<unsigned>((tokens + tpb - 1) / tpb),
                             static_cast<unsigned>(k_hq / 8)),
                        256, 0, stream>>>(static_cast<const uint16_t*>(rel_bf16), rel_proj, tokens,
                                          tpb, static_cast<uint16_t*>(out_bf16));
    CUDA_CHECK(cudaGetLastError());
}

void ring_gather_impl(const void* k_ring_bf16, const void* v_ring_bf16, const int64_t* ring_pos,
                      int pos0, int tokens, void* k_rows_bf16, void* v_rows_bf16, int* kpos,
                      int kpos_rows, Stream stream) {
    ring_gather_kernel<<<k_rel_extent, k_row_vecs, 0, stream>>>(
        static_cast<const uint4*>(k_ring_bf16), static_cast<const uint4*>(v_ring_bf16), ring_pos,
        pos0, tokens, static_cast<uint4*>(k_rows_bf16), static_cast<uint4*>(v_rows_bf16), kpos,
        kpos_rows);
    CUDA_CHECK(cudaGetLastError());
}

void ring_update_impl(const void* k_rows_bf16, const void* v_rows_bf16, int pos0, int tokens,
                      void* k_ring_bf16, void* v_ring_bf16, int64_t* ring_pos, Stream stream) {
    if (tokens <= 0) return;
    ring_update_kernel<<<static_cast<unsigned>(std::min(tokens, k_rel_extent)), k_row_vecs, 0,
                         stream>>>(static_cast<const uint4*>(k_rows_bf16),
                                   static_cast<const uint4*>(v_rows_bf16), pos0, tokens,
                                   static_cast<uint4*>(k_ring_bf16),
                                   static_cast<uint4*>(v_ring_bf16), ring_pos);
    CUDA_CHECK(cudaGetLastError());
}

void key_tile_bounds_impl(const int* kpos, int kv_len, void* bounds_int4, Stream stream) {
    if (kv_len <= 0) return;
    bounds_kernel<<<static_cast<unsigned>((kv_len + k_bk - 1) / k_bk), 32, 0, stream>>>(
        kpos, kv_len, static_cast<int4*>(bounds_int4));
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::detail
