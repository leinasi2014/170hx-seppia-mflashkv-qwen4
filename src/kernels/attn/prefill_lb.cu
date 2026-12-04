#include "kernels/attn/kv_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_nfrag = 16;

template <class Codec, bool FusedRel, int Nt>
struct PfLbSmem {
    static constexpr int k_pf_nt = Nt;
    static constexpr int k_pf_nw = k_pf_nt / 32;
    static constexpr int k_pf_rows = k_pf_nw * 16;
    static constexpr int k_stage = (k_pf_nt == 384) ? 3 : ((k_pf_nt == 320) ? 2 : 4);
    static constexpr int k_stg_pipe = (k_pf_nt >= 320) ? 3 : 2;
    static constexpr int k_blkb =
        static_cast<int>(Codec::k_key_block_bytes + Codec::k_val_block_bytes);
    static constexpr int k_qhs = k_d + 8;
    static constexpr int k_qh = 0;
    static constexpr int k_qsum = 2 * k_pf_nw * 16 * k_qhs;
    static constexpr int k_stg = 0;
    static constexpr int k_dec = ((k_stg_pipe * k_stage * k_blkb) + 15) & ~15;
    static constexpr int k_dks = k_dec + 2 * k_stage * k_nfrag * 32 * 16;
    static constexpr int k_ob = 0;
    static constexpr int k_union_end = (std::max({
        k_qsum + 4 * k_pf_nw * 16,
        k_dks + 2 * k_stage * 32 * 8,
        4 * k_pf_nw * 8 * k_d,
    }) + 15) & ~15;
    static constexpr int k_rel = k_union_end;
    static constexpr std::size_t k_bytes =
        static_cast<std::size_t>(k_rel + (FusedRel ? 2 * k_pf_rows * k_rel_dim : 0));
    static_assert(k_bytes <= 101376);
};

__device__ __forceinline__ constexpr int swiz_chunk(int c, int data_chunks, int lane_chunks) {
    return c < data_chunks ? ((c % lane_chunks) * 32 + (c / lane_chunks)) : c;
}

__device__ __forceinline__ void mma_u4_f16(float (&c)[4], const uint4& a, uint32_t b0,
                                           uint32_t b1) {
    const uint32_t r[4] = {a.x, a.y, a.z, a.w};
    mma_m16n8k16_f16(c, r, b0, b1);
}

template <class Codec, bool FusedRel, int Nt>
__global__ void __launch_bounds__(Nt, 1) lb_prefill_kernel(const Prefill p) {
    using L = PfLbSmem<Codec, FusedRel, Nt>;
    using Regs = typename Codec::BlockRegs;
    constexpr int k_pf_nt = L::k_pf_nt;
    constexpr int k_pf_rows = L::k_pf_rows;
    constexpr int k_stage = L::k_stage;
    constexpr int k_stg_pipe = L::k_stg_pipe;
    constexpr int k_blkb = L::k_blkb;
    constexpr int k_kb = static_cast<int>(Codec::k_key_block_bytes);
    constexpr int k_k_chunks = k_kb / 16;
    constexpr int k_tot_chunks = k_blkb / 16;
    constexpr int k_cpb = (k_pf_nt >= 320) ? 128 : (k_pf_nt / k_stage);

    extern __shared__ __align__(16) char smc[];
    const int g = blockIdx.y;
    const int tile = gridDim.x - 1 - blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int rows = k_gqa * p.tokens;
    const int r0 = tile * k_pf_rows;
    const int rw = r0 + 16 * warp;
    const auto* const kc = static_cast<const char*>(p.k);
    const auto* const vc = static_cast<const char*>(p.v);
    const auto* const q_ptr = static_cast<const __nv_bfloat16*>(p.q);
    const auto* const rel_ptr = static_cast<const uint16_t*>(p.rel);
    auto* const rel_s = reinterpret_cast<uint16_t*>(smc + L::k_rel);

    if constexpr (FusedRel) {
        for (int i = tid; i < k_pf_rows * (k_rel_dim / 8); i += k_pf_nt) {
            const int r = i >> 1;
            const int h8 = i & 1;
            const int row_idx = r0 + r;
            if (row_idx < rows) {
                const std::size_t h_idx =
                    static_cast<std::size_t>(row_idx / k_gqa) * k_hq + g * k_gqa + (row_idx % k_gqa);
                cp_async16(rel_s + r * k_rel_dim + h8 * 8, rel_ptr + h_idx * k_rel_dim + h8 * 8);
            }
        }
        cp_async_commit();
    }

    auto* const qh = reinterpret_cast<__half*>(smc + L::k_qh) + warp * 16 * L::k_qhs;
    auto* const qsm = reinterpret_cast<float*>(smc + L::k_qsum) + warp * 16;
    for (int r = 0; r < 16; ++r) {
        const int row_idx = rw + r;
        float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (row_idx < rows) {
            load_bf16x4(
                reinterpret_cast<const uint16_t*>(q_ptr) +
                    (static_cast<std::size_t>(row_idx / k_gqa) * k_hq + g * k_gqa + (row_idx % k_gqa)) * k_d +
                    4 * lane,
                x);
        }
        rotate_row(x, lane);
        const float qs = store_f16_row(x, qh + r * L::k_qhs, lane);
        if (lane == 0) qsm[r] = qs;
    }
    __syncwarp();

    uint32_t qb[2][8][2];
#pragma unroll
    for (int nn = 0; nn < 2; ++nn)
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                qb[nn][ks][h] = *reinterpret_cast<const uint32_t*>(
                    qh + (8 * nn + gid) * L::k_qhs + 16 * ks + 2 * t4 + 8 * h);
            }
    LbSoft<2> st{};
    st.init([&](int row) { return koff_of<Codec>(qsm[row]); }, lane);
    if constexpr (FusedRel) cp_async_wait<0>();
    __syncthreads();

    const int t_hi = min(p.tokens - 1, (r0 + k_pf_rows - 1) / k_gqa);
    const int nb = (p.pos0 + t_hi + 1 + k_lb_blk - 1) / k_lb_blk;
    const int ng = (nb + k_stage - 1) / k_stage;
    const int ibb = tid / k_cpb;
    const int ic = tid % k_cpb;

    // Swizzles each lane's 16B K/V chunks into 32-lane stripes so decode_stage LDS.128 has zero bank conflicts.
    auto issue = [&](int slot, int grp) {
        if (ibb < k_stage) {
            const int b = grp * k_stage + ibb;
            if (b < nb) {
                char* const dst = smc + L::k_stg + (static_cast<std::size_t>(slot) * k_stage + ibb) * k_blkb;
                const char* const ksrc = kc + (static_cast<std::size_t>(b) * k_hkv + g) * k_kb;
                const char* const vsrc = vc + (static_cast<std::size_t>(b) * k_hkv + g) * Codec::k_val_block_bytes;
#pragma unroll
                for (int c = ic; c < k_tot_chunks; c += k_cpb) {
                    if (c < k_k_chunks) {
                        const int dc = swiz_chunk(c, Regs::k_k_data_chunks, Regs::k_k_lane_chunks);
                        cp_async16(dst + 16 * dc, ksrc + 16 * c);
                    } else {
                        const int vc_i = c - k_k_chunks;
                        const int dc = swiz_chunk(vc_i, Regs::k_v_data_chunks, Regs::k_v_lane_chunks);
                        cp_async16(dst + k_kb + 16 * dc, vsrc + 16 * vc_i);
                    }
                }
            }
        }
        cp_async_commit();
    };

    auto* const dec = reinterpret_cast<uint4*>(smc + L::k_dec) + lane;
    auto* const dks = reinterpret_cast<float2*>(smc + L::k_dks) + lane;

    auto decode_stage = [&](int grp) {
        constexpr int k_wpb = (k_pf_nt >= 320) ? 4 : 2;
        const int bb = warp / k_wpb;
        const int role = warp % k_wpb;
        if (bb >= k_stage || grp * k_stage + bb >= nb) return;
        const int slot = (k_stg_pipe == 2) ? (grp & 1) : (grp % k_stg_pipe);
        const char* const blk =
            smc + L::k_stg + (static_cast<std::size_t>(slot) * k_stage + bb) * k_blkb;
        const int dec_idx = (grp & 1) * k_stage + bb;
        uint4* const o = dec + dec_idx * k_nfrag * 32;
        auto decode_k = [&](int kk0, int count) {
#pragma unroll
            for (int j = 0; j < count; ++j) {
                const int kk = kk0 + j;
                uint32_t a0[4], a1[4];
                Regs::k_frags_smem(blk, lane, kk, a0, a1);
                o[(2 * kk) * 32] = make_uint4(a0[0], a0[1], a0[2], a0[3]);
                o[(2 * kk + 1) * 32] = make_uint4(a1[0], a1[1], a1[2], a1[3]);
            }
            if (kk0 == 0) {
                const float2 ks = Regs::k_scale_smem(blk, lane);
                dks[dec_idx * 32] =
                    make_float2(ks.x * Codec::k_score_scale, ks.y * Codec::k_score_scale);
            }
        };
        if constexpr (k_pf_nt >= 320) {
            if (role < 2) {
                decode_k(role * 2, 2);
            } else {
                const int half = role - 2;
                Regs::v_half_smem(blk + k_kb, lane, half, o + (8 + 4 * half) * 32);
            }
        } else if (role == 0) {
            decode_k(0, 4);
        } else {
            Regs::v_half_smem(blk + k_kb, lane, 0, o + 8 * 32);
            Regs::v_half_smem(blk + k_kb, lane, 1, o + 12 * 32);
        }
    };

    const float* const rp = p.rel_proj;
    auto fix = [&](int kbase, int key, int row, float sc) {
        const int row_idx = rw + row;
        const int t = row_idx / k_gqa;
        const int d = p.pos0 + t - (kbase + key);
        const bool ok = row_idx < rows && d >= 0;
        if (ok && d < k_rel_extent) {
            float rb;
            if constexpr (FusedRel) {
                const uint4* r4 = reinterpret_cast<const uint4*>(rel_s + (warp * 16 + row) * k_rel_dim);
                float acc = 0.0f;
#pragma unroll
                for (int c4 = 0; c4 < 2; ++c4) {
                    const uint4 v = r4[c4];
                    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float x = (j & 1) ? bf16_hi_to_f32(w[j >> 1]) : bf16_lo_to_f32(w[j >> 1]);
                        acc = fmaf(x, round_bf16(__ldg(rp + (8 * c4 + j) * k_rel_extent + d)), acc);
                    }
                }
                rb = round_bf16(acc);
            } else {
                const std::size_t h_idx =
                    static_cast<std::size_t>(t) * k_hq + g * k_gqa + (row_idx % k_gqa);
                rb = bf16_bits_to_f32(rel_ptr[h_idx * k_rel_extent + d]);
            }
            sc = fmaf(rb, k_log2e, sc);
        }
        return ok ? sc : -INFINITY;
    };

    const bool real_rows = (rw + 16 <= rows);
    const int far_lim = p.pos0 + rw / k_gqa - k_rel_extent - (k_lb_blk - 1);

    if (ng > 0) issue(0, 0);
    if (ng > 1) issue(1, 1);
    if (ng > 1) cp_async_wait<1>();
    else if (ng > 0) cp_async_wait<0>();
    __syncthreads();
    if (ng > 0) decode_stage(0);
    if constexpr (k_stg_pipe == 3) {
        if (ng > 2) issue(2, 2);
    }

#pragma unroll 1
    for (int grp = 0; grp < ng; ++grp) {
        if constexpr (k_stg_pipe == 3) {
            if (grp + 2 < ng) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();
            if (grp + 3 < ng) issue((grp + 3) % k_stg_pipe, grp + 3);
        } else {
            cp_async_wait<0>();
            __syncthreads();
            if (grp + 2 < ng) issue(grp & 1, grp + 2);
        }

        const uint4* const dcur = dec + (grp & 1) * k_stage * k_nfrag * 32;
        const float2* const kcur = dks + (grp & 1) * k_stage * 32;
        const int nv = min(k_stage, nb - grp * k_stage);

        float s[k_stage][2][4];
#pragma unroll
        for (int bb = 0; bb < k_stage; ++bb)
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) s[bb][nn][0] = s[bb][nn][1] = s[bb][nn][2] = s[bb][nn][3] = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint4 a[k_stage];
#pragma unroll
                for (int bb = 0; bb < k_stage; ++bb) a[bb] = dcur[(bb * k_nfrag + 2 * kk + j) * 32];
#pragma unroll
                for (int bb = 0; bb < k_stage; ++bb)
#pragma unroll
                    for (int nn = 0; nn < 2; ++nn) {
                        mma_u4_f16(s[bb][nn], a[bb], qb[nn][2 * kk + j][0], qb[nn][2 * kk + j][1]);
                    }
            }
        if (grp + 1 < ng) decode_stage(grp + 1);

        float mgrp[2][2] = {{st.m[0][0], st.m[0][1]}, {st.m[1][0], st.m[1][1]}};
#pragma unroll
        for (int bb = 0; bb < k_stage; ++bb) {
            const int kbase = (grp * k_stage + bb) * k_lb_blk;
            const float2 ks = kcur[bb * 32];
#pragma unroll
            for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    float sc = s[bb][nn][v];
                    if constexpr (Codec::k_key_offset != 0.0f) sc += st.qsum[nn][v & 1];
                    s[bb][nn][v] = sc * ((v >> 1) ? ks.y : ks.x);
                }
            if (!(real_rows && kbase <= far_lim)) {
#pragma unroll
                for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        s[bb][nn][v] = fix(kbase, gid + (v >> 1) * 8, 8 * nn + 2 * t4 + (v & 1), s[bb][nn][v]);
                    }
            }
            if (bb < nv) {
#pragma unroll
                for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        mgrp[nn][h] = fmaxf(mgrp[nn][h], fmaxf(s[bb][nn][h], s[bb][nn][h + 2]));
                    }
            }
        }

        bool grow = false;
        float fac[2][2];
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mn = mgrp[nn][h];
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) mn = fmaxf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, o));
                fac[nn][h] = ex2_approx_ftz(st.m[nn][h] - mn);
                grow |= (mn > st.m[nn][h]);
                st.m[nn][h] = mn;
                st.l[nn][h] *= fac[nn][h];
            }
        if (__any_sync(0xFFFFFFFFu, grow)) {
#pragma unroll
            for (int dt = 0; dt < 8; ++dt)
#pragma unroll
                for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                    for (int v = 0; v < 4; ++v) st.acc[dt][nn][v] *= fac[nn][v & 1];
        }

#pragma unroll
        for (int bb = 0; bb < k_stage; ++bb) {
            if (bb >= nv) break;
            uint32_t pb[2][2];
#pragma unroll
            for (int nn = 0; nn < 2; ++nn)
#pragma unroll
                for (int k8 = 0; k8 < 2; ++k8) {
                    const uint32_t p2 = pack_f16x2(ex2_approx_ftz(s[bb][nn][2 * k8] - st.m[nn][0]),
                                                   ex2_approx_ftz(s[bb][nn][2 * k8 + 1] - st.m[nn][1]));
                    const float2 pf = unpack_f16x2(p2);
                    st.l[nn][0] += pf.x;
                    st.l[nn][1] += pf.y;
                    pb[nn][k8] = movmatrix_x1(p2);
                }
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const uint4 a = dcur[(bb * k_nfrag + 8 + dt) * 32];
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) mma_u4_f16(st.acc[dt][nn], a, pb[nn][0], pb[nn][1]);
            }
        }
    }
    __syncthreads();

    auto* const ob = reinterpret_cast<float*>(smc + L::k_ob) + warp * 8 * k_d;
    const auto* const proj = static_cast<const uint16_t*>(p.proj);
#pragma unroll
    for (int nn = 0; nn < 2; ++nn) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = st.l[nn][h];
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            const int r = 2 * t4 + h;
            const int row_idx = rw + 8 * nn + r;
            const float den = l + (row_idx < rows
                                       ? ex2_approx_ftz(
                                             bf16_bits_to_f32(proj[static_cast<std::size_t>(row_idx / k_gqa) * p.proj_ld +
                                                                   k_off_sink + g * k_gqa + (row_idx % k_gqa)]) *
                                                 k_log2e -
                                             st.m[nn][h])
                                       : 0.0f);
            const float inv = 1.0f / den;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                ob[r * k_d + 16 * dt + gid] = voff_add<Codec>(st.acc[dt][nn][h], l) * inv;
                ob[r * k_d + 16 * dt + gid + 8] = voff_add<Codec>(st.acc[dt][nn][h + 2], l) * inv;
            }
        }
        __syncwarp();
        for (int r = 0; r < 8 && rw + 8 * nn + r < rows; ++r) {
            const int row_idx = rw + 8 * nn + r;
            const int t = row_idx / k_gqa;
            const int hq = g * k_gqa + (row_idx % k_gqa);
            float x[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) x[e] = ob[r * k_d + 4 * lane + e];
            write_lb_row<Codec>(
                x, static_cast<__nv_bfloat16*>(p.out) + (static_cast<std::size_t>(t) * k_hq + hq) * k_d,
                [&](int dim) {
                    return bf16_bits_to_f32(proj[static_cast<std::size_t>(t) * p.proj_ld + k_off_gate + hq * k_d + dim]);
                },
                lane);
        }
        __syncwarp();
    }
}

template <class Codec, bool FusedRel, int Nt>
void launch_prefill_lb(const Prefill& args, cudaStream_t stream) {
    using L = PfLbSmem<Codec, FusedRel, Nt>;
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(lb_prefill_kernel<Codec, FusedRel, Nt>, L::k_bytes);
        return true;
    });
    const dim3 grid(static_cast<unsigned>((k_gqa * args.tokens + L::k_pf_rows - 1) / L::k_pf_rows),
                    static_cast<unsigned>(k_hkv));
    lb_prefill_kernel<Codec, FusedRel, Nt><<<grid, L::k_pf_nt, L::k_bytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void prefill_lb(const Prefill& args, const gpu::Facts& facts, const gpu::Paths& paths,
                Stream stream) {
    (void)paths;
    dispatch_lb_format(args.format, [&](auto codec_tag) {
        using Codec = decltype(codec_tag);
        if (args.rel_proj != nullptr) {
            if constexpr (Codec::k_key_block_bytes == kvf::i8::k_bytes) {
                if (facts.sms > 0 && facts.sms < 100 && args.tokens >= 512) {
                    launch_prefill_lb<Codec, true, 320>(args, stream);
                    return;
                }
                launch_prefill_lb<Codec, true, 384>(args, stream);
            } else {
                launch_prefill_lb<Codec, true, 256>(args, stream);
            }
        } else {
            launch_prefill_lb<Codec, false, 256>(args, stream);
        }
    });
}

}  // namespace seppia::kernels::attn::detail
