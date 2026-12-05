#include "kernels/common/topk.cuh"
#include "kernels/dense/reduce.cuh"
#include "kernels/moe/moe.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace cg = cooperative_groups;

namespace seppia::kernels::dense {

namespace detail {
void launch_router_fast_l2(const Router& args, bool use_pdl, Stream stream);
}

namespace {

using namespace detail;

constexpr int k_experts = 128;

enum class RouterSync : uint8_t {
    coop_grid,
    cluster_reduce,
};

template <int Cl, int M, RouterSync Mode>
__global__ void __launch_bounds__(32 * k_experts / Cl)
router_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
              const float* __restrict__ bias, int* __restrict__ idx, float* __restrict__ wts,
              float* __restrict__ ws_logits, uint32_t zero_opaque) {
    constexpr int k_rpc = k_experts / Cl;
    constexpr int k_nt = 32 * k_rpc;
    constexpr int k_epc = 8;
    constexpr int k_ch = k_h / (k_epc * 32);

    __shared__ __align__(16) __nv_bfloat16 xs[M][k_h];
    __shared__ __align__(16) float logits[k_experts];
#if __CUDA_ARCH__ >= 900
    __shared__ __align__(8) uint64_t mbar;
#endif
    __shared__ __align__(16) float part[M][k_rpc];

    const int rank = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row = rank * k_rpc + warp;

#if __CUDA_ARCH__ >= 900
    const uint32_t logits_u = smem_addr(logits);
    const uint32_t mb = smem_addr(&mbar);
    if constexpr (Mode == RouterSync::cluster_reduce) {
        if (t == 0) {
            dsmem_mb_init(mb);
            dsmem_fence_mb_init();
            if (rank < M) dsmem_mb_expect(mb, 4u * k_experts);
        }
        cluster_arrive_relaxed();
    }
#endif

    const auto* wr = reinterpret_cast<const uint8_t*>(w + static_cast<std::size_t>(row) * k_h);
    uint4 wv[k_ch];
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        wv[i] = l2::ld_stream<l2::Evict::none>(wr + (static_cast<std::size_t>(i) * 32 + lane) * 16, 0);
    }

    pdl_wait_fenced(zero_opaque);
    pdl_launch_dependents();

    for (int k = t; k < M * k_h / 8; k += k_nt) {
        cp_async16(&xs[0][0] + k * 8, x + static_cast<std::size_t>(k) * 8);
    }
    cp_async_commit();
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
#pragma unroll
    for (int i = 0; i < k_ch; ++i) {
        const int col = (i * 32 + lane) * k_epc;
        float wf[k_epc], xf[k_epc];
        unpack_bf16x8(wv[i], wf);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            unpack_bf16x8(*reinterpret_cast<const uint4*>(&xs[m][col]), xf);
            float a = acc[m];
#pragma unroll
            for (int j = 0; j < k_epc; ++j) a = fmaf(wf[j], xf[j], a);
            acc[m] = a;
        }
    }
    const float logit = reduce_scatter<32, M>(acc);
    if (lane < M) part[lane][warp] = logit;
    __syncthreads();

    if constexpr (Mode == RouterSync::cluster_reduce) {
#if __CUDA_ARCH__ >= 900
        cluster_wait();
        if (t < M * (k_rpc / 4)) {
            const int tok = t % M;
            const int grp = t / M;
            dsmem_st_async4(dsmem_remote(logits_u + 4u * (rank * k_rpc + grp * 4), tok),
                            *reinterpret_cast<const float4*>(&part[tok][grp * 4]),
                            dsmem_remote(mb, tok));
        }
        if (rank >= M) return;
        dsmem_mb_wait(mb);
        if (warp == 0) warp_select_top8<false>(rank, logits, bias, idx, wts);
#endif
    } else {
        if (t < M * k_rpc) {
            const int tok = t % M;
            const int r = t / M;
            ws_logits[tok * k_experts + rank * k_rpc + r] = part[tok][r];
        }
        cg::this_grid().sync();
        if (rank >= M) return;
        for (int e = t; e < k_experts; e += k_nt) logits[e] = __ldcg(ws_logits + rank * k_experts + e);
        __syncthreads();
        if (warp == 0) warp_select_top8<false>(rank, logits, bias, idx, wts);
    }
}

template <int Cl, RouterSync Mode>
void launch_router_sync(const Router& args, bool use_pdl, Stream stream) {
    auto* x = static_cast<const __nv_bfloat16*>(args.x_bf16);
    auto* w = static_cast<const __nv_bfloat16*>(args.w_bf16);
    auto* ws_logits = static_cast<float*>(args.workspace.scratch);
    const int cluster_dim = (Mode == RouterSync::cluster_reduce) ? Cl : 1;
    const bool coop = (Mode == RouterSync::coop_grid);

    auto go = [&](auto mc) {
        constexpr int MM = decltype(mc)::value;
        launch_dense(router_kernel<Cl, MM, Mode>, dim3(static_cast<unsigned>(Cl)),
                     32 * k_experts / Cl, 0, cluster_dim, coop, use_pdl, stream, x, w, args.bias,
                     args.idx, args.wts, ws_logits, 0u);
    };
    dispatch_m(args.m, "dense::router: m must be in 1..8", go);
}

int pick_cluster_size_16_or_8() {
    static cuda::DeviceCache<int> cluster_size;
    return cluster_size.get([] {
        auto k = router_kernel<16, 8, RouterSync::cluster_reduce>;
        if (cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) {
            (void)cudaGetLastError();
            return 8;
        }
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(16);
        cfg.blockDim = dim3(32 * k_experts / 16);
        cudaLaunchAttribute attr[1]{};
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 16;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int n = 0;
        if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
            (void)cudaGetLastError();
            n = 0;
        }
        return n > 0 ? 16 : 8;
    });
}

}  // namespace

__device__ __forceinline__ uint32_t router_f32_order_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float router_order_key_to_f32(uint32_t ord) {
    const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return __uint_as_float(u);
}

__device__ __forceinline__ float4 router_ld_cg_f4(const float* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void warp_softmax_top8_256_cg(const float* __restrict__ lrow,
                                                         int32_t* __restrict__ irow,
                                                         float* __restrict__ wrow,
                                                         int32_t* __restrict__ s_irow = nullptr) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int e_base = lane * 8;
    const float4 f0 = router_ld_cg_f4(lrow + e_base);
    const float4 f1 = router_ld_cg_f4(lrow + e_base + 4);
    const float vals[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
    uint64_t key[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = e_base + i;
        const float v = isnan(vals[i]) ? -INFINITY : (vals[i] + 0.0f);
        const uint32_t ord = router_f32_order_key(v);
        key[i] = (static_cast<uint64_t>(ord) << 8) | static_cast<uint64_t>(255 - e);
    }

    float sel_v = 0.0f;
    int32_t sel_i = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint64_t b0 = key[0] > key[1] ? key[0] : key[1];
        const uint64_t b1 = key[2] > key[3] ? key[2] : key[3];
        const uint64_t b2 = key[4] > key[5] ? key[4] : key[5];
        const uint64_t b3 = key[6] > key[7] ? key[6] : key[7];
        const uint64_t b01 = b0 > b1 ? b0 : b1;
        const uint64_t b23 = b2 > b3 ? b2 : b3;
        uint64_t best = b01 > b23 ? b01 : b23;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, off);
            if (other > best) best = other;
        }
        const int win_e = 255 - static_cast<int>(best & 255u);
        const int win_lane = win_e >> 3;
        const int win_slot = win_e & 7;
        if (lane == win_lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i == win_slot) key[i] = 0ULL;
            }
        }
        if (lane == r) {
            sel_v = router_order_key_to_f32(static_cast<uint32_t>(best >> 8));
            sel_i = win_e;
        }
    }

    const float max_v = __shfl_sync(0xFFFFFFFFu, sel_v, 0);
    if (lane < 8) {
        float p = 0.0f;
        if (isfinite(max_v)) {
            p = expf(sel_v - max_v);
        } else if (max_v > 0.0f) {
            p = (sel_v == max_v) ? 1.0f : 0.0f;
        }
        float sum = p;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFu, sum, off);
        const float inv = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
        irow[lane] = sel_i;
        wrow[lane] = p * inv;
        if (s_irow != nullptr) s_irow[lane] = sel_i;
    }
}

__device__ __forceinline__ void router_compact_unique_warp0(
    const int32_t* __restrict__ s_idx, int nslots, int32_t* __restrict__ uexp,
    uint64_t* __restrict__ umask, int32_t* __restrict__ nuniq, uint8_t* __restrict__ first_lo_slot,
    uint32_t* __restrict__ hi_for_lo) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lo = lane < nslots ? s_idx[lane] : -1;
    const int hi = lane + 32 < nslots ? s_idx[lane + 32] : -1;
    const uint32_t m_lo = __match_any_sync(0xFFFFFFFFu, lo);
    const bool first_lo = (lo >= 0) && ((__ffs(m_lo) - 1) == lane);
    if (nslots <= 32) {
        const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
        if (first_lo) {
            const int u = __popc(b_lo & ((1u << lane) - 1u));
            uexp[u] = lo;
            umask[u] = static_cast<uint64_t>(m_lo);
        }
        if (lane == 0) *nuniq = __popc(b_lo);
        return;
    }
    for (int i = lane; i < 64; i += 32) {
        reinterpret_cast<uint32_t*>(first_lo_slot)[i] = 0xFFFFFFFFu;
    }
    hi_for_lo[lane] = 0u;
    __syncwarp();
    if (first_lo) first_lo_slot[lo] = static_cast<uint8_t>(lane);
    __syncwarp();
    const uint32_t m_hi = __match_any_sync(0xFFFFFFFFu, hi);
    const bool first_hi_local = (hi >= 0) && ((__ffs(m_hi) - 1) == lane);
    const uint8_t prev = (hi >= 0) ? first_lo_slot[hi] : 0xFFu;
    if (first_hi_local && prev != 0xFFu) hi_for_lo[prev] = m_hi;
    __syncwarp();
    const bool first_hi = first_hi_local && (prev == 0xFFu);
    const uint32_t b_lo = __ballot_sync(0xFFFFFFFFu, first_lo);
    const uint32_t b_hi = __ballot_sync(0xFFFFFFFFu, first_hi);
    const int n_lo = __popc(b_lo);
    if (first_lo) {
        const int u = __popc(b_lo & ((1u << lane) - 1u));
        uexp[u] = lo;
        umask[u] = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(hi_for_lo[lane]) << 32);
    }
    if (first_hi) {
        const int u = n_lo + __popc(b_hi & ((1u << lane) - 1u));
        uexp[u] = hi;
        umask[u] = static_cast<uint64_t>(m_hi) << 32;
    }
    if (lane == 0) *nuniq = n_lo + __popc(b_hi);
}

__device__ __forceinline__ void router_store_route_plan_entry(moe::MoeRoutePlan* __restrict__ plan,
                                                              int u, int m, int32_t e,
                                                              uint64_t mask) {
    plan->uexp[u] = e;
    plan->umask[u] = mask;
    int nt = 0;
    uint64_t tok_id_pack = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t tok_slot_pack = 0xFFFFFFFFFFFFFFFFULL;
    uint64_t slot_m_pack = 0xFFFFFFFFFFFFFFFFULL;
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) {
        const uint32_t km = (mi < m) ? static_cast<uint32_t>((mask >> (8 * mi)) & 0xFFu) : 0u;
        if (km != 0u) {
            const int sl = mi * 8 + (__ffs(km) - 1);
            const uint64_t shift_nt = static_cast<uint64_t>(nt * 8);
            const uint64_t shift_m = static_cast<uint64_t>(mi * 8);
            tok_id_pack =
                (tok_id_pack & ~(0xFFULL << shift_nt)) | (static_cast<uint64_t>(mi) << shift_nt);
            tok_slot_pack =
                (tok_slot_pack & ~(0xFFULL << shift_nt)) | (static_cast<uint64_t>(sl) << shift_nt);
            slot_m_pack =
                (slot_m_pack & ~(0xFFULL << shift_m)) | (static_cast<uint64_t>(sl) << shift_m);
            ++nt;
        }
    }
    plan->ntok[u] = static_cast<uint8_t>(nt);
    *reinterpret_cast<uint64_t*>(plan->tok_id[u]) = tok_id_pack;
    *reinterpret_cast<uint64_t*>(plan->tok_slot[u]) = tok_slot_pack;
    *reinterpret_cast<uint64_t*>(plan->slot_for_m[u]) = slot_m_pack;
}

__global__ void __launch_bounds__(64)
router_build_route_plan_kernel(const int32_t* __restrict__ idx, int m,
                               moe::MoeRoutePlan* __restrict__ plan) {
    __shared__ int32_t s_idx[64];
    __shared__ int32_t s_uexp[64];
    __shared__ uint64_t s_umask[64];
    __shared__ uint32_t s_hi_for_lo[32];
    __shared__ alignas(4) uint8_t s_first_lo[256];
    __shared__ int32_t s_nuniq;

    const int tid = static_cast<int>(threadIdx.x);
    const int nslots = m * 8;
    if (tid < nslots) s_idx[tid] = __ldg(idx + tid);
    __syncthreads();
    if (tid < 32) {
        router_compact_unique_warp0(s_idx, nslots, s_uexp, s_umask, &s_nuniq, s_first_lo,
                                    s_hi_for_lo);
    }
    __syncthreads();
    const int nuniq = s_nuniq;
    if (tid == 0) {
        *reinterpret_cast<uint4*>(&plan->num_unique) =
            make_uint4(static_cast<uint32_t>(nuniq), 0u, 0u, 0u);
    }
    if (tid < nuniq) {
        router_store_route_plan_entry(plan, tid, m, s_uexp[tid], s_umask[tid]);
    }
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
router_softmax_256_fused_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                const __nv_bfloat16* __restrict__ extra_w,
                                __nv_bfloat16* __restrict__ extra_out,
                                float* __restrict__ ws_logits, uint32_t* __restrict__ cnt_rt,
                                int32_t* __restrict__ idx, float* __restrict__ wts,
                                moe::MoeRoutePlan* __restrict__ route_plan,
                                uint32_t zero_opaque) {
    constexpr int k_hidden_u4 = 256;
    constexpr int k_rows = (M <= 4) ? 8 : 4;
    constexpr int k_grid = 256 / k_rows;
    union SharedScratch {
        uint4 sx[M][k_hidden_u4];
        struct {
            int32_t idx[64];
            int32_t uexp[64];
            uint64_t umask[64];
            uint32_t hi_for_lo[32];
            alignas(4) uint8_t first_lo[256];
            int32_t nuniq;
        } plan;
    };
    __shared__ SharedScratch sm;
    __shared__ float s_part[4][2][8];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* xu4 = reinterpret_cast<const uint4*>(x);

    if (rank == k_grid) {
        auto* red = reinterpret_cast<float*>(&sm.sx[0][0]);
        const uint4 wve =
            l2::ld_stream_256b<Evict>(reinterpret_cast<const uint4*>(extra_w) + tid, wpol);
        pdl_wait_fenced(zero_opaque);
        float wfe[8];
        unpack_bf16x8(wve, wfe);
        float acc_e[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = __ldg(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid);
            float xf[8];
            unpack_bf16x8(xv, xf);
            float ae = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) ae = fmaf(wfe[j], xf[j], ae);
            acc_e[m] = ae;
        }
        reduce_to_smem<M>(acc_e, red, warp, lane);
        if (tid < M) {
            float s = 0.0f;
#pragma unroll
            for (int widx = 0; widx < 8; ++widx) s += red[widx * 32 + tid];
            extra_out[tid] = __float2bfloat16_rn(s);
        }
        return;
    }

    const int e0 = rank * k_rows;
    if constexpr (M <= 4) {
        (void)s_part;
        const auto* wrow =
            reinterpret_cast<const uint4*>(w) + static_cast<std::size_t>(e0 + warp) * k_hidden_u4;
        uint4 wv0[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wv0[i] = l2::ld_stream_256b<Evict>(wrow + i * 32 + lane, wpol);
        }

        pdl_wait_fenced(zero_opaque);

#pragma unroll
        for (int m = 0; m < M; ++m) {
            sm.sx[m][tid] = __ldg(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid);
        }
        __syncthreads();

        uint4 wv1[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wv1[i] = l2::ld_stream_256b<Evict>(wrow + (i + 4) * 32 + lane, wpol);
        }

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float wf[8];
            unpack_bf16x8(wv0[i], wf);
            const int col = i * 32 + lane;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf[8];
                unpack_bf16x8(sm.sx[m][col], xf);
                float a = acc[m];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
                acc[m] = a;
            }
        }

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float wf[8];
            unpack_bf16x8(wv1[i], wf);
            const int col = (i + 4) * 32 + lane;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf[8];
                unpack_bf16x8(sm.sx[m][col], xf);
                float a = acc[m];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
                acc[m] = a;
            }
        }

        if constexpr (M == 1) {
            const float s = group_reduce_sum<32>(acc[0]);
            if (lane == 0) __stcg(ws_logits + e0 + warp, s);
        } else {
            const float s = reduce_scatter<32, M>(acc);
            if (lane < M) __stcg(ws_logits + static_cast<std::size_t>(lane) * 256 + e0 + warp, s);
        }
    } else {
        const int lr = warp >> 1;
        const int sk = warp & 1;
        const auto* wrow =
            reinterpret_cast<const uint4*>(w) + static_cast<std::size_t>(e0 + lr) * k_hidden_u4;
        uint4 wv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            wv[i] = l2::ld_stream_256b<Evict>(wrow + (sk * 4 + i) * 32 + lane, wpol);
        }

        pdl_wait_fenced(zero_opaque);

#pragma unroll
        for (int m = 0; m < M; ++m) {
            sm.sx[m][tid] = __ldg(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid);
        }
        __syncthreads();

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float wf[8];
            unpack_bf16x8(wv[i], wf);
            const int col = (sk * 4 + i) * 32 + lane;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf[8];
                unpack_bf16x8(sm.sx[m][col], xf);
                float a = acc[m];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
                acc[m] = a;
            }
        }

        const float s = reduce_scatter<32, M>(acc);
        if (lane < M) s_part[lr][sk][lane] = s;
        __syncthreads();
        if (warp == 0 && lane < 4 * M) {
            const int r = lane / M;
            const int m = lane - r * M;
            __stcg(ws_logits + static_cast<std::size_t>(m) * 256 + e0 + r,
                   s_part[r][0][m] + s_part[r][1][m]);
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t ticket;
        // Acquire-release atomic orders prior ws_logits stores before last-CTA reads.
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(cnt_rt)
                     : "memory");
        const bool is_last = ((ticket + 1u) == static_cast<uint32_t>(k_grid));
        if (is_last) {
            // Reset before pdl_launch_dependents so any dependent launch observes zero.
            asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(cnt_rt) : "memory");
        }
        s_last = is_last ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) return;

    if (warp < M) {
        warp_softmax_top8_256_cg(ws_logits + static_cast<std::size_t>(warp) * 256,
                                 idx + static_cast<std::size_t>(warp) * 8,
                                 wts + static_cast<std::size_t>(warp) * 8,
                                 route_plan != nullptr ? (sm.plan.idx + warp * 8) : nullptr);
    }
    if (route_plan != nullptr) {
        __syncthreads();
        if (warp == 0) {
            router_compact_unique_warp0(sm.plan.idx, M * 8, sm.plan.uexp, sm.plan.umask,
                                        &sm.plan.nuniq, sm.plan.first_lo, sm.plan.hi_for_lo);
        }
        __syncthreads();
        const int nuniq = sm.plan.nuniq;
        if (tid == 0) {
            *reinterpret_cast<uint4*>(&route_plan->num_unique) =
                make_uint4(static_cast<uint32_t>(nuniq), 0u, 0u, 0u);
        }
        if (tid < nuniq) {
            router_store_route_plan_entry(route_plan, tid, M, sm.plan.uexp[tid],
                                          sm.plan.umask[tid]);
        }
    }
    // Flush idx/wts/route_plan writes to L2 before launching dependent MoE kernels via PDL.
    __threadfence();
    __syncthreads();
    pdl_launch_dependents();
}

template <int M, l2::Evict Evict>
__global__ void __launch_bounds__(128)
router_generic_logits_vec_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w, int hidden_u4, int experts,
                                 float* __restrict__ logits) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lr = warp >> 1;
    const int sk = warp & 1;
    const int e = static_cast<int>(blockIdx.x) * 2 + lr;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (e < experts) {
        const auto* xu4 = reinterpret_cast<const uint4*>(x);
        const auto* wu4 = reinterpret_cast<const uint4*>(w) +
                          static_cast<std::size_t>(e) * hidden_u4;
        for (int idx = sk * 32 + lane; idx < hidden_u4; idx += 64) {
            const uint4 wv = l2::ld_stream<Evict>(wu4 + idx, wpol);
            float wf[8];
            unpack_bf16x8(wv, wf);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = __ldg(xu4 + static_cast<std::size_t>(m) * hidden_u4 + idx);
                float xf[8];
                unpack_bf16x8(xv, xf);
                float a = acc[m];
#pragma unroll
                for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
                acc[m] = a;
            }
        }
    }

    __shared__ float sm[2][2][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm[lr][sk][m] = part;
    }
    __syncthreads();

    if (tid < 2) {
        const int out_e = static_cast<int>(blockIdx.x) * 2 + tid;
        if (out_e < experts) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                logits[static_cast<std::size_t>(m) * experts + out_e] =
                    sm[tid][0][m] + sm[tid][1][m];
            }
        }
    }
}

__global__ void __launch_bounds__(256)
router_generic_logits_kernel(const __nv_bfloat16* __restrict__ x,
                             const __nv_bfloat16* __restrict__ w, int hidden, int experts,
                             float* __restrict__ logits) {
    const int tok = static_cast<int>(blockIdx.y);
    const int e = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (e >= experts) return;
    const __nv_bfloat16* xr = x + static_cast<std::size_t>(tok) * hidden;
    const __nv_bfloat16* wr = w + static_cast<std::size_t>(e) * hidden;
    float acc = 0.0f;
    for (int i = lane; i < hidden; i += 32) {
        acc += __bfloat162float(xr[i]) * __bfloat162float(wr[i]);
    }
    acc = group_reduce_sum<32>(acc);
    if (lane == 0) logits[static_cast<std::size_t>(tok) * experts + e] = acc;
}

template <bool UseSoftmax>
__global__ void __launch_bounds__(256)
router_generic_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                           int experts, int top_k, int32_t* __restrict__ idx,
                           float* __restrict__ wts) {
    const int tok = static_cast<int>(blockIdx.x);
    if constexpr (UseSoftmax) {
        (void)bias;
        common::block_softmax_topk_256<false>(
            logits + static_cast<std::size_t>(tok) * experts, experts, top_k,
            idx + static_cast<std::size_t>(tok) * top_k,
            wts + static_cast<std::size_t>(tok) * top_k, nullptr);
    } else {
        common::block_sigmoid_topk_256<false>(
            logits + static_cast<std::size_t>(tok) * experts, bias, experts, top_k,
            idx + static_cast<std::size_t>(tok) * top_k,
            wts + static_cast<std::size_t>(tok) * top_k, nullptr);
    }
}

void router(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_decode_m, "dense::router: m must be in 1..8");
    SEPPIA_CHECK(args.hidden > 0 && args.experts > 0 &&
                     args.experts <= common::k_max_generic_topk_experts && args.top_k > 0 &&
                     args.top_k <= common::k_max_generic_topk && args.top_k <= args.experts,
                 "dense::router: invalid shape");
    SEPPIA_CHECK(args.x_bf16 && args.w_bf16 && args.idx && args.wts,
                 "dense::router: null argument");
    SEPPIA_CHECK(!args.use_softmax || args.bias == nullptr,
                 "dense::router: softmax routing does not support bias");

    SEPPIA_CHECK((args.extra_row_w_bf16 == nullptr) == (args.extra_row_out_bf16 == nullptr),
                 "dense::router: extra_row_w_bf16 and extra_row_out_bf16 must match");
    auto* route_plan = static_cast<moe::MoeRoutePlan*>(args.route_plan);
    if (route_plan != nullptr) {
        SEPPIA_CHECK(args.experts <= 256 && args.top_k == 8 &&
                         (reinterpret_cast<std::uintptr_t>(route_plan) & 15u) == 0u,
                     "dense::router: route_plan requires experts <= 256, top_k == 8, and 16B alignment");
    }

    if (args.use_softmax || args.hidden != k_h || args.experts != k_experts || args.top_k != 8 ||
        args.bias == nullptr) {
        SEPPIA_CHECK(args.workspace.scratch != nullptr &&
                         args.workspace.scratch_bytes >= router_logits_bytes(args.m, args.experts),
                     "dense::router: workspace.scratch too small");
        auto* ws_logits = static_cast<float*>(args.workspace.scratch);
        const bool vec_ok =
            ((args.hidden & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(args.x_bf16) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(args.w_bf16) & 15u) == 0u);
        const bool extra_aligned =
            (args.extra_row_w_bf16 == nullptr) ||
            ((reinterpret_cast<std::uintptr_t>(args.extra_row_w_bf16) & 15u) == 0u);
        const bool fused_256_ok =
            args.use_softmax && args.experts == 256 && args.top_k == 8 && args.hidden == 2048 &&
            vec_ok && extra_aligned && args.workspace.counters != nullptr &&
            args.workspace.counter_bytes >= sizeof(uint32_t);
        if (fused_256_ok) {
            const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
            const bool use_l2 =
                (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
            auto* xp = static_cast<const __nv_bfloat16*>(args.x_bf16);
            auto* wp = static_cast<const __nv_bfloat16*>(args.w_bf16);
            auto* ex_w = static_cast<const __nv_bfloat16*>(args.extra_row_w_bf16);
            auto* ex_o = static_cast<__nv_bfloat16*>(args.extra_row_out_bf16);
            dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
                constexpr int MM = std::decay_t<decltype(mc)>::value;
                const unsigned k_grid = ((MM <= 4) ? 32u : 64u) + (ex_w != nullptr ? 1u : 0u);
                if (use_l2) {
                    launch_dense(router_softmax_256_fused_kernel<MM, l2::Evict::first>,
                                 dim3(k_grid), 256, 0, 1, false, use_pdl, stream, xp, wp, ex_w, ex_o,
                                 ws_logits, args.workspace.counters, args.idx, args.wts, route_plan,
                                 0u);
                } else {
                    launch_dense(router_softmax_256_fused_kernel<MM, l2::Evict::none>,
                                 dim3(k_grid), 256, 0, 1, false, use_pdl, stream, xp, wp, ex_w, ex_o,
                                 ws_logits, args.workspace.counters, args.idx, args.wts, route_plan,
                                 0u);
                }
            });
            return;
        }
        if (vec_ok) {
            const dim3 grid(static_cast<unsigned>((args.experts + 1) / 2));
            const int hidden_u4 = args.hidden >> 3;
            const bool use_l2 =
                (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;
            auto* xp = static_cast<const __nv_bfloat16*>(args.x_bf16);
            auto* wp = static_cast<const __nv_bfloat16*>(args.w_bf16);
            dispatch_m(args.m, "dense::router: m must be in 1..8", [&](auto mc) {
                constexpr int MM = std::decay_t<decltype(mc)>::value;
                if (use_l2) {
                    router_generic_logits_vec_kernel<MM, l2::Evict::first><<<grid, 128, 0, stream>>>(
                        xp, wp, hidden_u4, args.experts, ws_logits);
                } else {
                    router_generic_logits_vec_kernel<MM, l2::Evict::none><<<grid, 128, 0, stream>>>(
                        xp, wp, hidden_u4, args.experts, ws_logits);
                }
            });
        } else {
            const dim3 grid(static_cast<unsigned>((args.experts + 7) / 8),
                            static_cast<unsigned>(args.m));
            router_generic_logits_kernel<<<grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(args.x_bf16),
                static_cast<const __nv_bfloat16*>(args.w_bf16), args.hidden, args.experts,
                ws_logits);
        }
        CUDA_CHECK(cudaGetLastError());
        if (args.use_softmax) {
            router_generic_topk_kernel<true><<<static_cast<unsigned>(args.m), 256, 0, stream>>>(
                ws_logits, args.bias, args.experts, args.top_k, args.idx, args.wts);
        } else {
            router_generic_topk_kernel<false><<<static_cast<unsigned>(args.m), 256, 0, stream>>>(
                ws_logits, args.bias, args.experts, args.top_k, args.idx, args.wts);
        }
        CUDA_CHECK(cudaGetLastError());
        if (route_plan != nullptr) {
            router_build_route_plan_kernel<<<1, 64, 0, stream>>>(args.idx, args.m, route_plan);
            CUDA_CHECK(cudaGetLastError());
        }
        if (args.extra_row_w_bf16 != nullptr) {
            weights::Dense ex{args.extra_row_w_bf16, nullptr, nullptr, nullptr, 1, args.hidden, 0,
                              weights::DenseFormat::bf16};
            gemv_bf16(args.x_bf16, args.m, args.hidden, ex, args.extra_row_out_bf16, facts, paths,
                      stream);
        }
        return;
    }

    SEPPIA_CHECK(args.extra_row_w_bf16 == nullptr,
                 "dense::router: extra_row_w_bf16 is unsupported on specialized non-softmax path");

    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);

    if (mode != gpu::GatesRouterPath::cluster_reduce) {
        SEPPIA_CHECK(args.workspace.scratch != nullptr &&
                         args.workspace.scratch_bytes >= router_logits_bytes(args.m),
                     "dense::router: workspace.scratch too small");
    }
    if (mode == gpu::GatesRouterPath::non_coop) {
        SEPPIA_CHECK(args.workspace.counters != nullptr &&
                         args.workspace.counter_bytes >= dense_counter_bytes(),
                     "dense::router: workspace.counters too small");
    }

    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    if (mode == gpu::GatesRouterPath::cluster_reduce) {
        if (pick_cluster_size_16_or_8() == 16) {
            launch_router_sync<16, RouterSync::cluster_reduce>(args, use_pdl, stream);
        } else {
            launch_router_sync<8, RouterSync::cluster_reduce>(args, use_pdl, stream);
        }
    } else if (mode == gpu::GatesRouterPath::coop_grid) {
        launch_router_sync<16, RouterSync::coop_grid>(args, use_pdl, stream);
    } else {
        detail::launch_router_fast_l2(args, use_pdl, stream);
    }
    if (route_plan != nullptr) {
        router_build_route_plan_kernel<<<1, 64, 0, stream>>>(args.idx, args.m, route_plan);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace seppia::kernels::dense
