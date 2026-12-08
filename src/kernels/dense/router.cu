#include "kernels/common/topk.cuh"
#include "kernels/dense/reduce.cuh"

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
__global__ void __launch_bounds__(32 * k_experts / Cl, 1)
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

}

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
                                                         float* __restrict__ wrow) {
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
                                uint32_t zero_opaque) {
    constexpr int k_hidden_u4 = 256;
    constexpr int k_rows = (M <= 4) ? 8 : 4;
    constexpr int k_grid = 256 / k_rows;
    __shared__ uint4 sx[M][k_hidden_u4];
    __shared__ float s_part[4][2][8];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* xu4 = reinterpret_cast<const uint4*>(x);

    if (rank == k_grid) {
        auto* red = reinterpret_cast<float*>(&sx[0][0]);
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
            sx[m][tid] = __ldg(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid);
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
                unpack_bf16x8(sx[m][col], xf);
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
                unpack_bf16x8(sx[m][col], xf);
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
            sx[m][tid] = __ldg(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid);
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
                unpack_bf16x8(sx[m][col], xf);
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

    pdl_launch_dependents();
    if (warp < M) {
        warp_softmax_top8_256_cg(ws_logits + static_cast<std::size_t>(warp) * 256,
                                 idx + static_cast<std::size_t>(warp) * 8,
                                 wts + static_cast<std::size_t>(warp) * 8);
    }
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

template <l2::Evict Evict>
__global__ void __launch_bounds__(256, 2)
router_softmax_256_batched_kernel(const __nv_bfloat16* __restrict__ x, int total_m,
                                  const __nv_bfloat16* __restrict__ w,
                                  const __nv_bfloat16* __restrict__ extra_w,
                                  __nv_bfloat16* __restrict__ extra_out,
                                  float* __restrict__ ws_logits, uint32_t* __restrict__ cnt_rt,
                                  int32_t* __restrict__ idx, float* __restrict__ wts,
                                  uint32_t zero_opaque) {
    constexpr int k_hidden_u4 = 256;
    constexpr int k_rows = 4;
    constexpr int k_grid = 256 / k_rows;
    __shared__ uint4 sx[k_max_decode_m][k_hidden_u4];
    __shared__ float s_part[4][2][k_max_decode_m];
    __shared__ uint32_t s_last;

    const int rank = static_cast<int>(blockIdx.x);
    const int tile = static_cast<int>(blockIdx.y);
    const int r_base = tile * k_max_decode_m;
    if (r_base >= total_m) return;
    const int tm = (total_m - r_base < k_max_decode_m) ? (total_m - r_base) : k_max_decode_m;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint64_t wpol = l2::policy<Evict>();
    const auto* xu4 =
        reinterpret_cast<const uint4*>(x) + static_cast<std::size_t>(r_base) * k_hidden_u4;

    if (rank == k_grid) {
        auto* red = reinterpret_cast<float*>(&sx[0][0]);
        const uint4 wve =
            l2::ld_stream_256b<Evict>(reinterpret_cast<const uint4*>(extra_w) + tid, wpol);
        pdl_wait_fenced(zero_opaque);
        float wfe[8];
        unpack_bf16x8(wve, wfe);
        float acc_e[k_max_decode_m];
#pragma unroll
        for (int m = 0; m < k_max_decode_m; ++m) {
            float ae = 0.0f;
            if (m < tm) {
                const uint4 xv = __ldg(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid);
                float xf[8];
                unpack_bf16x8(xv, xf);
#pragma unroll
                for (int j = 0; j < 8; ++j) ae = fmaf(wfe[j], xf[j], ae);
            }
            acc_e[m] = ae;
        }
        reduce_to_smem<k_max_decode_m>(acc_e, red, warp, lane);
        if (tid < tm) {
            float s = 0.0f;
#pragma unroll
            for (int widx = 0; widx < 8; ++widx) s += red[widx * 32 + tid];
            extra_out[r_base + tid] = __float2bfloat16_rn(s);
        }
        return;
    }

    const int e0 = rank * k_rows;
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
    for (int m = 0; m < k_max_decode_m; ++m) {
        sx[m][tid] = (m < tm) ? __ldg(xu4 + static_cast<std::size_t>(m) * k_hidden_u4 + tid)
                              : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float acc[k_max_decode_m];
#pragma unroll
    for (int m = 0; m < k_max_decode_m; ++m) acc[m] = 0.0f;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float wf[8];
        unpack_bf16x8(wv[i], wf);
        const int col = (sk * 4 + i) * 32 + lane;
#pragma unroll
        for (int m = 0; m < k_max_decode_m; ++m) {
            float xf[8];
            unpack_bf16x8(sx[m][col], xf);
            float a = acc[m];
#pragma unroll
            for (int j = 0; j < 8; ++j) a = fmaf(wf[j], xf[j], a);
            acc[m] = a;
        }
    }

    const float s = reduce_scatter<32, k_max_decode_m>(acc);
    if (lane < k_max_decode_m) s_part[lr][sk][lane] = s;
    __syncthreads();

    float* tile_logits = ws_logits + static_cast<std::size_t>(tile) * (k_max_decode_m * 256);
    if (warp == 0) {
        const int r = lane >> 3;
        const int m = lane & 7;
        if (m < tm) {
            __stcg(tile_logits + static_cast<std::size_t>(m) * 256 + e0 + r,
                   s_part[r][0][m] + s_part[r][1][m]);
        }
    }

    __threadfence();
    __syncthreads();
    uint32_t* tile_cnt = cnt_rt + tile;
    if (tid == 0) {
        uint32_t ticket;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                     : "=r"(ticket)
                     : "l"(tile_cnt)
                     : "memory");
        const bool is_last = ((ticket + 1u) == static_cast<uint32_t>(k_grid));
        if (is_last) {
            asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(tile_cnt) : "memory");
        }
        s_last = is_last ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) return;

    if (warp < tm) {
        warp_softmax_top8_256_cg(tile_logits + static_cast<std::size_t>(warp) * 256,
                                 idx + static_cast<std::size_t>(r_base + warp) * 8,
                                 wts + static_cast<std::size_t>(r_base + warp) * 8);
    }
}

template <l2::Evict Evict>
__global__ void __launch_bounds__(128)
router_generic_logits_vec_batched_kernel(const __nv_bfloat16* __restrict__ x, int total_m,
                                         const __nv_bfloat16* __restrict__ w, int hidden_u4,
                                         int experts, float* __restrict__ logits) {
    const int tile = static_cast<int>(blockIdx.y);
    const int r_base = tile * k_max_decode_m;
    if (r_base >= total_m) return;
    const int tm = (total_m - r_base < k_max_decode_m) ? (total_m - r_base) : k_max_decode_m;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lr = warp >> 1;
    const int sk = warp & 1;
    const int e = static_cast<int>(blockIdx.x) * 2 + lr;
    const uint64_t wpol = l2::policy<Evict>();

    float acc[k_max_decode_m];
#pragma unroll
    for (int m = 0; m < k_max_decode_m; ++m) acc[m] = 0.0f;

    if (e < experts) {
        const auto* xu4 =
            reinterpret_cast<const uint4*>(x) + static_cast<std::size_t>(r_base) * hidden_u4;
        const auto* wu4 =
            reinterpret_cast<const uint4*>(w) + static_cast<std::size_t>(e) * hidden_u4;
        for (int idx = sk * 32 + lane; idx < hidden_u4; idx += 64) {
            const uint4 wv = l2::ld_stream<Evict>(wu4 + idx, wpol);
            float wf[8];
            unpack_bf16x8(wv, wf);
#pragma unroll
            for (int m = 0; m < k_max_decode_m; ++m) {
                if (m < tm) {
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
    }

    __shared__ float sm[2][2][k_max_decode_m];
#pragma unroll
    for (int m = 0; m < k_max_decode_m; ++m) {
        const float part = warp_reduce_sum(acc[m]);
        if (lane == 0) sm[lr][sk][m] = part;
    }
    __syncthreads();

    if (tid < 2) {
        const int out_e = static_cast<int>(blockIdx.x) * 2 + tid;
        if (out_e < experts) {
#pragma unroll
            for (int m = 0; m < k_max_decode_m; ++m) {
                if (m < tm) {
                    logits[static_cast<std::size_t>(r_base + m) * experts + out_e] =
                        sm[tid][0][m] + sm[tid][1][m];
                }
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

namespace {

void router_single_tile(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths,
                        Stream stream) {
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
                                 ws_logits, args.workspace.counters, args.idx, args.wts, 0u);
                } else {
                    launch_dense(router_softmax_256_fused_kernel<MM, l2::Evict::none>,
                                 dim3(k_grid), 256, 0, 1, false, use_pdl, stream, xp, wp, ex_w, ex_o,
                                 ws_logits, args.workspace.counters, args.idx, args.wts, 0u);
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
}

void router_loop_tiles(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths,
                       Stream stream) {
    for (int r0 = 0; r0 < args.m; r0 += k_max_decode_m) {
        const int tm = (args.m - r0 < k_max_decode_m) ? (args.m - r0) : k_max_decode_m;
        Router sub = args;
        sub.x_bf16 = static_cast<const __nv_bfloat16*>(args.x_bf16) +
                     static_cast<std::size_t>(r0) * static_cast<std::size_t>(args.hidden);
        sub.m = tm;
        sub.idx = args.idx + static_cast<std::size_t>(r0) * static_cast<std::size_t>(args.top_k);
        sub.wts = args.wts + static_cast<std::size_t>(r0) * static_cast<std::size_t>(args.top_k);
        if (args.extra_row_out_bf16 != nullptr) {
            sub.extra_row_out_bf16 = static_cast<__nv_bfloat16*>(args.extra_row_out_bf16) + r0;
        }
        gpu::Paths sub_paths = paths;
        sub_paths.pdl = gpu::PdlMode::off;
        sub_paths.l2_hints =
            (r0 + tm >= args.m) ? paths.l2_hints : gpu::L2HintMode::off;
        router_single_tile(sub, facts, sub_paths, stream);
    }
}

}

void router(const Router& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.m >= 1 && args.m <= k_max_batched_decode_m,
                 "dense::router: m must be in 1..64");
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

    if (args.m <= k_max_decode_m) {
        router_single_tile(args, facts, paths, stream);
        return;
    }

    if (args.use_softmax || args.hidden != k_h || args.experts != k_experts || args.top_k != 8 ||
        args.bias == nullptr) {
        const bool vec_ok =
            ((args.hidden & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(args.x_bf16) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(args.w_bf16) & 15u) == 0u);
        const bool extra_aligned =
            (args.extra_row_w_bf16 == nullptr) ||
            ((reinterpret_cast<std::uintptr_t>(args.extra_row_w_bf16) & 15u) == 0u);
        const int n_tiles = (args.m + k_max_decode_m - 1) / k_max_decode_m;
        const bool fused_256_ok =
            args.use_softmax && args.experts == 256 && args.top_k == 8 && args.hidden == 2048 &&
            vec_ok && extra_aligned && args.workspace.counters != nullptr &&
            args.workspace.counter_bytes >= sizeof(uint32_t);
        if (fused_256_ok) {
            const int cap_cnt =
                static_cast<int>(args.workspace.counter_bytes / sizeof(uint32_t));
            const int cap_scr =
                (args.workspace.scratch != nullptr &&
                 args.workspace.scratch_bytes >= router_logits_bytes(args.m, 256))
                    ? n_tiles
                    : (args.workspace.scratch != nullptr
                           ? static_cast<int>(args.workspace.scratch_bytes /
                                              router_logits_bytes(k_max_decode_m, 256))
                           : 0);
            SEPPIA_CHECK(cap_scr >= 1, "dense::router: workspace.scratch too small");
            const int step_tiles =
                (n_tiles < cap_cnt ? n_tiles : cap_cnt) < cap_scr
                    ? (n_tiles < cap_cnt ? n_tiles : cap_cnt)
                    : cap_scr;
            auto* ws_logits = static_cast<float*>(args.workspace.scratch);
            auto* xp = static_cast<const __nv_bfloat16*>(args.x_bf16);
            auto* wp = static_cast<const __nv_bfloat16*>(args.w_bf16);
            auto* ex_w = static_cast<const __nv_bfloat16*>(args.extra_row_w_bf16);
            auto* ex_o = static_cast<__nv_bfloat16*>(args.extra_row_out_bf16);
            const unsigned k_grid = 64u + (ex_w != nullptr ? 1u : 0u);
            for (int t0 = 0; t0 < n_tiles; t0 += step_tiles) {
                const int r0 = t0 * k_max_decode_m;
                const int rem = args.m - r0;
                const int sub_m = (rem < step_tiles * k_max_decode_m)
                                      ? rem
                                      : (step_tiles * k_max_decode_m);
                const unsigned cur_tiles =
                    static_cast<unsigned>((sub_m + k_max_decode_m - 1) / k_max_decode_m);
                launch_dense(
                    router_softmax_256_batched_kernel<l2::Evict::none>, dim3(k_grid, cur_tiles),
                    256, 0, 1, false, false, stream,
                    xp + static_cast<std::size_t>(r0) * 2048u, sub_m, wp, ex_w,
                    ex_o != nullptr ? (ex_o + r0) : nullptr, ws_logits, args.workspace.counters,
                    args.idx + static_cast<std::size_t>(r0) * 8u,
                    args.wts + static_cast<std::size_t>(r0) * 8u, 0u);
            }
            return;
        }
        if (args.workspace.scratch != nullptr &&
            args.workspace.scratch_bytes >= router_logits_bytes(args.m, args.experts)) {
            auto* ws_logits = static_cast<float*>(args.workspace.scratch);
            if (vec_ok) {
                const dim3 grid(static_cast<unsigned>((args.experts + 1) / 2),
                                static_cast<unsigned>(n_tiles));
                router_generic_logits_vec_batched_kernel<l2::Evict::none>
                    <<<grid, 128, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(args.x_bf16), args.m,
                        static_cast<const __nv_bfloat16*>(args.w_bf16), args.hidden >> 3,
                        args.experts, ws_logits);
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
            if (args.extra_row_w_bf16 != nullptr) {
                weights::Dense ex{args.extra_row_w_bf16, nullptr, nullptr, nullptr, 1, args.hidden,
                                  0, weights::DenseFormat::bf16};
                gemv_bf16(args.x_bf16, args.m, args.hidden, ex, args.extra_row_out_bf16, facts,
                          paths, stream);
            }
            return;
        }
    }

    router_loop_tiles(args, facts, paths, stream);
}

}
