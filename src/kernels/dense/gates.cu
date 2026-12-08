#include "kernels/dense/reduce.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace cg = cooperative_groups;

namespace seppia::kernels::dense {

namespace detail {
void launch_gates_l2_fused(const Gates& args, int l2_b, bool use_pdl, Stream stream);
}

namespace {

using namespace detail;

struct GateKernelArgs {
    const float* h;
    bool h_shared;
    const float* msg;
    const __nv_bfloat16* w_down;
    const __nv_bfloat16* w_forget;
    const __nv_bfloat16* w_gain;
    const float* norm_w;
    __nv_bfloat16* out_bf16;
    float* out_f32;
    float* ws_down;
    float* ws_ss;
    uint32_t zero_opaque;
};

template <int Cl>
struct GateCfg {
    static constexpr int k_rpc = k_gate_rank / Cl;
    static constexpr int k_nw = 2 * k_rpc;
    static constexpr int k_nt = 32 * k_nw;
    static constexpr int k_cpc = k_h / Cl;
    static constexpr int k_row = k_gate_rank * 2;
    static constexpr int k_rs = k_row + 16;
    static constexpr int k_slice = k_cpc * k_rs;
    static constexpr int k_smem = 2 * k_slice;
    static constexpr int k_xmax = 4;
    static_assert(k_cpc <= k_nt && k_row % 16 == 0 && k_rpc == 4);
};

template <int Cl, int M, bool UseCluster>
__global__ void __launch_bounds__(GateCfg<Cl>::k_nt) gates_fused_kernel(GateKernelArgs a) {
    using C = GateCfg<Cl>;
    constexpr int k_dch = k_h / (8 * 32);
    constexpr int k_xpt = k_h / C::k_nt;
    constexpr int k_mq = (M + 3) / 4;
    constexpr int k_xg = M < C::k_xmax ? M : C::k_xmax;
    extern __shared__ __align__(16) uint8_t fg[];
    __shared__ __align__(16) float gall[M][k_gate_rank];
    __shared__ __align__(16) __nv_bfloat16 xs[M == 1 ? 2 : k_xg][2 * k_h];
    __shared__ __align__(16) float part[M][2][C::k_rpc];
    __shared__ __align__(16) float ssall[Cl][4 * k_mq];
    __shared__ float red[C::k_nw * 32], red2[C::k_nw * 32];
#if __CUDA_ARCH__ >= 900
    __shared__ __align__(8) uint64_t mbar[2];
#endif

    const int rank = static_cast<int>(blockIdx.x) % Cl;
    const int g = static_cast<int>(blockIdx.x) / Cl;
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int rl = warp >> 1;
    const int half = warp & 1;
    const float* hg = a.h + (a.h_shared ? std::size_t{0} : static_cast<std::size_t>(g) * M * k_h);
    const float* mg = a.msg + static_cast<std::size_t>(g) * M * k_h;

#if __CUDA_ARCH__ >= 900
    const uint32_t mb_g = smem_addr(&mbar[0]);
    const uint32_t mb_s = smem_addr(&mbar[1]);
    if constexpr (UseCluster) {
        if (t == 0) {
            dsmem_mb_init(mb_g);
            dsmem_mb_init(mb_s);
            dsmem_fence_mb_init();
            dsmem_mb_expect(mb_g, 16u * Cl * M);
            dsmem_mb_expect(mb_s, 16u * Cl * k_mq);
        }
        cluster_arrive_relaxed();
    }
#endif

    {
        const auto* fsrc = reinterpret_cast<const uint8_t*>(a.w_forget) +
                           (static_cast<std::size_t>(g) * k_h + rank * C::k_cpc) * C::k_row;
        const auto* gsrc = reinterpret_cast<const uint8_t*>(a.w_gain) +
                           (static_cast<std::size_t>(g) * k_h + rank * C::k_cpc) * C::k_row;
        constexpr int k_rch = C::k_row / 16;
        for (int k = t; k < C::k_cpc * k_rch; k += C::k_nt) {
            const int dst = (k / k_rch) * C::k_rs + (k % k_rch) * 16;
            l2::cp_async16<l2::Evict::none>(fg + dst, fsrc + static_cast<std::size_t>(k) * 16, 0);
            l2::cp_async16<l2::Evict::none>(fg + C::k_slice + dst,
                                            gsrc + static_cast<std::size_t>(k) * 16, 0);
        }
        cp_async_commit();
    }

    uint4 wv[k_dch];
    {
        const __nv_bfloat16* wr =
            a.w_down + (static_cast<std::size_t>(g) * k_gate_rank + rank * C::k_rpc + rl) * 2 * k_h +
            half * k_h;
#pragma unroll
        for (int i = 0; i < k_dch; ++i) {
            wv[i] = l2::ld_stream<l2::Evict::none>(wr + (i * 32 + lane) * 8, 0);
        }
    }

    pdl_wait_fenced(a.zero_opaque);
    pdl_launch_dependents();

#pragma unroll
    for (int m0 = 0; m0 < M; m0 += k_xg) {
        if (m0 > 0) __syncthreads();
        float xh[k_xg][k_xpt], xm[k_xg][k_xpt], ss[2 * k_xg];
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            float sh = 0.0f;
            float sm = 0.0f;
            if (m < M) {
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xh[j][k] = hg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    xm[j][k] = mg[static_cast<std::size_t>(m) * k_h + k * C::k_nt + t];
                    sh = fmaf(xh[j][k], xh[j][k], sh);
                    sm = fmaf(xm[j][k], xm[j][k], sm);
                }
            }
            ss[2 * j] = sh;
            ss[2 * j + 1] = sm;
        }
        block_sum_bcast<2 * k_xg, C::k_nw>(ss, red2);
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            if (m0 + j < M) {
                const float rh = rsqrtf(ss[2 * j] / k_h + k_eps);
                const float rm = rsqrtf(ss[2 * j + 1] / k_h + k_eps);
                __nv_bfloat16* xb = xs[j];
#pragma unroll
                for (int k = 0; k < k_xpt; ++k) {
                    xb[k * C::k_nt + t] = __float2bfloat16_rn(xh[j][k] * rh);
                    xb[k_h + k * C::k_nt + t] = __float2bfloat16_rn(xm[j][k] * rm);
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < k_xg; ++j) {
            const int m = m0 + j;
            if (m < M) {
                const __nv_bfloat16* xb = xs[j];
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < k_dch; ++i) {
                    float wf[8], xf[8];
                    unpack_bf16x8(wv[i], wf);
                    unpack_bf16x8(*reinterpret_cast<const uint4*>(&xb[half * k_h + (i * 32 + lane) * 8]),
                                  xf);
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc = fmaf(wf[e], xf[e], acc);
                }
                acc = group_reduce_sum<32>(acc);
                if (lane == 0) part[m][half][rl] = acc;
            }
        }
    }
    __syncthreads();

    if constexpr (UseCluster) {
#if __CUDA_ARCH__ >= 900
        cluster_wait();
        if (t < M * Cl) {
            const int m = t % M;
            const int d = t / M;
            const float4 p0 = *reinterpret_cast<const float4*>(&part[m][0][0]);
            const float4 p1 = *reinterpret_cast<const float4*>(&part[m][1][0]);
            const float4 v = make_float4(round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y),
                                         round_bf16(p0.z + p1.z), round_bf16(p0.w + p1.w));
            dsmem_st_async4(dsmem_remote(smem_addr(&gall[m][rank * C::k_rpc]), d), v,
                            dsmem_remote(mb_g, d));
        }
#endif
    } else {
        if (t < M) {
            const float4 p0 = *reinterpret_cast<const float4*>(&part[t][0][0]);
            const float4 p1 = *reinterpret_cast<const float4*>(&part[t][1][0]);
            float* dst = a.ws_down + (static_cast<std::size_t>(g) * M + t) * k_gate_rank + rank * C::k_rpc;
            *reinterpret_cast<float4*>(dst) = make_float4(
                round_bf16(p0.x + p1.x), round_bf16(p0.y + p1.y),
                round_bf16(p0.z + p1.z), round_bf16(p0.w + p1.w));
        }
    }

    const int c = rank * C::k_cpc + t;
    const bool own = t < C::k_cpc;
    float hv[M], mv[M];
    float nw = 0.0f;
#pragma unroll
    for (int m = 0; m < M; ++m) hv[m] = mv[m] = 0.0f;
    if (own) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            hv[m] = hg[static_cast<std::size_t>(m) * k_h + c];
            mv[m] = mg[static_cast<std::size_t>(m) * k_h + c];
        }
        nw = a.norm_w[static_cast<std::size_t>(g) * k_h + c];
    }
    asm volatile("cp.async.wait_all;" ::: "memory");

    if constexpr (UseCluster) {
#if __CUDA_ARCH__ >= 900
        __syncthreads();
        dsmem_mb_wait(mb_g);
#endif
    } else {
        cg::this_grid().sync();
        const float* down_src = a.ws_down + static_cast<std::size_t>(g) * M * k_gate_rank;
        for (int k = t; k < M * k_gate_rank; k += C::k_nt) {
            gall[k / k_gate_rank][k % k_gate_rank] = __ldcg(down_src + k);
        }
        __syncthreads();
    }

    float sq[M];
#pragma unroll
    for (int m = 0; m < M; ++m) sq[m] = 0.0f;
    if (own) {
        constexpr int k_epc = 8;
        const uint8_t* fr = fg + t * C::k_rs;
        const uint8_t* gr = fg + C::k_slice + t * C::k_rs;
        float df[M], dg[M];
#pragma unroll
        for (int m = 0; m < M; ++m) df[m] = dg[m] = 0.0f;
#pragma unroll 4
        for (int k = 0; k < k_gate_rank / k_epc; ++k) {
            const uint4 uf = *reinterpret_cast<const uint4*>(fr + k * 16);
            const uint4 ug = *reinterpret_cast<const uint4*>(gr + k * 16);
            float wf[k_epc], wg[k_epc];
            unpack_bf16x8(uf, wf);
            unpack_bf16x8(ug, wg);
#pragma unroll
            for (int m = 0; m < M; ++m) {
#pragma unroll
                for (int e = 0; e < k_epc; e += 4) {
                    const float4 gv = *reinterpret_cast<const float4*>(&gall[m][k * k_epc + e]);
                    df[m] = fmaf(wf[e], gv.x,
                                 fmaf(wf[e + 1], gv.y, fmaf(wf[e + 2], gv.z, fmaf(wf[e + 3], gv.w, df[m]))));
                    dg[m] = fmaf(wg[e], gv.x,
                                 fmaf(wg[e + 1], gv.y, fmaf(wg[e + 2], gv.z, fmaf(wg[e + 3], gv.w, dg[m]))));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            hv[m] = (1.0f - tanhf(df[m])) * hv[m] + tanhf(dg[m]) * mv[m];
            sq[m] = hv[m] * hv[m];
            if (a.out_f32) a.out_f32[(static_cast<std::size_t>(g) * M + m) * k_h + c] = hv[m];
        }
    }

    block_sum_bcast<M, C::k_nw>(sq, red);
    if constexpr (UseCluster) {
#if __CUDA_ARCH__ >= 900
        if (t < Cl) {
            float r[4 * k_mq] = {};
#pragma unroll
            for (int m = 0; m < M; ++m) r[m] = sq[m];
#pragma unroll
            for (int q = 0; q < k_mq; ++q) {
                dsmem_st_async4(dsmem_remote(smem_addr(&ssall[rank][4 * q]), t),
                                make_float4(r[4 * q], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]),
                                dsmem_remote(mb_s, t));
            }
        }
        dsmem_mb_wait(mb_s);
#endif
    } else {
        if (t == 0) {
            float* ss_dst = a.ws_ss + (static_cast<std::size_t>(g) * Cl + rank) * M;
#pragma unroll
            for (int m = 0; m < M; ++m) ss_dst[m] = sq[m];
        }
        cg::this_grid().sync();
        const float* ss_src = a.ws_ss + static_cast<std::size_t>(g) * Cl * M;
        if (t < Cl * M) ssall[t / M][t % M] = __ldcg(ss_src + t);
        __syncthreads();
    }

    if (own) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float ss = 0.0f;
#pragma unroll
            for (int d = 0; d < Cl; ++d) ss += ssall[d][m];
            a.out_bf16[(static_cast<std::size_t>(g) * M + m) * k_h + c] =
                __float2bfloat16_rn(hv[m] * rsqrtf(ss / k_h + k_eps) * nw);
        }
    }
}

template <int M>
void launch_gates_m(int num_gates, const GateKernelArgs& a, gpu::GatesRouterPath mode, bool use_pdl,
                    Stream stream) {
    using C = GateCfg<k_cl>;
    const dim3 grid(static_cast<unsigned>(num_gates * k_cl));
    if (mode == gpu::GatesRouterPath::cluster_reduce) {
        launch_dense(gates_fused_kernel<k_cl, M, true>, grid, C::k_nt, C::k_smem, k_cl, false,
                     use_pdl, stream, a);
    } else {
        launch_dense(gates_fused_kernel<k_cl, M, false>, grid, C::k_nt, C::k_smem, 1, true,
                     use_pdl, stream, a);
    }
}

int pick_l2_blocks(int num_gates, int m, const Workspace& ws, const gpu::Facts& facts) {
    if (ws.counters == nullptr || ws.counter_bytes < dense_counter_bytes()) return 0;
    const auto fit = [&](int b) {
        const std::size_t ss_bytes =
            static_cast<std::size_t>(num_gates) * static_cast<std::size_t>(b) * m * sizeof(float);
        return facts.sms >= num_gates * b &&
               ws.scratch_bytes >= gates_down_bytes(m) + ss_bytes;
    };
    if (num_gates == 1 && fit(64)) return 64;
    if (fit(32)) return 32;
    if (fit(16)) return 16;
    return 0;
}

}  // namespace

WorkspaceBytes workspace_bytes(const gpu::Facts& facts, const gpu::Paths& paths, int max_m,
                               int experts) {
    (void)facts;
    (void)paths;
    SEPPIA_CHECK(max_m >= 1 && max_m <= k_max_batched_decode_m,
                 "dense::workspace_bytes: max_m must be in 1..64");
    SEPPIA_CHECK(experts > 0, "dense::workspace_bytes: experts must be positive");
    return WorkspaceBytes{dense_scratch_bytes(max_m, experts), dense_counter_bytes()};
}

void gates(const Gates& args, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    SEPPIA_CHECK(args.hidden == k_h, "dense::gates: requires hidden == 2304");
    SEPPIA_CHECK(args.num_gates >= 1 && args.num_gates <= k_max_gates &&
                     args.m >= 1 && args.m <= k_max_decode_m,
                 "dense::gates: num_gates in 1..3, m in 1..8");
    SEPPIA_CHECK(args.h && args.msg && args.w_down && args.w_forget && args.w_gain &&
                     args.norm_w && args.out_bf16,
                 "dense::gates: null argument");

    const gpu::GatesRouterPath mode = resolve_gates_router_mode(facts, paths);

    const int l2_b =
        (mode == gpu::GatesRouterPath::non_coop)
            ? pick_l2_blocks(args.num_gates, args.m, args.workspace, facts)
            : 0;

    const std::size_t need_scratch = gates_down_bytes(args.m) + gates_ss_bytes(args.m);
    if (mode != gpu::GatesRouterPath::cluster_reduce) {
        SEPPIA_CHECK(args.workspace.scratch != nullptr && args.workspace.scratch_bytes >= need_scratch,
                     "dense::gates: workspace.scratch too small");
    }

    auto* base = static_cast<uint8_t*>(args.workspace.scratch);
    GateKernelArgs a{};
    a.h = args.h;
    a.h_shared = args.h_shared;
    a.msg = args.msg;
    a.w_down = static_cast<const __nv_bfloat16*>(args.w_down);
    a.w_forget = static_cast<const __nv_bfloat16*>(args.w_forget);
    a.w_gain = static_cast<const __nv_bfloat16*>(args.w_gain);
    a.norm_w = args.norm_w;
    a.out_bf16 = static_cast<__nv_bfloat16*>(args.out_bf16);
    a.out_f32 = args.out_f32;
    a.ws_down = reinterpret_cast<float*>(base);
    a.ws_ss = reinterpret_cast<float*>(base + gates_down_bytes(args.m));
    a.zero_opaque = 0u;

    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    if (l2_b > 0) {
        detail::launch_gates_l2_fused(args, l2_b, use_pdl, stream);
        return;
    }
    dispatch_m(args.m, "dense::gates: m must be in 1..8", [&](auto mc) {
        launch_gates_m<decltype(mc)::value>(args.num_gates, a, mode, use_pdl, stream);
    });
}

}  // namespace seppia::kernels::dense
