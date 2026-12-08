#include "kernels/common/l2.cuh"
#include "kernels/gdn/gdn_device.cuh"

#include "core/cuda/check.h"
#include "core/cuda/device_cache.h"
#include "core/host/math.h"

#include <stdexcept>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_gate_threads = 256;
constexpr int k_warps = 8;
constexpr int k_threads = k_warps * 32;
constexpr int k_max_preload_tokens = 8;

__global__ void __launch_bounds__(k_gate_threads)
compute_gates_kernel(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                     const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                     int total, int v_heads, bool a_is_neg_exp, float* __restrict__ g_out,
                     float* __restrict__ beta_out) {
    const int idx = static_cast<int>(blockIdx.x) * k_gate_threads + static_cast<int>(threadIdx.x);
    if (idx >= total) return;
    const int h = idx % v_heads;
    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
    const float a_val = __bfloat162float(a[idx]) + dt_bias[h];
    g_out[idx] = neg_a * detail::softplus_f32(a_val);
    beta_out[idx] = detail::sigmoid_f32(__bfloat162float(b[idx]));
}

template <int k_head_dim>
struct VecTraits;

template <>
struct VecTraits<128> {
    using Vec = float4;
    static constexpr int k_elems = 4;

    __device__ __forceinline__ static Vec zero() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

    __device__ __forceinline__ static Vec load_f32(const float* p) {
        return *reinterpret_cast<const float4*>(p);
    }

    __device__ __forceinline__ static void store_f32(float* p, Vec v) {
        *reinterpret_cast<float4*>(p) = v;
    }

    __device__ __forceinline__ static void store_f32_stream(float* p, Vec v, uint64_t pol) {
        const uint4 u = make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z),
                                   __float_as_uint(v.w));
        l2::st16<l2::Evict::first>(reinterpret_cast<uint4*>(p), u, pol);
    }

    __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
        return detail::load_bf16x4(p);
    }

    __device__ __forceinline__ static float dot(Vec a, Vec b) { return detail::dot4(a, b); }

    __device__ __forceinline__ static Vec scale(Vec v, float s) {
        return make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    }

    __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
        return make_float4(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y), fmaf(a.z, b, c.z),
                           fmaf(a.w, b, c.w));
    }
};

template <>
struct VecTraits<64> {
    using Vec = float2;
    static constexpr int k_elems = 2;

    __device__ __forceinline__ static Vec zero() { return make_float2(0.0f, 0.0f); }

    __device__ __forceinline__ static Vec load_f32(const float* p) {
        return *reinterpret_cast<const float2*>(p);
    }

    __device__ __forceinline__ static void store_f32(float* p, Vec v) {
        *reinterpret_cast<float2*>(p) = v;
    }

    __device__ __forceinline__ static void store_f32_stream(float* p, Vec v, uint64_t) {
        *reinterpret_cast<float2*>(p) = v;
    }

    __device__ __forceinline__ static Vec load_bf16(const __nv_bfloat16* p) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
        return make_float2(bf16_lo_to_f32(u), bf16_hi_to_f32(u));
    }

    __device__ __forceinline__ static float dot(Vec a, Vec b) {
        return fmaf(a.x, b.x, a.y * b.y);
    }

    __device__ __forceinline__ static Vec scale(Vec v, float s) {
        return make_float2(v.x * s, v.y * s);
    }

    __device__ __forceinline__ static Vec fma(Vec a, float b, Vec c) {
        return make_float2(fmaf(a.x, b, c.x), fmaf(a.y, b, c.y));
    }
};

template <int k_head_dim, class OutT, bool k_tiled_heads, bool k_fused_gates, int k_smem_tokens>
__global__ void __launch_bounds__(k_threads, 4)
recurrent_step_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                      const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
                      const float* __restrict__ g, const float* __restrict__ beta,
                      const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
                      int ba_stride, const float* __restrict__ a_log,
                      const float* __restrict__ dt_bias, bool a_is_neg_exp, const float* state_in,
                      float* state_out, float* __restrict__ state_snapshots, OutT* __restrict__ out,
                      int k_heads, int v_heads, int v_per_k, int tokens, float eps,
                      int eff_commit) {
    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j = static_cast<int>(blockIdx.y) * k_warps + wid;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_layer_stride = static_cast<std::size_t>(v_heads) * state_head_stride;
    const std::size_t state_off =
        static_cast<std::size_t>(h) * state_head_stride + static_cast<std::size_t>(j) * k_head_dim +
        static_cast<std::size_t>(i0);

    Vec s = state_in ? V::load_f32(state_in + state_off) : V::zero();
    if (eff_commit == 0 && state_out) {
        V::store_f32(state_out + state_off, s);
    }

    __shared__ float smem_q[k_smem_tokens][k_head_dim];
    __shared__ float smem_k[k_smem_tokens][k_head_dim];
    __shared__ float smem_gb[k_smem_tokens][2];

    if constexpr (k_smem_tokens > 1) {
        const uint64_t spol = l2::policy<l2::Evict::first>();
        if (wid < tokens) {
            const int t = wid;
            const Vec qv = V::load_bf16(q + static_cast<std::size_t>(t) * q_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv_q = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
            V::store_f32(smem_q[t] + i0, V::scale(qv, inv_q));

            const Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * k_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv_k = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            V::store_f32(smem_k[t] + i0, V::scale(kv, inv_k));

            if (lane == 0) {
                if constexpr (k_fused_gates) {
                    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
                    const float dt_b = dt_bias[h];
                    const std::size_t gh = static_cast<std::size_t>(t) * ba_stride + h;
                    const float g_val =
                        neg_a * detail::softplus_f32(__bfloat162float(__ldg(a + gh)) + dt_b);
                    smem_gb[t][0] = expf(g_val);
                    smem_gb[t][1] = detail::sigmoid_f32(__bfloat162float(__ldg(b + gh)));
                } else {
                    const std::size_t gh = static_cast<std::size_t>(t) * v_heads + h;
                    smem_gb[t][0] = expf(__ldg(g + gh));
                    smem_gb[t][1] = __ldg(beta + gh);
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < tokens; ++t) {
            const Vec qv = V::load_f32(smem_q[t] + i0);
            const Vec kv = V::load_f32(smem_k[t] + i0);
            const float decay = smem_gb[t][0];
            const float beta_t = smem_gb[t][1];

            s = V::scale(s, decay);
            const float kv_mem = warp_reduce_sum(V::dot(s, kv));
            const float v_val = __bfloat162float(
                __ldg(v + static_cast<std::size_t>(t) * v_stride +
                      static_cast<std::size_t>(h) * k_head_dim + j));
            const float delta = (v_val - kv_mem) * beta_t;
            s = V::fma(kv, delta, s);

            const float o_val = warp_reduce_sum(V::dot(s, qv));
            if (lane == 0) {
                const std::size_t out_off =
                    (static_cast<std::size_t>(t) * v_heads + h) * k_head_dim + j;
                detail::store_out<OutT>(out + out_off, o_val);
            }

            if (state_snapshots) {
                V::store_f32_stream(state_snapshots +
                                        static_cast<std::size_t>(t) * state_layer_stride +
                                        state_off,
                                    s, spol);
            }
            if (t + 1 == eff_commit && state_out) {
                V::store_f32(state_out + state_off, s);
            }
        }
        return;
    }

    const float neg_a =
        (k_fused_gates && wid == 2 && lane == 0) ? (a_is_neg_exp ? a_log[h] : -expf(a_log[h])) : 0.0f;
    const float dt_b = (k_fused_gates && wid == 2 && lane == 0) ? dt_bias[h] : 0.0f;

    for (int t = 0; t < tokens; ++t) {
        if (wid == 0) {
            const Vec qv = V::load_bf16(q + static_cast<std::size_t>(t) * q_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
            V::store_f32(smem_q[0] + i0, V::scale(qv, inv));
        } else if (wid == 1) {
            const Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * k_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            V::store_f32(smem_k[0] + i0, V::scale(kv, inv));
        } else if (wid == 2 && lane == 0) {
            if constexpr (k_fused_gates) {
                const std::size_t gh = static_cast<std::size_t>(t) * ba_stride + h;
                const float g_val =
                    neg_a * detail::softplus_f32(__bfloat162float(__ldg(a + gh)) + dt_b);
                smem_gb[0][0] = expf(g_val);
                smem_gb[0][1] = detail::sigmoid_f32(__bfloat162float(__ldg(b + gh)));
            } else {
                const std::size_t gh = static_cast<std::size_t>(t) * v_heads + h;
                smem_gb[0][0] = expf(__ldg(g + gh));
                smem_gb[0][1] = __ldg(beta + gh);
            }
        }
        __syncthreads();

        const Vec qv = V::load_f32(smem_q[0] + i0);
        const Vec kv = V::load_f32(smem_k[0] + i0);
        const float decay = smem_gb[0][0];
        const float beta_t = smem_gb[0][1];

        s = V::scale(s, decay);
        const float kv_mem = warp_reduce_sum(V::dot(s, kv));
        const float v_val = __bfloat162float(
            __ldg(v + static_cast<std::size_t>(t) * v_stride +
                  static_cast<std::size_t>(h) * k_head_dim + j));
        const float delta = (v_val - kv_mem) * beta_t;
        s = V::fma(kv, delta, s);

        const float o_val = warp_reduce_sum(V::dot(s, qv));
        if (lane == 0) {
            const std::size_t out_off =
                (static_cast<std::size_t>(t) * v_heads + h) * k_head_dim + j;
            detail::store_out<OutT>(out + out_off, o_val);
        }

        if (state_snapshots) {
            const uint64_t spol = l2::policy<l2::Evict::first>();
            V::store_f32_stream(state_snapshots +
                                    static_cast<std::size_t>(t) * state_layer_stride + state_off,
                                s, spol);
        }
        if (t + 1 == eff_commit && state_out) {
            V::store_f32(state_out + state_off, s);
        }
        if (t + 1 < tokens) __syncthreads();
    }
}

template <int k_head_dim, class OutT, bool k_tiled_heads, bool k_fused_gates>
void dispatch_recurrent_kernel(dim3 grid, const Shape& shape, const __nv_bfloat16* q,
                               const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                               int k_stride, int v_stride, const float* g, const float* beta,
                               const __nv_bfloat16* a, const __nv_bfloat16* b, int ba_stride,
                               const float* a_log, const float* dt_bias, bool a_is_neg_exp,
                               const float* state_in, float* state_out, float* state_snapshots,
                               OutT* out, int tokens, int eff_commit, cudaStream_t stream) {
    if (tokens > 1 && tokens <= k_max_preload_tokens) {
        auto* fn =
            recurrent_step_kernel<k_head_dim, OutT, k_tiled_heads, k_fused_gates,
                                  k_max_preload_tokens>;
        static cuda::DeviceCache<bool> carveout_preload;
        (void)carveout_preload.get([fn] {
            CUDA_CHECK(cudaFuncSetAttribute(
                fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared));
            return true;
        });
        fn<<<grid, k_threads, 0, stream>>>(q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
                                           ba_stride, a_log, dt_bias, a_is_neg_exp, state_in,
                                           state_out, state_snapshots, out, shape.k_heads,
                                           shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps,
                                           eff_commit);
    } else {
        recurrent_step_kernel<k_head_dim, OutT, k_tiled_heads, k_fused_gates, 1>
            <<<grid, k_threads, 0, stream>>>(q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
                                             ba_stride, a_log, dt_bias, a_is_neg_exp, state_in,
                                             state_out, state_snapshots, out, shape.k_heads,
                                             shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps,
                                             eff_commit);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class OutT, bool k_fused_gates>
void launch_recurrent(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                      const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                      const float* g, const float* beta, const __nv_bfloat16* a,
                      const __nv_bfloat16* b, int ba_stride, const float* a_log,
                      const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                      float* state_out, OutT* out, int tokens, cudaStream_t stream,
                      float* state_snapshots, int commit_tokens) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (commit_tokens > tokens) {
        throw std::invalid_argument("gdn::recurrent_step: commit_tokens exceeds tokens");
    }
    if (tokens == 0) return;
    if constexpr (k_fused_gates) {
        if (!a || !b || !a_log || !dt_bias) {
            throw std::invalid_argument("gdn::recurrent_step_fused: null gate pointer");
        }
    } else {
        if (!g || !beta) {
            throw std::invalid_argument("gdn::recurrent_step: null g or beta pointer");
        }
    }

    const int eff_ba_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    const int eff_commit = commit_tokens < 0 ? tokens : commit_tokens;
    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_warps));
    const bool tiled = (shape.head_map == HeadMap::tiled);

    if (shape.head_dim == 128) {
        if (tiled) {
            dispatch_recurrent_kernel<128, OutT, true, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
                a_log, dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, stream);
        } else {
            dispatch_recurrent_kernel<128, OutT, false, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
                a_log, dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, stream);
        }
    } else {
        if (tiled) {
            dispatch_recurrent_kernel<64, OutT, true, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
                a_log, dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, stream);
        } else {
            dispatch_recurrent_kernel<64, OutT, false, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
                a_log, dt_bias, a_is_neg_exp, state_in, state_out, state_snapshots, out, tokens,
                eff_commit, stream);
        }
    }
}

template <int k_head_dim, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 4)
commit_replay_ssm_kernel(float* const* __restrict__ states_dev,
                         const __nv_bfloat16* const* __restrict__ conv_out_dev,
                         const __nv_bfloat16* const* __restrict__ a_dev,
                         const __nv_bfloat16* const* __restrict__ b_dev,
                         const float* const* __restrict__ a_log_dev,
                         const float* const* __restrict__ dt_bias_dev,
                         const int32_t* __restrict__ ba_stride_dev, int k_heads, int v_per_k,
                         int key_dim, int qkv_dim, int ba_stride, float eps, bool a_is_neg_exp,
                         int commit_len, const int32_t* __restrict__ commit_len_dev) {
    const int clen = commit_len_dev ? *commit_len_dev : commit_len;
    if (clen <= 0) return;

    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j = static_cast<int>(blockIdx.y) * k_warps + wid;
    const int i0 = lane * k_elems;
    const int layer = static_cast<int>(blockIdx.z);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_off =
        static_cast<std::size_t>(h) * state_head_stride + static_cast<std::size_t>(j) * k_head_dim +
        static_cast<std::size_t>(i0);

    float* const state_ptr = states_dev[layer] + state_off;
    const __nv_bfloat16* const conv_out = conv_out_dev[layer];
    const __nv_bfloat16* const k = conv_out + key_dim;
    const __nv_bfloat16* const v = conv_out + 2 * key_dim;
    const __nv_bfloat16* const a = a_dev[layer];
    const __nv_bfloat16* const b = b_dev[layer];
    const float* const a_log = a_log_dev[layer];
    const float* const dt_bias = dt_bias_dev[layer];
    const int layer_ba_stride = ba_stride_dev ? ba_stride_dev[layer] : ba_stride;

    Vec s = V::load_f32(state_ptr);

    __shared__ alignas(16) float smem_k[k_max_preload_tokens][k_head_dim];
    __shared__ float smem_gb[k_max_preload_tokens][2];

    for (int t0 = 0; t0 < clen; t0 += k_max_preload_tokens) {
        const int chunk =
            (clen - t0 < k_max_preload_tokens) ? (clen - t0) : k_max_preload_tokens;
        if (wid < chunk) {
            const int t = t0 + wid;
            const Vec kv = V::load_bf16(k + static_cast<std::size_t>(t) * qkv_dim +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv_k = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            V::store_f32(smem_k[wid] + i0, V::scale(kv, inv_k));

            if (lane == 0) {
                const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
                const float dt_b = dt_bias[h];
                const std::size_t gh = static_cast<std::size_t>(t) * layer_ba_stride + h;
                const float g_val =
                    neg_a * detail::softplus_f32(__bfloat162float(__ldg(a + gh)) + dt_b);
                smem_gb[wid][0] = expf(g_val);
                smem_gb[wid][1] = detail::sigmoid_f32(__bfloat162float(__ldg(b + gh)));
            }
        }
        __syncthreads();

        for (int u = 0; u < chunk; ++u) {
            const int t = t0 + u;
            const Vec kv = V::load_f32(smem_k[u] + i0);
            const float decay = smem_gb[u][0];
            const float beta_t = smem_gb[u][1];

            s = V::scale(s, decay);
            const float kv_mem = warp_reduce_sum(V::dot(s, kv));
            const float v_val = __bfloat162float(
                __ldg(v + static_cast<std::size_t>(t) * qkv_dim +
                      static_cast<std::size_t>(h) * k_head_dim + j));
            const float delta = (v_val - kv_mem) * beta_t;
            s = V::fma(kv, delta, s);
        }
        if (t0 + chunk < clen) __syncthreads();
    }

    V::store_f32(state_ptr, s);
}

template <int k_head_dim, bool k_tiled_heads>
void launch_commit_replay_kernel(dim3 grid, const ReplayCommitParams& params, int eff_ba_stride,
                                 int commit_len, const int32_t* commit_len_dev,
                                 cudaStream_t stream) {
    commit_replay_ssm_kernel<k_head_dim, k_tiled_heads><<<grid, k_threads, 0, stream>>>(
        params.states_dev, params.conv_out_dev, params.a_dev, params.b_dev, params.a_log_dev,
        params.dt_bias_dev, params.ba_stride_dev, params.shape.k_heads, params.shape.v_per_k(),
        params.shape.key_dim(), params.shape.qkv_dim(), eff_ba_stride, params.shape.rms_eps,
        params.a_is_neg_exp, commit_len, commit_len_dev);
    CUDA_CHECK(cudaGetLastError());
}

template <int k_head_dim, class OutT, bool k_tiled_heads, bool k_fused_gates, int k_smem_tokens>
__global__ void __launch_bounds__(k_threads, 4)
recurrent_step_batched_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, int q_stride, int k_stride, int v_stride,
    const float* __restrict__ g, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, int ba_stride,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* __restrict__ slots_dev,
    const BatchLaneControl* __restrict__ lanes_dev, OutT* __restrict__ out, int k_heads,
    int v_heads, int v_per_k, int m_stride, float eps, bool update_state) {
    if constexpr (k_fused_gates) {
        (void)g;
        (void)beta;
    } else {
        (void)a;
        (void)b;
        (void)ba_stride;
        (void)a_log;
        (void)dt_bias;
        (void)a_is_neg_exp;
    }

    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j = static_cast<int>(blockIdx.y) * k_warps + wid;
    const int batch_idx = static_cast<int>(blockIdx.z);

    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    OutT* const out_lane =
        out + row_base * static_cast<std::size_t>(v_heads) * static_cast<std::size_t>(k_head_dim);

    if (!lane_ctrl.active) {
        if (lane == 0) {
            for (int r = 0; r < m_stride; ++r) {
                const std::size_t out_off =
                    (static_cast<std::size_t>(r) * v_heads + h) * k_head_dim + j;
                detail::store_out<OutT>(out_lane + out_off, 0.0f);
            }
        }
        return;
    }

    const int valid =
        lane_ctrl.m_valid < 0 ? 0 : (lane_ctrl.m_valid > m_stride ? m_stride : lane_ctrl.m_valid);
    if (valid == 0) {
        if (lane == 0) {
            for (int r = 0; r < m_stride; ++r) {
                const std::size_t out_off =
                    (static_cast<std::size_t>(r) * v_heads + h) * k_head_dim + j;
                detail::store_out<OutT>(out_lane + out_off, 0.0f);
            }
        }
        return;
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int i0 = lane * k_elems;

    const __nv_bfloat16* const q_lane = q + row_base * static_cast<std::size_t>(q_stride);
    const __nv_bfloat16* const k_lane = k + row_base * static_cast<std::size_t>(k_stride);
    const __nv_bfloat16* const v_lane = v + row_base * static_cast<std::size_t>(v_stride);

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_off =
        static_cast<std::size_t>(h) * state_head_stride + static_cast<std::size_t>(j) * k_head_dim +
        static_cast<std::size_t>(i0);

    float* const rec_state = slots_dev[lane_ctrl.phys_slot].rec_state;
    Vec s = rec_state ? V::load_f32(rec_state + state_off) : V::zero();

    __shared__ float smem_q[k_smem_tokens][k_head_dim];
    __shared__ float smem_k[k_smem_tokens][k_head_dim];
    __shared__ float smem_gb[k_smem_tokens][2];

    if constexpr (k_smem_tokens > 1) {
        if (wid < valid) {
            const int t = wid;
            const Vec qv = V::load_bf16(q_lane + static_cast<std::size_t>(t) * q_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv_q = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
            V::store_f32(smem_q[t] + i0, V::scale(qv, inv_q));

            const Vec kv = V::load_bf16(k_lane + static_cast<std::size_t>(t) * k_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv_k = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            V::store_f32(smem_k[t] + i0, V::scale(kv, inv_k));

            if (lane == 0) {
                if constexpr (k_fused_gates) {
                    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
                    const float dt_b = dt_bias[h];
                    const std::size_t gh = (row_base + static_cast<std::size_t>(t)) * ba_stride + h;
                    const float g_val =
                        neg_a * detail::softplus_f32(__bfloat162float(__ldg(a + gh)) + dt_b);
                    smem_gb[t][0] = expf(g_val);
                    smem_gb[t][1] = detail::sigmoid_f32(__bfloat162float(__ldg(b + gh)));
                } else {
                    const std::size_t gh = (row_base + static_cast<std::size_t>(t)) * v_heads + h;
                    smem_gb[t][0] = expf(__ldg(g + gh));
                    smem_gb[t][1] = __ldg(beta + gh);
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < valid; ++t) {
            const Vec qv = V::load_f32(smem_q[t] + i0);
            const Vec kv = V::load_f32(smem_k[t] + i0);
            const float decay = smem_gb[t][0];
            const float beta_t = smem_gb[t][1];

            s = V::scale(s, decay);
            const float kv_mem = warp_reduce_sum(V::dot(s, kv));
            const float v_val = __bfloat162float(
                __ldg(v_lane + static_cast<std::size_t>(t) * v_stride +
                      static_cast<std::size_t>(h) * k_head_dim + j));
            const float delta = (v_val - kv_mem) * beta_t;
            s = V::fma(kv, delta, s);

            const float o_val = warp_reduce_sum(V::dot(s, qv));
            if (lane == 0) {
                const std::size_t out_off =
                    (static_cast<std::size_t>(t) * v_heads + h) * k_head_dim + j;
                detail::store_out<OutT>(out_lane + out_off, o_val);
            }
        }
    } else {
        float neg_a = 0.0f;
        float dt_b = 0.0f;
        if constexpr (k_fused_gates) {
            if (wid == 2 && lane == 0) {
                neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
                dt_b = dt_bias[h];
            }
        }

        for (int t = 0; t < valid; ++t) {
            if (wid == 0) {
                const Vec qv = V::load_bf16(q_lane + static_cast<std::size_t>(t) * q_stride +
                                            static_cast<std::size_t>(hk) * k_head_dim + i0);
                const float inv = rsqrtf(warp_reduce_sum(V::dot(qv, qv)) + eps) * inv_sqrt_d;
                V::store_f32(smem_q[0] + i0, V::scale(qv, inv));
            } else if (wid == 1) {
                const Vec kv = V::load_bf16(k_lane + static_cast<std::size_t>(t) * k_stride +
                                            static_cast<std::size_t>(hk) * k_head_dim + i0);
                const float inv = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
                V::store_f32(smem_k[0] + i0, V::scale(kv, inv));
            } else if (wid == 2 && lane == 0) {
                if constexpr (k_fused_gates) {
                    const std::size_t gh = (row_base + static_cast<std::size_t>(t)) * ba_stride + h;
                    const float g_val =
                        neg_a * detail::softplus_f32(__bfloat162float(__ldg(a + gh)) + dt_b);
                    smem_gb[0][0] = expf(g_val);
                    smem_gb[0][1] = detail::sigmoid_f32(__bfloat162float(__ldg(b + gh)));
                } else {
                    const std::size_t gh = (row_base + static_cast<std::size_t>(t)) * v_heads + h;
                    smem_gb[0][0] = expf(__ldg(g + gh));
                    smem_gb[0][1] = __ldg(beta + gh);
                }
            }
            __syncthreads();

            const Vec qv = V::load_f32(smem_q[0] + i0);
            const Vec kv = V::load_f32(smem_k[0] + i0);
            const float decay = smem_gb[0][0];
            const float beta_t = smem_gb[0][1];

            s = V::scale(s, decay);
            const float kv_mem = warp_reduce_sum(V::dot(s, kv));
            const float v_val = __bfloat162float(
                __ldg(v_lane + static_cast<std::size_t>(t) * v_stride +
                      static_cast<std::size_t>(h) * k_head_dim + j));
            const float delta = (v_val - kv_mem) * beta_t;
            s = V::fma(kv, delta, s);

            const float o_val = warp_reduce_sum(V::dot(s, qv));
            if (lane == 0) {
                const std::size_t out_off =
                    (static_cast<std::size_t>(t) * v_heads + h) * k_head_dim + j;
                detail::store_out<OutT>(out_lane + out_off, o_val);
            }
            if (t + 1 < valid) __syncthreads();
        }
    }

    if (lane == 0) {
        for (int r = valid; r < m_stride; ++r) {
            const std::size_t out_off =
                (static_cast<std::size_t>(r) * v_heads + h) * k_head_dim + j;
            detail::store_out<OutT>(out_lane + out_off, 0.0f);
        }
    }

    if (update_state && rec_state) {
        V::store_f32(rec_state + state_off, s);
    }
}

template <int k_head_dim, class OutT, bool k_tiled_heads, bool k_fused_gates>
void dispatch_recurrent_batched_kernel(
    dim3 grid, const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
    const float* beta, const __nv_bfloat16* a, const __nv_bfloat16* b, int ba_stride,
    const float* a_log, const float* dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev, OutT* out, int m_stride,
    bool update_state, cudaStream_t stream) {
    if (m_stride > 1 && m_stride <= k_max_preload_tokens) {
        recurrent_step_batched_kernel<k_head_dim, OutT, k_tiled_heads, k_fused_gates,
                                      k_max_preload_tokens><<<grid, k_threads, 0, stream>>>(
            q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, ba_stride, a_log, dt_bias,
            a_is_neg_exp, slots_dev, lanes_dev, out, shape.k_heads, shape.v_heads,
            shape.v_per_k(), m_stride, shape.rms_eps, update_state);
    } else {
        recurrent_step_batched_kernel<k_head_dim, OutT, k_tiled_heads, k_fused_gates, 1>
            <<<grid, k_threads, 0, stream>>>(q, k, v, q_stride, k_stride, v_stride, g, beta, a, b,
                                             ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev,
                                             lanes_dev, out, shape.k_heads, shape.v_heads,
                                             shape.v_per_k(), m_stride, shape.rms_eps,
                                             update_state);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class OutT, bool k_fused_gates>
void launch_recurrent_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                              const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                              const float* g, const float* beta, const __nv_bfloat16* a,
                              const __nv_bfloat16* b, int ba_stride, const float* a_log,
                              const float* dt_bias, bool a_is_neg_exp,
                              const BatchSlotPointers* slots_dev,
                              const BatchLaneControl* lanes_dev, OutT* out, int b_bucket,
                              int m_stride, cudaStream_t stream, bool update_state) {
    if (b_bucket < 0 || m_stride <= 0) {
        throw std::invalid_argument("gdn::recurrent_step_batched: invalid batch or stride");
    }
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out,
                                 b_bucket * m_stride);
    if (b_bucket == 0) return;
    if (!slots_dev || !lanes_dev) {
        throw std::invalid_argument("gdn::recurrent_step_batched: null slots or lanes pointer");
    }
    if constexpr (k_fused_gates) {
        if (!a || !b || !a_log || !dt_bias) {
            throw std::invalid_argument("gdn::recurrent_step_batched: null gate pointer");
        }
    } else {
        if (!g || !beta) {
            throw std::invalid_argument("gdn::recurrent_step_batched: null g or beta pointer");
        }
    }

    const int eff_ba_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    if constexpr (k_fused_gates) {
        if (eff_ba_stride < shape.v_heads) {
            throw std::invalid_argument(
                "gdn::recurrent_step_batched: ba_stride smaller than v_heads");
        }
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_warps),
                    static_cast<unsigned>(b_bucket));
    const bool tiled = (shape.head_map == HeadMap::tiled);

    if (shape.head_dim == 128) {
        if (tiled) {
            dispatch_recurrent_batched_kernel<128, OutT, true, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
                a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out, m_stride, update_state,
                stream);
        } else {
            dispatch_recurrent_batched_kernel<128, OutT, false, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
                a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out, m_stride, update_state,
                stream);
        }
    } else {
        if (tiled) {
            dispatch_recurrent_batched_kernel<64, OutT, true, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
                a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out, m_stride, update_state,
                stream);
        } else {
            dispatch_recurrent_batched_kernel<64, OutT, false, k_fused_gates>(
                grid, shape, q, k, v, q_stride, k_stride, v_stride, g, beta, a, b, eff_ba_stride,
                a_log, dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out, m_stride, update_state,
                stream);
        }
    }
}

template <int k_head_dim, bool k_tiled_heads, bool k_fused_gates>
__global__ void __launch_bounds__(k_threads, 4)
commit_replay_batched_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v, int k_stride,
    int v_stride, const float* __restrict__ g, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, int ba_stride,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* __restrict__ slots_dev,
    const BatchLaneControl* __restrict__ lanes_dev,
    const int32_t* __restrict__ accepted_idx_dev, int k_heads, int v_heads, int v_per_k,
    int m_stride, float eps) {
    if constexpr (k_fused_gates) {
        (void)g;
        (void)beta;
        (void)v_heads;
    } else {
        (void)a;
        (void)b;
        (void)ba_stride;
        (void)a_log;
        (void)dt_bias;
        (void)a_is_neg_exp;
    }

    const int batch_idx = static_cast<int>(blockIdx.z);
    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    if (!lane_ctrl.active) return;

    const int acc = accepted_idx_dev ? accepted_idx_dev[batch_idx] : lane_ctrl.accepted_idx;
    if (acc < 0) return;

    float* const rec_state = slots_dev[lane_ctrl.phys_slot].rec_state;
    if (!rec_state) return;

    const int last_idx = acc < (m_stride - 1) ? acc : (m_stride - 1);
    const int clen = last_idx + 1;

    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j = static_cast<int>(blockIdx.y) * k_warps + wid;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_off =
        static_cast<std::size_t>(h) * state_head_stride + static_cast<std::size_t>(j) * k_head_dim +
        static_cast<std::size_t>(i0);

    float* const state_ptr = rec_state + state_off;
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);

    Vec s = V::load_f32(state_ptr);

    __shared__ alignas(16) float smem_k[k_max_preload_tokens][k_head_dim];
    __shared__ float smem_gb[k_max_preload_tokens][2];

    for (int t0 = 0; t0 < clen; t0 += k_max_preload_tokens) {
        const int chunk =
            (clen - t0 < k_max_preload_tokens) ? (clen - t0) : k_max_preload_tokens;
        if (wid < chunk) {
            const std::size_t row = row_base + static_cast<std::size_t>(t0 + wid);
            const Vec kv = V::load_bf16(k + row * k_stride +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv_k = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            V::store_f32(smem_k[wid] + i0, V::scale(kv, inv_k));

            if (lane == 0) {
                if constexpr (k_fused_gates) {
                    const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
                    const float dt_b = dt_bias[h];
                    const std::size_t gh = row * ba_stride + h;
                    const float g_val =
                        neg_a * detail::softplus_f32(__bfloat162float(__ldg(a + gh)) + dt_b);
                    smem_gb[wid][0] = expf(g_val);
                    smem_gb[wid][1] = detail::sigmoid_f32(__bfloat162float(__ldg(b + gh)));
                } else {
                    const std::size_t gh = row * v_heads + h;
                    smem_gb[wid][0] = expf(__ldg(g + gh));
                    smem_gb[wid][1] = __ldg(beta + gh);
                }
            }
        }
        __syncthreads();

        for (int u = 0; u < chunk; ++u) {
            const std::size_t row = row_base + static_cast<std::size_t>(t0 + u);
            const Vec kv = V::load_f32(smem_k[u] + i0);
            const float decay = smem_gb[u][0];
            const float beta_t = smem_gb[u][1];

            s = V::scale(s, decay);
            const float kv_mem = warp_reduce_sum(V::dot(s, kv));
            const float v_val = __bfloat162float(
                __ldg(v + row * v_stride + static_cast<std::size_t>(h) * k_head_dim + j));
            const float delta = (v_val - kv_mem) * beta_t;
            s = V::fma(kv, delta, s);
        }
        if (t0 + chunk < clen) __syncthreads();
    }

    V::store_f32(state_ptr, s);
}

template <bool k_fused_gates>
void launch_commit_replay_single_batched(
    const Shape& shape, const __nv_bfloat16* k, const __nv_bfloat16* v, int k_stride, int v_stride,
    const float* g, const float* beta, const __nv_bfloat16* a, const __nv_bfloat16* b,
    int ba_stride, const float* a_log, const float* dt_bias, bool a_is_neg_exp,
    const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev, int b_bucket,
    int m_stride, cudaStream_t stream, const int32_t* accepted_idx_dev) {
    if (b_bucket < 0 || m_stride <= 0) {
        throw std::invalid_argument("gdn::commit_replay_batched: invalid batch or stride");
    }
    detail::validate_delta_shape(shape, k, k, v, k_stride, k_stride, v_stride, slots_dev,
                                 b_bucket * m_stride);
    if (b_bucket == 0) return;
    if (!lanes_dev) {
        throw std::invalid_argument("gdn::commit_replay_batched: null lanes_dev pointer");
    }
    if constexpr (k_fused_gates) {
        if (!a || !b || !a_log || !dt_bias) {
            throw std::invalid_argument("gdn::commit_replay_batched: null gate pointer");
        }
    } else {
        if (!g || !beta) {
            throw std::invalid_argument("gdn::commit_replay_batched: null g or beta pointer");
        }
    }

    const int eff_ba_stride = ba_stride > 0 ? ba_stride : shape.v_heads;
    if constexpr (k_fused_gates) {
        if (eff_ba_stride < shape.v_heads) {
            throw std::invalid_argument(
                "gdn::commit_replay_batched: ba_stride smaller than v_heads");
        }
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(shape.head_dim / k_warps),
                    static_cast<unsigned>(b_bucket));
    const bool tiled = (shape.head_map == HeadMap::tiled);

    if (shape.head_dim == 128) {
        if (tiled) {
            commit_replay_batched_kernel<128, true, k_fused_gates><<<grid, k_threads, 0, stream>>>(
                k, v, k_stride, v_stride, g, beta, a, b, eff_ba_stride, a_log, dt_bias,
                a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev, shape.k_heads, shape.v_heads,
                shape.v_per_k(), m_stride, shape.rms_eps);
        } else {
            commit_replay_batched_kernel<128, false, k_fused_gates><<<grid, k_threads, 0, stream>>>(
                k, v, k_stride, v_stride, g, beta, a, b, eff_ba_stride, a_log, dt_bias,
                a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev, shape.k_heads, shape.v_heads,
                shape.v_per_k(), m_stride, shape.rms_eps);
        }
    } else {
        if (tiled) {
            commit_replay_batched_kernel<64, true, k_fused_gates><<<grid, k_threads, 0, stream>>>(
                k, v, k_stride, v_stride, g, beta, a, b, eff_ba_stride, a_log, dt_bias,
                a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev, shape.k_heads, shape.v_heads,
                shape.v_per_k(), m_stride, shape.rms_eps);
        } else {
            commit_replay_batched_kernel<64, false, k_fused_gates><<<grid, k_threads, 0, stream>>>(
                k, v, k_stride, v_stride, g, beta, a, b, eff_ba_stride, a_log, dt_bias,
                a_is_neg_exp, slots_dev, lanes_dev, accepted_idx_dev, shape.k_heads, shape.v_heads,
                shape.v_per_k(), m_stride, shape.rms_eps);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int k_head_dim, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 4)
commit_replay_multi_batched_kernel(const BatchSlotPointers* const* __restrict__ slots_dev,
                                   const BatchLaneControl* __restrict__ lanes_dev,
                                   const int32_t* __restrict__ accepted_idx_dev,
                                   const __nv_bfloat16* const* __restrict__ conv_out_dev,
                                   const __nv_bfloat16* const* __restrict__ a_dev,
                                   const __nv_bfloat16* const* __restrict__ b_dev,
                                   const float* const* __restrict__ a_log_dev,
                                   const float* const* __restrict__ dt_bias_dev,
                                   const int32_t* __restrict__ ba_stride_dev, int b_bucket,
                                   int m_stride, int k_heads, int v_per_k, int key_dim,
                                   int qkv_dim, int ba_stride, float eps, bool a_is_neg_exp) {
    const int zb = static_cast<int>(blockIdx.z);
    const int layer = zb / b_bucket;
    const int batch_idx = zb - layer * b_bucket;

    const BatchLaneControl lane_ctrl = lanes_dev[batch_idx];
    if (!lane_ctrl.active) return;

    const int acc = accepted_idx_dev ? accepted_idx_dev[batch_idx] : lane_ctrl.accepted_idx;
    if (acc < 0) return;

    const BatchSlotPointers* const layer_slots = slots_dev[layer];
    if (!layer_slots) return;
    float* const rec_state = layer_slots[lane_ctrl.phys_slot].rec_state;
    if (!rec_state) return;

    const int last_idx = acc < (m_stride - 1) ? acc : (m_stride - 1);
    const int clen = last_idx + 1;

    using V = VecTraits<k_head_dim>;
    using Vec = typename V::Vec;
    constexpr int k_elems = V::k_elems;

    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int j = static_cast<int>(blockIdx.y) * k_warps + wid;
    const int i0 = lane * k_elems;

    const std::size_t state_head_stride =
        static_cast<std::size_t>(k_head_dim) * static_cast<std::size_t>(k_head_dim);
    const std::size_t state_off =
        static_cast<std::size_t>(h) * state_head_stride + static_cast<std::size_t>(j) * k_head_dim +
        static_cast<std::size_t>(i0);

    float* const state_ptr = rec_state + state_off;
    const std::size_t row_base =
        static_cast<std::size_t>(batch_idx) * static_cast<std::size_t>(m_stride);
    const __nv_bfloat16* const conv_out = conv_out_dev[layer];
    const __nv_bfloat16* const k = conv_out + key_dim;
    const __nv_bfloat16* const v = conv_out + 2 * key_dim;
    const __nv_bfloat16* const a = a_dev[layer];
    const __nv_bfloat16* const b = b_dev[layer];
    const float* const a_log = a_log_dev[layer];
    const float* const dt_bias = dt_bias_dev[layer];
    const int layer_ba_stride = ba_stride_dev ? ba_stride_dev[layer] : ba_stride;

    Vec s = V::load_f32(state_ptr);

    __shared__ alignas(16) float smem_k[k_max_preload_tokens][k_head_dim];
    __shared__ float smem_gb[k_max_preload_tokens][2];

    for (int t0 = 0; t0 < clen; t0 += k_max_preload_tokens) {
        const int chunk =
            (clen - t0 < k_max_preload_tokens) ? (clen - t0) : k_max_preload_tokens;
        if (wid < chunk) {
            const std::size_t row = row_base + static_cast<std::size_t>(t0 + wid);
            const Vec kv = V::load_bf16(k + row * qkv_dim +
                                        static_cast<std::size_t>(hk) * k_head_dim + i0);
            const float inv_k = rsqrtf(warp_reduce_sum(V::dot(kv, kv)) + eps);
            V::store_f32(smem_k[wid] + i0, V::scale(kv, inv_k));

            if (lane == 0) {
                const float neg_a = a_is_neg_exp ? a_log[h] : -expf(a_log[h]);
                const float dt_b = dt_bias[h];
                const std::size_t gh = row * layer_ba_stride + h;
                const float g_val =
                    neg_a * detail::softplus_f32(__bfloat162float(__ldg(a + gh)) + dt_b);
                smem_gb[wid][0] = expf(g_val);
                smem_gb[wid][1] = detail::sigmoid_f32(__bfloat162float(__ldg(b + gh)));
            }
        }
        __syncthreads();

        for (int u = 0; u < chunk; ++u) {
            const std::size_t row = row_base + static_cast<std::size_t>(t0 + u);
            const Vec kv = V::load_f32(smem_k[u] + i0);
            const float decay = smem_gb[u][0];
            const float beta_t = smem_gb[u][1];

            s = V::scale(s, decay);
            const float kv_mem = warp_reduce_sum(V::dot(s, kv));
            const float v_val = __bfloat162float(
                __ldg(v + row * qkv_dim + static_cast<std::size_t>(h) * k_head_dim + j));
            const float delta = (v_val - kv_mem) * beta_t;
            s = V::fma(kv, delta, s);
        }
        if (t0 + chunk < clen) __syncthreads();
    }

    V::store_f32(state_ptr, s);
}

__global__ void __launch_bounds__(k_threads)
commit_conv_snap_multi_batched_kernel(const BatchSlotPointers* const* __restrict__ slots_dev,
                                      const BatchLaneControl* __restrict__ lanes_dev,
                                      const int32_t* __restrict__ accepted_idx_dev, int m_stride,
                                      std::size_t state_elems) {
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * k_threads + static_cast<std::size_t>(threadIdx.x);
    if (idx >= state_elems) return;

    const int b = static_cast<int>(blockIdx.y);
    const BatchLaneControl lane = lanes_dev[b];
    if (!lane.active) return;

    const int acc = accepted_idx_dev ? accepted_idx_dev[b] : lane.accepted_idx;
    if (acc < 0) return;

    const BatchSlotPointers* const layer_slots = slots_dev[blockIdx.z];
    if (!layer_slots) return;
    const BatchSlotPointers slot = layer_slots[lane.phys_slot];
    if (!slot.conv_state || !slot.conv_snap) return;

    const int last_idx = acc < (m_stride - 1) ? acc : (m_stride - 1);
    slot.conv_state[idx] =
        slot.conv_snap[static_cast<std::size_t>(last_idx) * state_elems + idx];
}

}  // namespace

void compute_gates(const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                   const float* dt_bias, int tokens, int v_heads, float* g_out, float* beta_out,
                   cudaStream_t stream, bool a_is_neg_exp) {
    if (tokens < 0 || v_heads <= 0) {
        throw std::invalid_argument("gdn::compute_gates: invalid tokens or v_heads");
    }
    if (tokens == 0) return;
    if (!a || !b || !a_log || !dt_bias || !g_out || !beta_out) {
        throw std::invalid_argument("gdn::compute_gates: null pointer");
    }
    const int total = tokens * v_heads;
    const int blocks = math::ceil_div(total, k_gate_threads);
    compute_gates_kernel<<<blocks, k_gate_threads, 0, stream>>>(a, b, a_log, dt_bias, total,
                                                                v_heads, a_is_neg_exp, g_out,
                                                                beta_out);
    CUDA_CHECK(cudaGetLastError());
}

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    float* out, int tokens, cudaStream_t stream, float* state_snapshots,
                    int commit_tokens) {
    launch_recurrent<float, false>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, nullptr,
                                   nullptr, 0, nullptr, nullptr, false, state_in, state_out, out,
                                   tokens, stream, state_snapshots, commit_tokens);
}

void recurrent_step(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                    const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const float* state_in, float* state_out,
                    __nv_bfloat16* out, int tokens, cudaStream_t stream, float* state_snapshots,
                    int commit_tokens) {
    launch_recurrent<__nv_bfloat16, false>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                           nullptr, nullptr, 0, nullptr, nullptr, false, state_in,
                                           state_out, out, tokens, stream, state_snapshots,
                                           commit_tokens);
}

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, float* out, int tokens, cudaStream_t stream,
                          float* state_snapshots, int commit_tokens, int ba_stride) {
    launch_recurrent<float, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr, nullptr, a,
                                  b, ba_stride, a_log, dt_bias, a_is_neg_exp, state_in, state_out,
                                  out, tokens, stream, state_snapshots, commit_tokens);
}

void recurrent_step_fused(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                          const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                          const float* dt_bias, bool a_is_neg_exp, const float* state_in,
                          float* state_out, __nv_bfloat16* out, int tokens, cudaStream_t stream,
                          float* state_snapshots, int commit_tokens, int ba_stride) {
    launch_recurrent<__nv_bfloat16, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr,
                                          nullptr, a, b, ba_stride, a_log, dt_bias, a_is_neg_exp,
                                          state_in, state_out, out, tokens, stream, state_snapshots,
                                          commit_tokens);
}

void commit_replay_ssm(const ReplayCommitParams& params, int commit_len,
                       const int32_t* commit_len_dev, cudaStream_t stream) {
    const Shape& s = params.shape;
    if (s.k_heads <= 0 || s.v_heads <= 0 || (s.v_heads % s.k_heads) != 0) {
        throw std::invalid_argument("gdn::commit_replay_ssm: invalid head counts");
    }
    if (s.head_dim != 128 && s.head_dim != 64) {
        throw std::invalid_argument("gdn::commit_replay_ssm: head_dim must be 64 or 128");
    }
    if (params.num_layers < 0) {
        throw std::invalid_argument("gdn::commit_replay_ssm: negative num_layers");
    }
    if (!commit_len_dev && commit_len < 0) {
        throw std::invalid_argument("gdn::commit_replay_ssm: negative commit_len");
    }
    if (params.num_layers == 0 || (!commit_len_dev && commit_len == 0)) return;
    if (!params.states_dev || !params.conv_out_dev || !params.a_dev || !params.b_dev ||
        !params.a_log_dev || !params.dt_bias_dev) {
        throw std::invalid_argument("gdn::commit_replay_ssm: null pointer array");
    }
    const int eff_ba_stride = params.ba_stride > 0 ? params.ba_stride : s.v_heads;
    if (eff_ba_stride < s.v_heads) {
        throw std::invalid_argument("gdn::commit_replay_ssm: ba_stride smaller than v_heads");
    }

    const dim3 grid(static_cast<unsigned>(s.v_heads), static_cast<unsigned>(s.head_dim / k_warps),
                    static_cast<unsigned>(params.num_layers));
    const bool tiled = (s.head_map == HeadMap::tiled);
    if (s.head_dim == 128) {
        if (tiled) {
            launch_commit_replay_kernel<128, true>(grid, params, eff_ba_stride, commit_len,
                                                   commit_len_dev, stream);
        } else {
            launch_commit_replay_kernel<128, false>(grid, params, eff_ba_stride, commit_len,
                                                    commit_len_dev, stream);
        }
    } else {
        if (tiled) {
            launch_commit_replay_kernel<64, true>(grid, params, eff_ba_stride, commit_len,
                                                  commit_len_dev, stream);
        } else {
            launch_commit_replay_kernel<64, false>(grid, params, eff_ba_stride, commit_len,
                                                   commit_len_dev, stream);
        }
    }
}

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const float* g, const float* beta, const BatchSlotPointers* slots_dev,
                            const BatchLaneControl* lanes_dev, float* out, int b_bucket,
                            int m_stride, cudaStream_t stream, bool update_state) {
    launch_recurrent_batched<float, false>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                           nullptr, nullptr, 0, nullptr, nullptr, false, slots_dev,
                                           lanes_dev, out, b_bucket, m_stride, stream,
                                           update_state);
}

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const float* g, const float* beta, const BatchSlotPointers* slots_dev,
                            const BatchLaneControl* lanes_dev, __nv_bfloat16* out, int b_bucket,
                            int m_stride, cudaStream_t stream, bool update_state) {
    launch_recurrent_batched<__nv_bfloat16, false>(shape, q, k, v, q_stride, k_stride, v_stride, g,
                                                   beta, nullptr, nullptr, 0, nullptr, nullptr,
                                                   false, slots_dev, lanes_dev, out, b_bucket,
                                                   m_stride, stream, update_state);
}

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                            const float* dt_bias, bool a_is_neg_exp,
                            const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                            float* out, int b_bucket, int m_stride, cudaStream_t stream,
                            bool update_state, int ba_stride) {
    launch_recurrent_batched<float, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr,
                                          nullptr, a, b, ba_stride, a_log, dt_bias, a_is_neg_exp,
                                          slots_dev, lanes_dev, out, b_bucket, m_stride, stream,
                                          update_state);
}

void recurrent_step_batched(const Shape& shape, const __nv_bfloat16* q, const __nv_bfloat16* k,
                            const __nv_bfloat16* v, int q_stride, int k_stride, int v_stride,
                            const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log,
                            const float* dt_bias, bool a_is_neg_exp,
                            const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                            __nv_bfloat16* out, int b_bucket, int m_stride, cudaStream_t stream,
                            bool update_state, int ba_stride) {
    launch_recurrent_batched<__nv_bfloat16, true>(shape, q, k, v, q_stride, k_stride, v_stride,
                                                  nullptr, nullptr, a, b, ba_stride, a_log,
                                                  dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out,
                                                  b_bucket, m_stride, stream, update_state);
}

void recurrent_step_fused_batched(const Shape& shape, const __nv_bfloat16* q,
                                  const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                                  int k_stride, int v_stride, const __nv_bfloat16* a,
                                  const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                                  bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                                  const BatchLaneControl* lanes_dev, float* out, int b_bucket,
                                  int m_stride, cudaStream_t stream, bool update_state,
                                  int ba_stride) {
    launch_recurrent_batched<float, true>(shape, q, k, v, q_stride, k_stride, v_stride, nullptr,
                                          nullptr, a, b, ba_stride, a_log, dt_bias, a_is_neg_exp,
                                          slots_dev, lanes_dev, out, b_bucket, m_stride, stream,
                                          update_state);
}

void recurrent_step_fused_batched(const Shape& shape, const __nv_bfloat16* q,
                                  const __nv_bfloat16* k, const __nv_bfloat16* v, int q_stride,
                                  int k_stride, int v_stride, const __nv_bfloat16* a,
                                  const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                                  bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                                  const BatchLaneControl* lanes_dev, __nv_bfloat16* out,
                                  int b_bucket, int m_stride, cudaStream_t stream,
                                  bool update_state, int ba_stride) {
    launch_recurrent_batched<__nv_bfloat16, true>(shape, q, k, v, q_stride, k_stride, v_stride,
                                                  nullptr, nullptr, a, b, ba_stride, a_log,
                                                  dt_bias, a_is_neg_exp, slots_dev, lanes_dev, out,
                                                  b_bucket, m_stride, stream, update_state);
}

void commit_replay_batched(const Shape& shape, const __nv_bfloat16* k, const __nv_bfloat16* v,
                           int k_stride, int v_stride, const float* g, const float* beta,
                           const BatchSlotPointers* slots_dev, const BatchLaneControl* lanes_dev,
                           int b_bucket, int m_stride, cudaStream_t stream,
                           const int32_t* accepted_idx_dev) {
    launch_commit_replay_single_batched<false>(shape, k, v, k_stride, v_stride, g, beta, nullptr,
                                               nullptr, 0, nullptr, nullptr, false, slots_dev,
                                               lanes_dev, b_bucket, m_stride, stream,
                                               accepted_idx_dev);
}

void commit_replay_batched(const Shape& shape, const __nv_bfloat16* k, const __nv_bfloat16* v,
                           int k_stride, int v_stride, const __nv_bfloat16* a,
                           const __nv_bfloat16* b, const float* a_log, const float* dt_bias,
                           bool a_is_neg_exp, const BatchSlotPointers* slots_dev,
                           const BatchLaneControl* lanes_dev, int b_bucket, int m_stride,
                           cudaStream_t stream, const int32_t* accepted_idx_dev, int ba_stride) {
    launch_commit_replay_single_batched<true>(shape, k, v, k_stride, v_stride, nullptr, nullptr, a,
                                              b, ba_stride, a_log, dt_bias, a_is_neg_exp, slots_dev,
                                              lanes_dev, b_bucket, m_stride, stream,
                                              accepted_idx_dev);
}

void commit_replay_batched(const BatchReplayCommitParams& params, cudaStream_t stream) {
    const Shape& s = params.shape;
    if (s.k_heads <= 0 || s.v_heads <= 0 || (s.v_heads % s.k_heads) != 0) {
        throw std::invalid_argument("gdn::commit_replay_batched: invalid head counts");
    }
    if (s.head_dim != 128 && s.head_dim != 64) {
        throw std::invalid_argument("gdn::commit_replay_batched: head_dim must be 64 or 128");
    }
    if (params.num_layers < 0 || params.b_bucket < 0 || params.m_stride <= 0) {
        throw std::invalid_argument(
            "gdn::commit_replay_batched: invalid num_layers, b_bucket, or m_stride");
    }
    if (params.num_layers == 0 || params.b_bucket == 0) return;
    if (!params.slots_dev || !params.lanes_dev || !params.conv_out_dev || !params.a_dev ||
        !params.b_dev || !params.a_log_dev || !params.dt_bias_dev) {
        throw std::invalid_argument("gdn::commit_replay_batched: null pointer array");
    }
    const int eff_ba_stride = params.ba_stride > 0 ? params.ba_stride : s.v_heads;
    if (eff_ba_stride < s.v_heads) {
        throw std::invalid_argument("gdn::commit_replay_batched: ba_stride smaller than v_heads");
    }

    const dim3 grid(static_cast<unsigned>(s.v_heads), static_cast<unsigned>(s.head_dim / k_warps),
                    static_cast<unsigned>(params.num_layers * params.b_bucket));
    const bool tiled = (s.head_map == HeadMap::tiled);
    if (s.head_dim == 128) {
        if (tiled) {
            commit_replay_multi_batched_kernel<128, true><<<grid, k_threads, 0, stream>>>(
                params.slots_dev, params.lanes_dev, params.accepted_idx_dev, params.conv_out_dev,
                params.a_dev, params.b_dev, params.a_log_dev, params.dt_bias_dev,
                params.ba_stride_dev, params.b_bucket, params.m_stride, s.k_heads, s.v_per_k(),
                s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
        } else {
            commit_replay_multi_batched_kernel<128, false><<<grid, k_threads, 0, stream>>>(
                params.slots_dev, params.lanes_dev, params.accepted_idx_dev, params.conv_out_dev,
                params.a_dev, params.b_dev, params.a_log_dev, params.dt_bias_dev,
                params.ba_stride_dev, params.b_bucket, params.m_stride, s.k_heads, s.v_per_k(),
                s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
        }
    } else {
        if (tiled) {
            commit_replay_multi_batched_kernel<64, true><<<grid, k_threads, 0, stream>>>(
                params.slots_dev, params.lanes_dev, params.accepted_idx_dev, params.conv_out_dev,
                params.a_dev, params.b_dev, params.a_log_dev, params.dt_bias_dev,
                params.ba_stride_dev, params.b_bucket, params.m_stride, s.k_heads, s.v_per_k(),
                s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
        } else {
            commit_replay_multi_batched_kernel<64, false><<<grid, k_threads, 0, stream>>>(
                params.slots_dev, params.lanes_dev, params.accepted_idx_dev, params.conv_out_dev,
                params.a_dev, params.b_dev, params.a_log_dev, params.dt_bias_dev,
                params.ba_stride_dev, params.b_bucket, params.m_stride, s.k_heads, s.v_per_k(),
                s.key_dim(), s.qkv_dim(), eff_ba_stride, s.rms_eps, params.a_is_neg_exp);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (params.commit_conv_snap && s.conv_k >= 2) {
        const std::size_t state_elems = s.conv_state_elems();
        const unsigned grid_x =
            static_cast<unsigned>((state_elems + static_cast<std::size_t>(k_threads) - 1) /
                                  static_cast<std::size_t>(k_threads));
        const dim3 conv_grid(grid_x, static_cast<unsigned>(params.b_bucket),
                             static_cast<unsigned>(params.num_layers));
        commit_conv_snap_multi_batched_kernel<<<conv_grid, k_threads, 0, stream>>>(
            params.slots_dev, params.lanes_dev, params.accepted_idx_dev, params.m_stride,
            state_elems);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace seppia::kernels::gdn
