#include "core/cuda/check.h"
#include "core/host/check.h"
#include "kernels/moe/moe_device.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace seppia::kernels::moe {
namespace {

using namespace detail;

template <int kH, int kI, int kExperts, weights::ExpertFormat k_fmt, bool k_split,
          bool k_loop, bool k_softcap>
__global__ void __launch_bounds__((kH / 128) * 32, 1)
moe_up_generic_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,
                      const uint8_t* __restrict__ w, const void* __restrict__ ws,
                      const float* __restrict__ wfactor, int m, uint16_t* __restrict__ out) {
    using D = MoeDims<kH, kI, kExperts>;
    constexpr int k_k = kH;
    constexpr std::size_t k_rb = expert_row_bytes(k_fmt, k_k);
    __shared__ float red[D::k_up_warps][32][4];
    __shared__ float tile_out[k_tile][k_max_m + 1];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int tile = blockIdx.x;
    const int nslots = m * k_topk;
    const int chunk = 4 * warp + t;

    pdl_wait();
    pdl_trigger();
    const int lo = lane < nslots ? pdl_load_dep_i32(idx + lane) : -1;
    const int hi = lane + 32 < nslots ? pdl_load_dep_i32(idx + lane + 32) : -1;

    for_each_unique_slot<k_loop>(idx, nslots, lo, hi, [&](int, int e, uint64_t mask) {
        std::size_t row0 = 0, row1 = 0;
        up_row_pair<k_split, kI>(e, tile, g, row0, row1);
        const bool on = g < m && (((mask >> (8 * g)) & 0xFFu) != 0);

        uint32_t a0[16];
        uint32_t a1[16];
        decode_row_chunk32<k_fmt>(w + row0 * k_rb, ws, wfactor, e, row0, k_k, chunk, a0);
        decode_row_chunk32<k_fmt>(w + row1 * k_rb, ws, wfactor, e, row1, k_k, chunk, a1);

        uint32_t xv[16];
        load_x_chunk_or_zero(on ? x + static_cast<std::size_t>(g) * k_k : nullptr, chunk, xv);

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t am[4] = {a0[2 * i], a1[2 * i], a0[2 * i + 1], a1[2 * i + 1]};
            mma_m16n8k16_bf16(d, am, xv[2 * i], xv[2 * i + 1]);
        }
        store_up_tile<D::k_up_warps, k_split, kI, k_softcap>(warp, lane, g, t, tile, m, mask, d,
                                                             red, tile_out, out);
        if constexpr (k_loop) __syncthreads();
    });
}

template <int kH, int kI, int kExperts, int k_fmt, bool k_softcap>
void launch_up_compact(const uint16_t* x, int m, const int32_t* idx, const weights::Expert& expert,
                       uint16_t* out, const gpu::Facts& facts, bool split, bool evict_first,
                       bool enable_pdl, Stream stream) {
    using D = MoeDims<kH, kI, kExperts>;
    const auto* w = static_cast<const uint8_t*>(expert.w13);
    const auto* ws = static_cast<const uint8_t*>(expert.w13_scale);
    const float* wf = k_fmt == 0 ? expert.w13_factor : nullptr;
    const int gy =
        m == 1 ? k_topk
               : std::min(m * k_topk, k_fmt == 0 ? (facts.sms >= 100 ? 48 : 24) : 16);
    const dim3 grid(2 * kI / k_tile, gy);
    dispatch_bool(split, [&](auto split_c) {
        dispatch_evict(evict_first, [&](auto evict_c) {
            if constexpr (k_fmt == 0 && kH == 2304 && kI == 1152 && kExperts == 128) {
                if (m == 1 && !std::decay_t<decltype(split_c)>::value) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_m1_stream_nvfp4_interleaved_kernel<
                            2304, 1152, k_softcap, std::decay_t<decltype(evict_c)>::value>,
                        dim3(kI / 2), dim3(128), 0, stream, enable_pdl, x, idx, w, ws, wf, out));
                    return;
                }
                if constexpr (k_softcap) {
                    if (m > 1) {
                        CUDA_CHECK(pdl_launch(
                            moe_up_compact_w9_kernel<2304, 1152, 128, 0,
                                                     std::decay_t<decltype(split_c)>::value, true,
                                                     std::decay_t<decltype(evict_c)>::value>,
                            grid, dim3(D::k_split_warps * 32), 0, stream, enable_pdl, x, idx, w, ws,
                            wf, m, out));
                        return;
                    }
                }
            }
            dispatch_bool(m == 1, [&](auto m1_c) {
                CUDA_CHECK(pdl_launch(
                    moe_up_compact_kernel<kH, kI, kExperts, k_fmt,
                                          std::decay_t<decltype(split_c)>::value,
                                          std::decay_t<decltype(m1_c)>::value, k_softcap,
                                          std::decay_t<decltype(evict_c)>::value>,
                    grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x, idx, w, ws, wf, m,
                    out));
            });
        });
    });
}

template <int kH, int kI, int kExperts, bool k_softcap>
void up_impl(const uint16_t* x_bf16, int m, const int32_t* idx, const weights::Expert& expert,
             uint16_t* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream) {
    using D = MoeDims<kH, kI, kExperts>;
    SEPPIA_CHECK(m >= 1 && m <= k_max_m, "moe::up: m must be in 1..8");
    SEPPIA_CHECK(x_bf16 != nullptr && idx != nullptr && expert.w13 != nullptr && out_bf16 != nullptr,
                 "moe::up: null argument");
    const weights::ExpertFormat fmt = expert.w13_format;
    SEPPIA_CHECK(kI >= 512 || (fmt != weights::ExpertFormat::nvfp4 && fmt != weights::ExpertFormat::mxfp8),
                 "moe::up: nvfp4/mxfp8 unsupported when inter < 512");
    if (fmt == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(expert.w13_scale != nullptr && expert.w13_factor != nullptr,
                     "moe::up: nvfp4 requires w13_scale and w13_factor");
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(expert.w13_scale != nullptr, "moe::up: mxfp8 requires w13_scale");
    }
    SEPPIA_CHECK(kH % expert_block_qk(fmt) == 0, "moe::up: hidden dim not divisible by block size");

    const bool split = expert.gate_up == weights::GateUpLayout::split;
    const bool enable_pdl = paths.pdl == gpu::PdlMode::on && facts.has_pdl;
    const bool evict_first = paths.l2_hints == gpu::L2HintMode::evict_first && facts.has_l2_evict_first;
    const int gy = facts.has_clusters ? m * k_topk : std::max(k_topk, m * k_topk / k_up_slot_div);
    const dim3 grid(2 * kI / k_tile, gy);
    const bool loop = gy < m * k_topk;

#ifdef SEPPIA_HAS_SM120A
    if (kI != 256 && paths.moe_mma == gpu::MoeMmaPath::block_scaled_120a &&
        facts.has_block_scaled_mma &&
        (fmt == weights::ExpertFormat::nvfp4 || fmt == weights::ExpertFormat::mxfp8)) {
        detail::up_120a(x_bf16, m, idx, expert, out_bf16, grid, split, loop, evict_first,
                        enable_pdl, Shape{kH, kI, kExperts, k_topk, k_softcap}, stream);
        return;
    }
#endif
    (void)evict_first;
    dispatch_expert_format(fmt, [&](auto fmt_tag) {
        if constexpr (std::decay_t<decltype(fmt_tag)>::value == weights::ExpertFormat::nvfp4) {
            if constexpr (kI >= 512) {
                launch_up_compact<kH, kI, kExperts, 0, k_softcap>(
                    x_bf16, m, idx, expert, out_bf16, facts, split, evict_first, enable_pdl,
                    stream);
            } else {
                SEPPIA_UNREACHABLE();
            }
        } else if constexpr (std::decay_t<decltype(fmt_tag)>::value ==
                             weights::ExpertFormat::mxfp8) {
            if constexpr (kI >= 512) {
                launch_up_compact<kH, kI, kExperts, 1, k_softcap>(
                    x_bf16, m, idx, expert, out_bf16, facts, split, evict_first, enable_pdl,
                    stream);
            } else {
                SEPPIA_UNREACHABLE();
            }
        } else if constexpr (kH == 2048 && kI == 512 && kExperts == 256 &&
                             (std::decay_t<decltype(fmt_tag)>::value ==
                                  weights::ExpertFormat::iq4_xs ||
                              std::decay_t<decltype(fmt_tag)>::value ==
                                  weights::ExpertFormat::q4_k)) {
            const auto* w = static_cast<const uint8_t*>(expert.w13);
            dispatch_bool(split, [&](auto split_c) {
                dispatch_evict(evict_first, [&](auto evict_c) {
                    constexpr weights::ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
                    constexpr bool k_sp = std::decay_t<decltype(split_c)>::value;
                    constexpr l2::Evict k_e = std::decay_t<decltype(evict_c)>::value;
                    if (m == 1) {
                        CUDA_CHECK(pdl_launch(
                            moe_up_q8_m1_fast_kernel<kH, kI, k_f, k_sp, k_softcap, k_e>,
                            dim3(kI / 16, k_topk), dim3(256), 0, stream, enable_pdl, x_bf16, idx, w,
                            out_bf16));
                    } else {
                        CUDA_CHECK(pdl_launch(
                            moe_up_q8_multi_fast_kernel<kH, kI, kExperts, k_f, k_sp, k_softcap, k_e>,
                            dim3(kI / 16, m * k_topk), dim3(256), 0, stream, enable_pdl, x_bf16,
                            idx, w, m, out_bf16));
                    }
                });
            });
        } else if constexpr (kH % expert_block_qk(std::decay_t<decltype(fmt_tag)>::value) == 0) {
            const auto* w = static_cast<const uint8_t*>(expert.w13);
            dispatch_bool(split, [&](auto split_c) {
                dispatch_bool(loop, [&](auto loop_c) {
                    CUDA_CHECK(pdl_launch(
                        moe_up_generic_kernel<kH, kI, kExperts,
                                              std::decay_t<decltype(fmt_tag)>::value,
                                              std::decay_t<decltype(split_c)>::value,
                                              std::decay_t<decltype(loop_c)>::value, k_softcap>,
                        grid, dim3(D::k_up_warps * 32), 0, stream, enable_pdl, x_bf16, idx, w,
                        expert.w13_scale, expert.w13_factor, m, out_bf16));
                });
            });
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
}

__constant__ float k_e2m1_const[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__global__ void dequant_nvfp4_kernel(const uint8_t* __restrict__ codes,
                                     const __nv_fp8_e4m3* __restrict__ scales,
                                     const float* __restrict__ factor,
                                     const int32_t* __restrict__ experts,
                                     uint16_t* __restrict__ out, int64_t blocks_per_expert,
                                     int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total) return;
    const int64_t slot = b / blocks_per_expert;
    const int64_t within = b % blocks_per_expert;
    const int64_t e = experts[slot];
    const int64_t src = e * blocks_per_expert + within;
    const float scale = static_cast<float>(scales[src]);
    const float f = factor[e];
    const uint2 c = *reinterpret_cast<const uint2*>(codes + src * 8);
    const uint32_t w[2] = {c.x, c.y};
    alignas(16) uint16_t v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t byte = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
        v[2 * i] = f32_to_bf16_bits((k_e2m1_const[byte & 0xFu] * scale) * f);
        v[2 * i + 1] = f32_to_bf16_bits((k_e2m1_const[byte >> 4] * scale) * f);
    }
    auto* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 16);
    dst[0] = reinterpret_cast<const uint4*>(v)[0];
    dst[1] = reinterpret_cast<const uint4*>(v)[1];
}

__global__ void dequant_mxfp8_kernel(const __nv_fp8_e4m3* __restrict__ codes,
                                     const uint8_t* __restrict__ scales,
                                     const int32_t* __restrict__ experts,
                                     uint16_t* __restrict__ out, int64_t blocks_per_expert,
                                     int64_t total) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= total) return;
    const int64_t slot = b / blocks_per_expert;
    const int64_t within = b % blocks_per_expert;
    const int64_t src = static_cast<int64_t>(experts[slot]) * blocks_per_expert + within;
    const float s = exp2f(static_cast<float>(scales[src]) - 127.0f);
    const auto* c = reinterpret_cast<const uint4*>(codes + src * 32);
    auto* dst = reinterpret_cast<uint4*>(out + (slot * blocks_per_expert + within) * 32);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const uint4 raw = c[q];
        const auto* f = reinterpret_cast<const __nv_fp8_e4m3*>(&raw);
        alignas(16) uint16_t v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = f32_to_bf16_bits(static_cast<float>(f[i]) * s);
        dst[2 * q] = reinterpret_cast<const uint4*>(v)[0];
        dst[2 * q + 1] = reinterpret_cast<const uint4*>(v)[1];
    }
}

template <weights::ExpertFormat k_fmt>
__global__ void dequant_chunk32_kernel(const uint8_t* __restrict__ codes,
                                       const void* __restrict__ scales,
                                       const float* __restrict__ factor,
                                       const int32_t* __restrict__ experts, int rows, int cols,
                                       uint16_t* __restrict__ out, int64_t total_chunks) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_chunks) return;
    const int chunks_per_row = cols / 32;
    const int64_t chunks_per_expert = static_cast<int64_t>(rows) * chunks_per_row;
    const int64_t slot = idx / chunks_per_expert;
    const int64_t rem = idx % chunks_per_expert;
    const int row = static_cast<int>(rem / chunks_per_row);
    const int chunk = static_cast<int>(rem % chunks_per_row);
    const int e = experts[slot];
    const std::size_t global_row = static_cast<std::size_t>(e) * rows + row;
    const std::size_t rb = expert_row_bytes(k_fmt, cols);

    uint32_t packed[16];
    decode_row_chunk32<k_fmt>(codes + global_row * rb, scales, factor, e, global_row, cols, chunk,
                              packed);
    auto* dst = reinterpret_cast<uint4*>(out + idx * 32);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[i] = make_uint4(packed[4 * i], packed[4 * i + 1], packed[4 * i + 2], packed[4 * i + 3]);
    }
}

}  // namespace

void up(const uint16_t* x_bf16, int m, const int32_t* idx, const weights::Expert& expert,
        uint16_t* out_bf16, const gpu::Facts& facts, const gpu::Paths& paths, Stream stream,
        const Shape& shape) {
    switch (shape.tile_spec()) {
        case TileSpec::h2304_i1152_e128:
            if (shape.softcap_act) {
                up_impl<2304, 1152, 128, true>(x_bf16, m, idx, expert, out_bf16, facts, paths,
                                               stream);
            } else {
                up_impl<2304, 1152, 128, false>(x_bf16, m, idx, expert, out_bf16, facts, paths,
                                                stream);
            }
            return;
        case TileSpec::h2048_i512_e256:
            if (shape.softcap_act) {
                up_impl<2048, 512, 256, true>(x_bf16, m, idx, expert, out_bf16, facts, paths,
                                              stream);
            } else {
                up_impl<2048, 512, 256, false>(x_bf16, m, idx, expert, out_bf16, facts, paths,
                                               stream);
            }
            return;
        case TileSpec::h2048_i256_e256:
            if (shape.softcap_act) {
                up_impl<2048, 256, 256, true>(x_bf16, m, idx, expert, out_bf16, facts, paths,
                                              stream);
            } else {
                up_impl<2048, 256, 256, false>(x_bf16, m, idx, expert, out_bf16, facts, paths,
                                               stream);
            }
            return;
        case TileSpec::unsupported:
            SEPPIA_CHECK(false, "moe::up: unsupported MoE shape");
            return;
    }
}

void dequant_experts(const void* codes, const void* scales, const float* factor,
                     const int32_t* experts, int n, int rows, int cols,
                     weights::ExpertFormat format, uint16_t* out_bf16, Stream stream) {
    SEPPIA_CHECK(n >= 0 && rows > 0 && cols > 0, "moe::dequant_experts: invalid dimensions");
    if (n == 0) return;
    SEPPIA_CHECK(codes != nullptr && experts != nullptr && out_bf16 != nullptr,
                 "moe::dequant_experts: null pointer");
    SEPPIA_CHECK(cols % expert_block_qk(format) == 0,
                 "moe::dequant_experts: cols not divisible by block size");
    constexpr int k_threads = 256;

    if (format == weights::ExpertFormat::nvfp4) {
        SEPPIA_CHECK(scales != nullptr && factor != nullptr,
                     "moe::dequant_experts: nvfp4 requires scales and factor");
        const int64_t bpe = static_cast<int64_t>(rows) * (cols / 16);
        const int64_t total = static_cast<int64_t>(n) * bpe;
        dequant_nvfp4_kernel<<<static_cast<unsigned>((total + k_threads - 1) / k_threads),
                               k_threads, 0, stream>>>(
            static_cast<const uint8_t*>(codes), static_cast<const __nv_fp8_e4m3*>(scales), factor,
            experts, out_bf16, bpe, total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (format == weights::ExpertFormat::mxfp8) {
        SEPPIA_CHECK(scales != nullptr, "moe::dequant_experts: mxfp8 requires scales");
        const int64_t bpe = static_cast<int64_t>(rows) * (cols / 32);
        const int64_t total = static_cast<int64_t>(n) * bpe;
        dequant_mxfp8_kernel<<<static_cast<unsigned>((total + k_threads - 1) / k_threads),
                               k_threads, 0, stream>>>(
            static_cast<const __nv_fp8_e4m3*>(codes), static_cast<const uint8_t*>(scales), experts,
            out_bf16, bpe, total);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    SEPPIA_CHECK(cols % 32 == 0, "moe::dequant_experts: cols must be divisible by 32");
    const int64_t total_chunks = static_cast<int64_t>(n) * rows * (cols / 32);
    const unsigned grid = static_cast<unsigned>((total_chunks + k_threads - 1) / k_threads);
    const auto* c = static_cast<const uint8_t*>(codes);
    dispatch_expert_format(format, [&](auto fmt_tag) {
        constexpr weights::ExpertFormat k_f = std::decay_t<decltype(fmt_tag)>::value;
        if constexpr (k_f != weights::ExpertFormat::nvfp4 && k_f != weights::ExpertFormat::mxfp8) {
            dequant_chunk32_kernel<k_f><<<grid, k_threads, 0, stream>>>(
                c, scales, factor, experts, rows, cols, out_bf16, total_chunks);
        } else {
            SEPPIA_UNREACHABLE();
        }
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::moe
