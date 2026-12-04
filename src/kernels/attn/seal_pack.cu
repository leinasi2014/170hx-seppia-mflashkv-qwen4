#include "kernels/attn/seal_codec.cuh"

#include <algorithm>
#include <cstdint>

namespace seppia::kernels::attn::detail {
namespace {

constexpr int k_pack_nw = 4;
constexpr int k_pack_nt = k_pack_nw * 32;

__device__ __forceinline__ void pairwise_mean_16(const uint16_t* rows_16, int lane, float (&mu)[4]) {
    float grp[4][4];
#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
        float r0[4], r1[4], r2[4], r3[4];
        load_bf16x4(rows_16 + (4 * g4 + 0) * k_d + 4 * lane, r0);
        load_bf16x4(rows_16 + (4 * g4 + 1) * k_d + 4 * lane, r1);
        load_bf16x4(rows_16 + (4 * g4 + 2) * k_d + 4 * lane, r2);
        load_bf16x4(rows_16 + (4 * g4 + 3) * k_d + 4 * lane, r3);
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
struct PackBlockSmem {
    static constexpr int k_rows_off = 0;
    static constexpr int k_mu_off = k_rows_off + k_seal_blk * k_d * 2;
    static constexpr int k_vit_off = k_mu_off + k_d * 4;
    static constexpr int k_bytes = k_vit_off + k_pack_nw * ViterbiWarpSmem<B>::k_bytes;
};

template <int B>
__global__ void __launch_bounds__(k_pack_nt, 2)
pack_seal_blocks_kernel(const uint16_t* __restrict__ src, const uint16_t* __restrict__ win,
                        int64_t pos0, int64_t b_start, int n_blocks, int kv,
                        char* __restrict__ cache, char* __restrict__ aux_cache) {
    using S = PackBlockSmem<B>;
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);

    extern __shared__ __align__(16) char smc[];
    const int bi_local = blockIdx.x / k_hkv;
    const int g = blockIdx.x % k_hkv;
    if (bi_local >= n_blocks) return;
    const int64_t bi = b_start + bi_local;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    auto* const s_rows = reinterpret_cast<uint16_t*>(smc + S::k_rows_off);
    auto* const s_mu = reinterpret_cast<float*>(smc + S::k_mu_off);

    for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) {
        const int64_t t = bi * k_seal_blk + slot;
        if (t < pos0) {
            const int rslot = static_cast<int>((t - k_seal_sink) & (k_seal_ring - 1));
            const uint2 u = *reinterpret_cast<const uint2*>(
                win + (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_d + 4 * lane);
            *reinterpret_cast<uint2*>(s_rows + slot * k_d + 4 * lane) = u;
        } else {
            float x[4];
            load_bf16x4(src + (static_cast<std::size_t>(t - pos0) * k_hkv + g) * k_d + 4 * lane, x);
            rotate_seal(x, lane);
            store_bf16x4(s_rows + slot * k_d + 4 * lane, x);
        }
    }
    __syncthreads();

    if (warp == 0) {
        float mu[4], mu_hat[4];
        pairwise_mean_16(s_rows, lane, mu);
        uint16_t m_bf16 = 0u;
        uint16_t u_pack = 0u;
        quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);
        char* const aux_blk =
            aux_cache + (static_cast<std::size_t>(bi) * k_hkv + g) * k_seal_aux_bytes;
        write_bms_aux(aux_blk, kv, u_pack, m_bf16, lane);
#pragma unroll
        for (int e = 0; e < 4; ++e) s_mu[4 * lane + e] = mu_hat[e];
    }
    __syncthreads();

    float mu_hat[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) mu_hat[e] = s_mu[4 * lane + e];

    char* const blk = cache + (static_cast<std::size_t>(bi) * k_hkv + g) * k_blk_bytes;
    char* const vit_smem = smc + S::k_vit_off + warp * ViterbiWarpSmem<B>::k_bytes;
    for (int slot = warp; slot < k_seal_blk; slot += k_pack_nw) {
        float x[4], z[4];
        load_bf16x4(s_rows + slot * k_d + 4 * lane, x);
        uint16_t a_bf16 = 0u;
        prepare_residual(x, mu_hat, z, a_bf16);
        auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
        seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
        if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
    }
}

__global__ void __launch_bounds__(256)
pack_seal_tail_kernel(const uint16_t* __restrict__ k_src, const uint16_t* __restrict__ v_src,
                      int tokens, int64_t pos0, uint16_t* __restrict__ k_sink,
                      uint16_t* __restrict__ v_sink, uint16_t* __restrict__ k_win,
                      uint16_t* __restrict__ v_win) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * 8 + warp;
    const int64_t n_end = pos0 + tokens;

    const int64_t sink_lo = pos0 < k_seal_sink ? pos0 : k_seal_sink;
    const int64_t sink_hi = n_end < k_seal_sink ? n_end : k_seal_sink;
    const int sink_n = static_cast<int>(sink_hi > sink_lo ? (sink_hi - sink_lo) : 0);

    const int64_t ring_min = n_end - k_seal_ring;
    const int64_t ring_base = ring_min > k_seal_sink ? ring_min : k_seal_sink;
    const int64_t ring_lo = pos0 > ring_base ? pos0 : ring_base;
    const int64_t ring_hi = n_end;
    const int ring_n = static_cast<int>(ring_hi > ring_lo ? (ring_hi - ring_lo) : 0);

    const int total_toks = sink_n + ring_n;
    if (item >= total_toks * k_hkv) return;

    const int tok_idx = item / k_hkv;
    const int g = item % k_hkv;
    const bool is_sink = (tok_idx < sink_n);
    const int64_t t = is_sink ? (sink_lo + tok_idx) : (ring_lo + (tok_idx - sink_n));
    const std::size_t src_off = (static_cast<std::size_t>(t - pos0) * k_hkv + g) * k_d + 4 * lane;

    float xk[4], xv[4];
    load_bf16x4(k_src + src_off, xk);
    load_bf16x4(v_src + src_off, xv);
    rotate_seal(xk, lane);
    rotate_seal(xv, lane);

    if (is_sink) {
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(t)) * k_d +
            4 * lane;
        store_bf16x4(k_sink + dst_off, xk);
        store_bf16x4(v_sink + dst_off, xv);
    } else {
        const std::size_t rslot = static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
        const std::size_t dst_off =
            (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_d + 4 * lane;
        store_bf16x4(k_win + dst_off, xk);
        store_bf16x4(v_win + dst_off, xv);
    }
}

constexpr int k_seal_batch_visits = 8;

struct SealStepParams {
    const int64_t* pos;
    int m;
    int kv;
    int count;
    void* cache[k_seal_batch_visits];
    void* aux[k_seal_batch_visits];
    const void* win[k_seal_batch_visits];
};

template <int B>
__global__ void __launch_bounds__(k_pack_nt, 1) seal_step_kernel(const SealStepParams p) {
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(B * 256 + 32);
    extern __shared__ __align__(16) char smc[];

    const int p0 = static_cast<int>(*p.pos);
    if (p0 - k_seal_delta + p.m - 1 < k_seal_sink) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * k_pack_nw + warp;
    const int total = p.m * p.count * k_hkv;
    if (item >= total) return;

    const int g = item % k_hkv;
    const int tmp = item / k_hkv;
    const int fi = tmp % p.count;
    const int k = tmp / p.count;
    const int t = p0 - k_seal_delta + k;
    if (t < k_seal_sink) return;

    const int bi = t >> 4;
    const int slot = t & 15;
    const int rbase = (bi * k_seal_blk - k_seal_sink) & (k_seal_ring - 1);
    const auto* const win_blk = static_cast<const uint16_t*>(p.win[fi]) +
                                (static_cast<std::size_t>(g) * k_seal_ring + rbase) * k_d;

    float mu[4], mu_hat[4];
    pairwise_mean_16(win_blk, lane, mu);
    uint16_t m_bf16 = 0u;
    uint16_t u_pack = 0u;
    quantize_bms_mean(mu, m_bf16, u_pack, mu_hat);

    if (slot == 0) {
        char* const aux_blk = static_cast<char*>(p.aux[fi]) +
                              (static_cast<std::size_t>(bi) * k_hkv + g) * k_seal_aux_bytes;
        write_bms_aux(aux_blk, p.kv, u_pack, m_bf16, lane);
    }

    float x[4], z[4];
    load_bf16x4(win_blk + slot * k_d + 4 * lane, x);
    uint16_t a_bf16 = 0u;
    prepare_residual(x, mu_hat, z, a_bf16);

    char* const blk = static_cast<char*>(p.cache[fi]) +
                      (static_cast<std::size_t>(bi) * k_hkv + g) * k_blk_bytes;
    auto* const dst_words = reinterpret_cast<uint32_t*>(blk + slot * B * 16);
    char* const vit_smem = smc + warp * ViterbiWarpSmem<B>::k_bytes;
    seal_viterbi_warp<B>(z, dst_words, vit_smem, lane);
    if (lane == 0) reinterpret_cast<uint16_t*>(blk + B * 256)[slot] = a_bf16;
}

__global__ void __launch_bounds__(256)
compact_seal_kernel(uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
                    uint16_t* __restrict__ k_win, uint16_t* __restrict__ v_win,
                    int64_t pos0_val, const int64_t* __restrict__ pos_ptr, int path_len,
                    uint64_t path_pack) {
    const int g = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t pos0 = pos_ptr != nullptr ? *pos_ptr : pos0_val;

    auto row_ptr = [&](uint16_t* sink, uint16_t* win, int64_t p) -> uint16_t* {
        if (p < k_seal_sink) {
            return sink + (static_cast<std::size_t>(g) * k_seal_sink + static_cast<std::size_t>(p)) * k_d;
        }
        const std::size_t rslot = static_cast<std::size_t>((p - k_seal_sink) & (k_seal_ring - 1));
        return win + (static_cast<std::size_t>(g) * k_seal_ring + rslot) * k_d;
    };

    for (int k = 0; k < path_len; ++k) {
        const int src_i = static_cast<int>((path_pack >> (8 * k)) & 0xFFu);
        if (src_i == k) continue;
        const int64_t src_p = pos0 + src_i;
        const int64_t dst_p = pos0 + k;
        *reinterpret_cast<uint2*>(row_ptr(k_sink, k_win, dst_p) + 4 * lane) =
            *reinterpret_cast<const uint2*>(row_ptr(k_sink, k_win, src_p) + 4 * lane);
        *reinterpret_cast<uint2*>(row_ptr(v_sink, v_win, dst_p) + 4 * lane) =
            *reinterpret_cast<const uint2*>(row_ptr(v_sink, v_win, src_p) + 4 * lane);
    }
}

template <int B>
void launch_pack_seal_blocks(const uint16_t* src, const uint16_t* win, int64_t pos0,
                             int64_t b_start, int n_blocks, int kv, char* cache, char* aux_cache,
                             cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(PackBlockSmem<B>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(pack_seal_blocks_kernel<B>, k_smem);
        return true;
    });
    const unsigned grid = static_cast<unsigned>(n_blocks * k_hkv);
    pack_seal_blocks_kernel<B><<<grid, k_pack_nt, k_smem, stream>>>(
        src, win, pos0, b_start, n_blocks, kv, cache, aux_cache);
    CUDA_CHECK(cudaGetLastError());
}

template <int B>
void launch_seal_step(const SealStepParams& p, cudaStream_t stream) {
    constexpr std::size_t k_smem = static_cast<std::size_t>(k_pack_nw * ViterbiWarpSmem<B>::k_bytes);
    static cuda::DeviceCache<bool> attr_ok;
    (void)attr_ok.get([] {
        configure_max_smem(seal_step_kernel<B>, k_smem);
        return true;
    });
    const int total_warps = p.m * p.count * k_hkv;
    const unsigned grid = static_cast<unsigned>((total_warps + k_pack_nw - 1) / k_pack_nw);
    seal_step_kernel<B><<<grid, k_pack_nt, k_smem, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

template <int B_K, int B_V>
void run_pack_seal(const PackKv& args, cudaStream_t stream) {
    const int64_t n_end = args.pos0 + args.tokens;
    const int64_t earliest = std::max<int64_t>(k_seal_sink, args.pos0 - k_seal_delta);
    const int64_t b_start = (earliest / k_seal_blk);
    const int64_t b_end = n_end / k_seal_blk;
    if (b_end > b_start) {
        const int n_blocks = static_cast<int>(b_end - b_start);
        launch_pack_seal_blocks<B_K>(static_cast<const uint16_t*>(args.k),
                                     static_cast<const uint16_t*>(args.k_win), args.pos0, b_start,
                                     n_blocks, 0, static_cast<char*>(args.k_cache),
                                     static_cast<char*>(args.aux_cache), stream);
        launch_pack_seal_blocks<B_V>(static_cast<const uint16_t*>(args.v),
                                     static_cast<const uint16_t*>(args.v_win), args.pos0, b_start,
                                     n_blocks, 1, static_cast<char*>(args.v_cache),
                                     static_cast<char*>(args.aux_cache), stream);
    }

    const int64_t sink_lo = args.pos0 < k_seal_sink ? args.pos0 : k_seal_sink;
    const int64_t sink_hi = n_end < k_seal_sink ? n_end : k_seal_sink;
    const int sink_n = static_cast<int>(sink_hi > sink_lo ? (sink_hi - sink_lo) : 0);
    const int64_t ring_lo = std::max<int64_t>({args.pos0, int64_t{k_seal_sink}, n_end - k_seal_ring});
    const int ring_n = static_cast<int>(n_end > ring_lo ? (n_end - ring_lo) : 0);
    const int total_toks = sink_n + ring_n;
    if (total_toks > 0) {
        const unsigned grid = static_cast<unsigned>((total_toks * k_hkv + 7) / 8);
        pack_seal_tail_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(args.k), static_cast<const uint16_t*>(args.v),
            args.tokens, args.pos0, static_cast<uint16_t*>(args.k_sink),
            static_cast<uint16_t*>(args.v_sink), static_cast<uint16_t*>(args.k_win),
            static_cast<uint16_t*>(args.v_win));
        CUDA_CHECK(cudaGetLastError());
    }
}

template <int B_K, int B_V>
void run_seal_step(const SealStep& args, cudaStream_t stream) {
    for (int base = 0; base < args.full_visits; base += k_seal_batch_visits) {
        const int n = std::min(k_seal_batch_visits, args.full_visits - base);
        SealStepParams pk{};
        pk.pos = args.pos;
        pk.m = args.m;
        pk.kv = 0;
        pk.count = n;
        SealStepParams pv{};
        pv.pos = args.pos;
        pv.m = args.m;
        pv.kv = 1;
        pv.count = n;
        for (int i = 0; i < n; ++i) {
            const int src = base + i;
            pk.cache[i] = args.k_cache[src];
            pk.aux[i] = args.aux_cache[src];
            pk.win[i] = args.k_win[src];
            pv.cache[i] = args.v_cache[src];
            pv.aux[i] = args.aux_cache[src];
            pv.win[i] = args.v_win[src];
        }
        launch_seal_step<B_K>(pk, stream);
        launch_seal_step<B_V>(pv, stream);
    }
}

}  // namespace

void pack_seal_kv_impl(const PackKv& args, Stream stream) {
    if (args.tokens <= 0) return;
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        run_pack_seal<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

void seal_step_impl(const SealStep& args, Stream stream) {
    auto s = static_cast<cudaStream_t>(stream);
    dispatch_seal_format(args.format, [&](auto tag) {
        run_seal_step<decltype(tag)::k_bk, decltype(tag)::k_bv>(args, s);
    });
}

void compact_seal_impl(const CompactKv& args, uint64_t path_pack, Stream stream) {
    auto s = static_cast<cudaStream_t>(stream);
    compact_seal_kernel<<<1, k_hkv * 32, 0, s>>>(
        static_cast<uint16_t*>(args.k_sink), static_cast<uint16_t*>(args.v_sink),
        static_cast<uint16_t*>(args.k_win), static_cast<uint16_t*>(args.v_win), args.pos0,
        args.pos, args.path_len, path_pack);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace seppia::kernels::attn::detail
