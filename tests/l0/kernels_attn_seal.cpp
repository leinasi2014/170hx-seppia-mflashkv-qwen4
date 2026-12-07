#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_qsa.h"
#include "l0_common.h"
#include "models/inkling2/arch.h"
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_hq = seppia::models::inkling2::k_q_heads;
constexpr int k_hkv = seppia::models::inkling2::k_kv_heads;
constexpr int k_gqa = attn::k_gqa;
constexpr int k_d = seppia::models::inkling2::k_head_dim;
constexpr int k_rd = attn::k_rel_dim;
constexpr int k_re = attn::k_rel_extent;
constexpr int k_cols = attn::k_proj_cols_full;
constexpr int k_p = kv::k_seal_sink_tokens;
constexpr int k_w_ring = kv::k_seal_ring_tokens;
constexpr int k_blk = kv::k_seal_block_tokens;
constexpr uint64_t k_sign_lo = 0x2638575833613CF3ULL;
constexpr uint64_t k_sign_hi = 0x1D8EB24658C92DBFULL;

constexpr std::array<uint16_t, 64> k_cptc10_tab64 = {
    0x46C0u, 0x4600u, 0x45A0u, 0x4560u, 0x4520u, 0x44E0u, 0x44C0u, 0x44A0u,
    0x4480u, 0x4460u, 0x4440u, 0x4420u, 0x43E0u, 0x43A0u, 0x4380u, 0x4340u,
    0x4300u, 0x42E0u, 0x42A0u, 0x4280u, 0x4260u, 0x4220u, 0x4200u, 0x41C0u,
    0x41A0u, 0x4180u, 0x4160u, 0x4140u, 0x4100u, 0x40E0u, 0x40C0u, 0x40A0u,
    0x4080u, 0x4040u, 0x4020u, 0x4000u, 0x3FA0u, 0x3F60u, 0x3F20u, 0x3EC0u,
    0x3E80u, 0x3E40u, 0x3DE0u, 0x3DA0u, 0x3D60u, 0x3D20u, 0x3CE0u, 0x3C80u,
    0x3C40u, 0x3C00u, 0x3B80u, 0x3B00u, 0x3A40u, 0x39C0u, 0x3940u, 0x38C0u,
    0x3800u, 0x3700u, 0x3600u, 0x3500u, 0x3300u, 0x3100u, 0x2C00u, 0x0000u,
};

double cptc10_lut(uint32_t w) noexcept {
    const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
    const uint32_t h = x0 + x1;
    const uint16_t bits = (h < 64u) ? k_cptc10_tab64[h]
                                    : static_cast<uint16_t>(k_cptc10_tab64[126u - h] | 0x8000u);
    return static_cast<double>(f16_to_f32(bits));
}

double seal_sign(int d) noexcept {
    const uint64_t m = (d < 64) ? k_sign_lo : k_sign_hi;
    return ((m >> (d & 63)) & 1ULL) ? 1.0 : -1.0;
}

void fwht128_cpu(std::array<double, k_d>& x) noexcept {
    for (int len = 1; len < k_d; len <<= 1) {
        for (int i = 0; i < k_d; i += 2 * len) {
            for (int j = 0; j < len; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

std::array<double, k_d> rotate_seal_cpu(const std::array<double, k_d>& in) noexcept {
    const double s = 1.0 / std::sqrt(static_cast<double>(k_d));
    std::array<double, k_d> x{};
    for (int d = 0; d < k_d; ++d) x[d] = in[d] * seal_sign(d) * s;
    fwht128_cpu(x);
    return x;
}

std::array<double, k_d> unrotate_seal_cpu(const std::array<double, k_d>& in) noexcept {
    const double s = 1.0 / std::sqrt(static_cast<double>(k_d));
    std::array<double, k_d> x = in;
    fwht128_cpu(x);
    for (int d = 0; d < k_d; ++d) x[d] *= seal_sign(d) * s;
    return x;
}

int bits_of(kv::Format fmt, bool is_val) noexcept {
    switch (fmt) {
        case kv::Format::seal4:  return 4;
        case kv::Format::seal42: return is_val ? 2 : 4;
        case kv::Format::seal3:  return 3;
        case kv::Format::seal2:  return 2;
        default: return 0;
    }
}

std::array<double, k_d> decode_sealed_row(const std::vector<uint8_t>& cache,
                                          const std::vector<uint8_t>& aux, int b, bool is_val,
                                          int bi, int g, int slot) {
    const std::size_t blk_bytes = static_cast<std::size_t>(b * 256 + 32);
    const uint8_t* blk = cache.data() + (static_cast<std::size_t>(bi) * k_hkv + g) * blk_bytes;
    const uint8_t* ab = aux.data() + (static_cast<std::size_t>(bi) * k_hkv + g) * 144;

    uint16_t a_bits = 0;
    std::memcpy(&a_bits, blk + b * 256 + 2 * slot, 2);
    const double a = static_cast<double>(bf16_to_f32(a_bits));

    uint16_t m_bits = 0;
    std::memcpy(&m_bits, ab + 128 + (is_val ? 2 : 0), 2);
    const double m = static_cast<double>(bf16_to_f32(m_bits));
    const uint8_t* u_ptr = ab + (is_val ? 64 : 0);

    std::vector<uint32_t> words(4 * b, 0u);
    std::memcpy(words.data(), blk + slot * b * 16, static_cast<std::size_t>(4 * b) * 4);
    const int nbits = 128 * b;

    std::array<double, k_d> out{};
    for (int d = 0; d < k_d; ++d) {
        uint32_t w = 0u;
        for (int i = 0; i < 10; ++i) {
            const int bit = (b * d + i) % nbits;
            w |= ((words[bit >> 5] >> (bit & 31)) & 1u) << i;
        }
        const int u = (u_ptr[d >> 1] >> (4 * (d & 1))) & 0xF;
        out[d] = a * cptc10_lut(w) + m * static_cast<double>(u - 8);
    }
    return out;
}

std::array<double, k_d> read_3region_row(const std::vector<uint8_t>& cache,
                                         const std::vector<uint8_t>& aux,
                                         const std::vector<uint16_t>& sink,
                                         const std::vector<uint16_t>& win, kv::Format fmt,
                                         bool is_val, int n_total, int g, int pos) {
    const int m_cut = kv::seal_boundary(n_total);
    std::array<double, k_d> out{};
    if (pos < k_p) {
        const std::size_t off = (static_cast<std::size_t>(g) * k_p + pos) * k_d;
        for (int d = 0; d < k_d; ++d) out[d] = static_cast<double>(bf16_to_f32(sink[off + d]));
        return out;
    }
    if (pos < m_cut) {
        return decode_sealed_row(cache, aux, bits_of(fmt, is_val), is_val, pos / k_blk, g,
                                 pos % k_blk);
    }
    const int rslot = (pos - k_p) & (k_w_ring - 1);
    const std::size_t off = (static_cast<std::size_t>(g) * k_w_ring + rslot) * k_d;
    for (int d = 0; d < k_d; ++d) out[d] = static_cast<double>(bf16_to_f32(win[off + d]));
    return out;
}

void pack_sealed_chunk(const GpuContext& ctx, kv::Format fmt, const void* k_in, const void* v_in,
                       int tokens, int pos0, void* k_cache, void* v_cache, void* aux_cache,
                       void* k_sink, void* v_sink, void* k_win, void* v_win) {
    attn::PackKv pk{};
    pk.format = fmt;
    pk.k = k_in;
    pk.v = v_in;
    pk.tokens = tokens;
    pk.pos0 = pos0;
    pk.k_cache = k_cache;
    pk.v_cache = v_cache;
    pk.aux_cache = aux_cache;
    pk.k_sink = k_sink;
    pk.v_sink = v_sink;
    pk.k_win = k_win;
    pk.v_win = v_win;
    attn::pack_kv(pk, ctx.stream.get());
}

void cpu_seal_half_block_ref(const uint16_t* win_rows, int row_stride, int b, int kv_slot,
                             uint8_t* blk_out, uint8_t* aux_out);

bool test_pack_and_seal_step(const GpuContext& ctx, Rng& rng) {
    const int total = 600;
    const int chunk0 = 237;
    const int chunk1 = total - chunk0;
    std::vector<float> kh(static_cast<std::size_t>(total) * k_hkv * k_d);
    std::vector<float> vh(static_cast<std::size_t>(total) * k_hkv * k_d);
    for (int t = 0; t < total; ++t) {
        for (int g = 0; g < k_hkv; ++g) {
            for (int d = 0; d < k_d; ++d) {
                const double mu_k = 1.2 * std::sin(0.11 * d + g);
                const double mu_v = 0.5 * std::cos(0.07 * d + g);
                const std::size_t idx = (static_cast<std::size_t>(t) * k_hkv + g) * k_d + d;
                kh[idx] = round_bf16_f32(static_cast<float>(mu_k + 0.4 * rng.normal()));
                vh[idx] = round_bf16_f32(static_cast<float>(mu_v + 0.6 * rng.normal()));
            }
        }
    }
    const std::vector<uint16_t> k_bf16 = to_bf16(kh);
    const std::vector<uint16_t> v_bf16 = to_bf16(vh);

    double prev_k_mse = 0.0;
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const kv::Spec sp = kv::spec(fmt);
        const std::size_t nblks = kv::blocks(fmt, total);
        DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
        DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
        DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
        DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
        DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
        DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
        DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);

        const std::size_t c0_elems = static_cast<std::size_t>(chunk0) * k_hkv * k_d;
        DeviceArray<uint16_t> dk0(std::span<const uint16_t>(k_bf16.data(), c0_elems));
        DeviceArray<uint16_t> dv0(std::span<const uint16_t>(v_bf16.data(), c0_elems));
        DeviceArray<uint16_t> dk1(std::span<const uint16_t>(k_bf16.data() + c0_elems,
                                                            k_bf16.size() - c0_elems));
        DeviceArray<uint16_t> dv1(std::span<const uint16_t>(v_bf16.data() + c0_elems,
                                                            v_bf16.size() - c0_elems));

        pack_sealed_chunk(ctx, fmt, dk0.get(), dv0.get(), chunk0, 0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
        pack_sealed_chunk(ctx, fmt, dk1.get(), dv1.get(), chunk1, chunk0, dk.get(), dv.get(),
                          da.get(), dks.get(), dvs.get(), dkw.get(), dvw.get());
        ctx.sync();

        const auto hk = dk.download();
        const auto hv = dv.download();
        const auto ha = da.download();

        double k_mse = 0.0;
        double v_mse = 0.0;
        std::size_t cnt = 0;
        for (int t = k_p; t < (total / k_blk) * k_blk; ++t) {
            for (int g = 0; g < k_hkv; ++g) {
                std::array<double, k_d> rk{}, rv{};
                for (int d = 0; d < k_d; ++d) {
                    const std::size_t idx = (static_cast<std::size_t>(t) * k_hkv + g) * k_d + d;
                    rk[d] = kh[idx];
                    rv[d] = vh[idx];
                }
                const auto exp_k = rotate_seal_cpu(rk);
                const auto exp_v = rotate_seal_cpu(rv);
                const auto got_k = decode_sealed_row(hk, ha, bits_of(fmt, false), false, t / k_blk, g, t % k_blk);
                const auto got_v = decode_sealed_row(hv, ha, bits_of(fmt, true), true, t / k_blk, g, t % k_blk);
                for (int d = 0; d < k_d; ++d) {
                    k_mse += (got_k[d] - exp_k[d]) * (got_k[d] - exp_k[d]);
                    v_mse += (got_v[d] - exp_v[d]) * (got_v[d] - exp_v[d]);
                    ++cnt;
                }
            }
        }
        k_mse /= static_cast<double>(cnt);
        v_mse /= static_cast<double>(cnt);
        std::printf("PASS pack_seal %s: k_mse=%.6f v_mse=%.6f\n",
                    std::string(kv::name_of(fmt)).c_str(), k_mse, v_mse);
        if (fmt == kv::Format::seal4) {
            SEPPIA_TEST_CHECK(k_mse < 0.005 && v_mse < 0.01);
        } else if (fmt == kv::Format::seal42) {
            SEPPIA_TEST_CHECK(std::fabs(k_mse - prev_k_mse) < 1e-9);
            SEPPIA_TEST_CHECK(v_mse < 0.08);
        } else if (fmt == kv::Format::seal3) {
            SEPPIA_TEST_CHECK(k_mse > prev_k_mse && k_mse < 0.02);
        } else {
            SEPPIA_TEST_CHECK(k_mse > prev_k_mse && k_mse < 0.06);
        }
        prev_k_mse = k_mse;

        DeviceArray<uint8_t> dk_step(nblks * k_hkv * sp.k_block_bytes);
        DeviceArray<uint8_t> dv_step(nblks * k_hkv * sp.v_block_bytes);
        DeviceArray<uint8_t> da_step(nblks * k_hkv * sp.aux_block_bytes);
        DeviceArray<int64_t> dpos(1);
        for (int s = 0; s < 16; s += 4) {
            const int64_t p0_step = 384 + kv::k_seal_distance_tokens + s;
            dpos.upload(std::vector<int64_t>{p0_step});
            attn::SealStep ss{};
            ss.format = fmt;
            ss.pos = dpos.get();
            ss.m = 4;
            for (int fi = 0; fi < seppia::models::inkling2::k_full_visits; ++fi) {
                ss.k_cache[fi] = dk_step.get();
                ss.v_cache[fi] = dv_step.get();
                ss.aux_cache[fi] = da_step.get();
                ss.k_win[fi] = dkw.get();
                ss.v_win[fi] = dvw.get();
            }
            attn::seal_step(ss, ctx.stream.get());
            ctx.sync();
        }
        const auto hks_step = dk_step.download();
        const auto hvs_step = dv_step.download();
        const auto has_step = da_step.download();
        const int bi = 24;
        const std::size_t k_off = static_cast<std::size_t>(bi) * k_hkv * sp.k_block_bytes;
        const std::size_t v_off = static_cast<std::size_t>(bi) * k_hkv * sp.v_block_bytes;
        const std::size_t a_off = static_cast<std::size_t>(bi) * k_hkv * sp.aux_block_bytes;
        SEPPIA_TEST_CHECK(std::memcmp(hk.data() + k_off, hks_step.data() + k_off,
                                      k_hkv * sp.k_block_bytes) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(hv.data() + v_off, hvs_step.data() + v_off,
                                      k_hkv * sp.v_block_bytes) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(ha.data() + a_off, has_step.data() + a_off,
                                      k_hkv * sp.aux_block_bytes) == 0);

        const auto hkw = dkw.download();
        const auto hvw = dvw.download();
        const int bk = bits_of(fmt, false);
        const int bv = bits_of(fmt, true);
        std::vector<uint8_t> ref_k(sp.k_block_bytes);
        std::vector<uint8_t> ref_v(sp.v_block_bytes);
        std::vector<uint8_t> ref_a(sp.aux_block_bytes);
        const int rbase = (bi * k_blk - k_p) & (k_w_ring - 1);
        for (int g = 0; g < k_hkv; ++g) {
            const std::size_t win_off =
                (static_cast<std::size_t>(g) * k_w_ring + static_cast<std::size_t>(rbase)) * k_d;
            std::fill(ref_a.begin(), ref_a.end(), uint8_t{0});
            cpu_seal_half_block_ref(hkw.data() + win_off, k_d, bk, 0, ref_k.data(), ref_a.data());
            cpu_seal_half_block_ref(hvw.data() + win_off, k_d, bv, 1, ref_v.data(), ref_a.data());
            SEPPIA_TEST_CHECK(std::memcmp(hk.data() + k_off + static_cast<std::size_t>(g) * sp.k_block_bytes,
                                          ref_k.data(), sp.k_block_bytes) == 0);
            SEPPIA_TEST_CHECK(std::memcmp(hv.data() + v_off + static_cast<std::size_t>(g) * sp.v_block_bytes,
                                          ref_v.data(), sp.v_block_bytes) == 0);
            SEPPIA_TEST_CHECK(std::memcmp(ha.data() + a_off + static_cast<std::size_t>(g) * sp.aux_block_bytes,
                                          ref_a.data(), sp.aux_block_bytes) == 0);
        }
    }
    return true;
}

float cptc10_f32(uint32_t w) noexcept {
    const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
    const uint32_t h = x0 + x1;
    const uint16_t bits = (h < 64u) ? k_cptc10_tab64[h]
                                    : static_cast<uint16_t>(k_cptc10_tab64[126u - h] | 0x8000u);
    return f16_to_f32(bits);
}

std::vector<uint32_t> cpu_viterbi_encode_ref(const std::array<float, 128>& z, int b) {
    const int k_ns = 1 << (10 - b);
    const int k_smask = k_ns - 1;
    const int k_nb = 1 << b;
    constexpr int k_pad = 12;

    std::vector<float> cur(static_cast<std::size_t>(k_ns), 0.0f);
    std::vector<float> nxt(static_cast<std::size_t>(k_ns), 0.0f);
    std::vector<std::vector<uint32_t>> bp(128, std::vector<uint32_t>(static_cast<std::size_t>(k_ns), 0u));

    auto dp_step = [&](float zd, int bp_row) {
        for (int sp = 0; sp < k_ns; ++sp) {
            const int base = (sp << b) & k_smask;
            float best_c = 1e30f;
            uint32_t best_p = 0u;
            for (int p = 0; p < k_nb; ++p) {
                const float cb = cptc10_f32(static_cast<uint32_t>((sp << b) | p));
                const float diff = zd - cb;
                const float cand = std::fmaf(diff, diff, cur[static_cast<std::size_t>(base + p)]);
                if (cand < best_c) {
                    best_c = cand;
                    best_p = static_cast<uint32_t>(p);
                }
            }
            nxt[static_cast<std::size_t>(sp)] = best_c;
            if (bp_row >= 0) bp[static_cast<std::size_t>(bp_row)][static_cast<std::size_t>(sp)] = best_p;
        }
        cur.swap(nxt);
    };

    for (int step = 0; step < 2 * k_pad; ++step) {
        const int d = (128 - k_pad + step) & 127;
        dp_step(z[static_cast<std::size_t>(d)], step >= k_pad ? (step - k_pad) : -1);
    }

    float best_end = 1e30f;
    int best_s = 0;
    for (int s = 0; s < k_ns; ++s) {
        if (cur[static_cast<std::size_t>(s)] < best_end) {
            best_end = cur[static_cast<std::size_t>(s)];
            best_s = s;
        }
    }

    int s_init = best_s;
    for (int step = k_pad - 1; step >= 0; --step) {
        const uint32_t p = bp[static_cast<std::size_t>(step)][static_cast<std::size_t>(s_init)];
        s_init = ((s_init << b) | static_cast<int>(p)) & k_smask;
    }

    for (int s = 0; s < k_ns; ++s) {
        cur[static_cast<std::size_t>(s)] = (s == s_init) ? 0.0f : 1e30f;
    }
    for (int d = 0; d < 128; ++d) dp_step(z[static_cast<std::size_t>(d)], d);

    std::vector<uint32_t> out(static_cast<std::size_t>(4 * b), 0u);
    int s = s_init;
    for (int d = 127; d >= 0; --d) {
        const uint32_t p = bp[static_cast<std::size_t>(d)][static_cast<std::size_t>(s)];
        const int bit = b * d;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        out[static_cast<std::size_t>(wi)] |= (p << sh);
        if (b == 3 && sh + 3 > 32) {
            out[static_cast<std::size_t>(wi + 1)] |= (p >> (32 - sh));
        }
        s = ((s << b) | static_cast<int>(p)) & k_smask;
    }
    return out;
}

float warp_xor_sum_ref(const std::array<float, 32>& lane_vals) noexcept {
    std::array<float, 32> v = lane_vals;
    for (int off = 16; off > 0; off >>= 1) {
        std::array<float, 32> nxt{};
        for (int l = 0; l < 32; ++l) nxt[static_cast<std::size_t>(l)] = v[static_cast<std::size_t>(l)] + v[static_cast<std::size_t>(l ^ off)];
        v = nxt;
    }
    return v[0];
}

void cpu_seal_half_block_ref(const uint16_t* win_rows, int row_stride, int b, int kv_slot,
                             uint8_t* blk_out, uint8_t* aux_out) {
    std::array<float, 128> mu{};
    for (int d = 0; d < 128; ++d) {
        float grp[4];
        for (int g4 = 0; g4 < 4; ++g4) {
            const float r0 = bf16_to_f32(win_rows[(4 * g4 + 0) * row_stride + d]);
            const float r1 = bf16_to_f32(win_rows[(4 * g4 + 1) * row_stride + d]);
            const float r2 = bf16_to_f32(win_rows[(4 * g4 + 2) * row_stride + d]);
            const float r3 = bf16_to_f32(win_rows[(4 * g4 + 3) * row_stride + d]);
            grp[g4] = (r0 + r1) + (r2 + r3);
        }
        mu[static_cast<std::size_t>(d)] = ((grp[0] + grp[1]) + (grp[2] + grp[3])) * 0.0625f;
    }

    float amax = 0.0f;
    for (int d = 0; d < 128; ++d) amax = std::max(amax, std::fabs(mu[static_cast<std::size_t>(d)]));
    const uint16_t m_bf16 = f32_to_bf16(amax * (1.0f / 7.0f));
    const float m_val = bf16_to_f32(m_bf16);

    std::array<float, 128> mu_hat{};
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t pk = 0u;
        if (m_val == 0.0f) {
            pk = 0x8888u;
            for (int e = 0; e < 4; ++e) mu_hat[static_cast<std::size_t>(4 * lane + e)] = 0.0f;
        } else {
            const float inv_m = 1.0f / m_val;
            for (int e = 0; e < 4; ++e) {
                const int d = 4 * lane + e;
                const int rounded = static_cast<int>(std::nearbyintf(mu[static_cast<std::size_t>(d)] * inv_m));
                const int u = std::clamp(rounded + 8, 0, 15);
                pk |= static_cast<uint32_t>(u) << (4 * e);
                mu_hat[static_cast<std::size_t>(d)] = m_val * static_cast<float>(u - 8);
            }
        }
        const uint16_t u16 = static_cast<uint16_t>(pk);
        std::memcpy(aux_out + kv_slot * 64 + 2 * lane, &u16, 2);
    }
    std::memcpy(aux_out + 128 + kv_slot * 2, &m_bf16, 2);
    if (kv_slot == 1) std::memset(aux_out + 132, 0, 12);

    for (int slot = 0; slot < k_blk; ++slot) {
        std::array<float, 128> r{};
        std::array<float, 32> lane_sum{};
        for (int lane = 0; lane < 32; ++lane) {
            for (int e = 0; e < 4; ++e) {
                const int d = 4 * lane + e;
                r[static_cast<std::size_t>(d)] =
                    bf16_to_f32(win_rows[slot * row_stride + d]) - mu_hat[static_cast<std::size_t>(d)];
            }
            const int d0 = 4 * lane;
            lane_sum[static_cast<std::size_t>(lane)] =
                r[static_cast<std::size_t>(d0)] + r[static_cast<std::size_t>(d0 + 1)] +
                r[static_cast<std::size_t>(d0 + 2)] + r[static_cast<std::size_t>(d0 + 3)];
        }
        const float e_bar = warp_xor_sum_ref(lane_sum) * (1.0f / 128.0f);

        std::array<float, 32> lane_ss{};
        for (int lane = 0; lane < 32; ++lane) {
            float ss = 0.0f;
            for (int e = 0; e < 4; ++e) {
                const float df = r[static_cast<std::size_t>(4 * lane + e)] - e_bar;
                ss = std::fmaf(df, df, ss);
            }
            lane_ss[static_cast<std::size_t>(lane)] = ss;
        }
        const float rho = std::max(std::sqrt(warp_xor_sum_ref(lane_ss) * (1.0f / 128.0f)), 1e-12f);
        const uint16_t a_bf16 = f32_to_bf16(rho * 0.5f);
        const float inv_scale = 2.0f / rho;
        std::array<float, 128> z{};
        for (int d = 0; d < 128; ++d) {
            z[static_cast<std::size_t>(d)] = f16_to_f32(f32_to_f16(r[static_cast<std::size_t>(d)] * inv_scale));
        }

        const std::vector<uint32_t> words = cpu_viterbi_encode_ref(z, b);
        std::memcpy(blk_out + slot * b * 16, words.data(), words.size() * sizeof(uint32_t));
        std::memcpy(blk_out + b * 256 + 2 * slot, &a_bf16, 2);
    }
}

bool test_gqa_viterbi_bit_exact(const GpuContext& ctx, Rng& rng) {
    const attn::GqaShape shape{16, 2, attn::k_gqa_head_dim};
    constexpr int k_blocks = 4;
    constexpr int k_b0 = k_p / k_blk;
    constexpr int k_pos0 = k_p + kv::k_seal_distance_tokens;
    constexpr int k_tokens = k_blocks * k_blk;
    const int cap = k_pos0 + k_tokens;

    std::vector<uint16_t> h_kwin(static_cast<std::size_t>(shape.kv_heads) * k_w_ring * shape.head_dim, 0u);
    std::vector<uint16_t> h_vwin(h_kwin.size(), 0u);
    for (int g = 0; g < shape.kv_heads; ++g) {
        for (int bi_l = 0; bi_l < k_blocks; ++bi_l) {
            for (int slot = 0; slot < k_blk; ++slot) {
                const int rslot = bi_l * k_blk + slot;
                const std::size_t row_off =
                    (static_cast<std::size_t>(g) * k_w_ring + static_cast<std::size_t>(rslot)) *
                    static_cast<std::size_t>(shape.head_dim);
                for (int d = 0; d < shape.head_dim; ++d) {
                    float k_val = 0.0f;
                    float v_val = 0.0f;
                    if (bi_l == 1) {
                        if (slot == 0) {
                            k_val = 0.0f;
                            v_val = 0.0f;
                        } else if (slot == 1) {
                            k_val = 1.0f;
                            v_val = -1.0f;
                        } else if (slot == 2) {
                            k_val = (d & 1) ? -1.0f : 1.0f;
                            v_val = (d & 2) ? 0.5f : -0.5f;
                        } else if (slot == 3) {
                            k_val = cptc10_f32(static_cast<uint32_t>(d & 127));
                            v_val = cptc10_f32(static_cast<uint32_t>((d + 37) & 127));
                        } else {
                            k_val = static_cast<float>(((d + slot) % 5) - 2);
                            v_val = static_cast<float>(((d * 3 + slot) % 5) - 2) * 0.5f;
                        }
                    } else if (bi_l == 2) {
                        k_val = 0.0f;
                        v_val = 0.0f;
                    } else if (bi_l == 3) {
                        k_val = 1.5f + 0.05f * static_cast<float>(rng.normal());
                        v_val = -0.75f + 0.05f * static_cast<float>(rng.normal());
                    } else {
                        const double mu_k = 0.9 * std::sin(0.13 * d + g);
                        const double mu_v = 0.6 * std::cos(0.09 * d + g);
                        k_val = static_cast<float>(mu_k + 0.5 * rng.normal());
                        v_val = static_cast<float>(mu_v + 0.7 * rng.normal());
                    }
                    h_kwin[row_off + static_cast<std::size_t>(d)] = f32_to_bf16(k_val);
                    h_vwin[row_off + static_cast<std::size_t>(d)] = f32_to_bf16(v_val);
                }
            }
        }
    }

    DeviceArray<uint16_t> d_ksrc(static_cast<std::size_t>(k_tokens) * shape.kv_heads * shape.head_dim);
    DeviceArray<uint16_t> d_vsrc(d_ksrc.count());
    DeviceArray<uint16_t> d_ksink(static_cast<std::size_t>(shape.kv_heads) * k_p * shape.head_dim);
    DeviceArray<uint16_t> d_vsink(d_ksink.count());

    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const std::size_t nblks = kv::blocks(fmt, cap);
        const std::size_t kb = attn::gqa_seal_k_block_bytes(fmt, shape.head_dim);
        const std::size_t vb = attn::gqa_seal_v_block_bytes(fmt, shape.head_dim);
        const std::size_t ab = attn::gqa_seal_aux_block_bytes(shape.head_dim);
        const int bk = attn::gqa_seal_k_bits(fmt);
        const int bv = attn::gqa_seal_v_bits(fmt);

        DeviceArray<uint16_t> d_kwin(h_kwin);
        DeviceArray<uint16_t> d_vwin(h_vwin);
        DeviceArray<uint8_t> dk_pack(nblks * shape.kv_heads * kb);
        DeviceArray<uint8_t> dv_pack(nblks * shape.kv_heads * vb);
        DeviceArray<uint8_t> da_pack(nblks * shape.kv_heads * ab);

        attn::GqaPackKv pk{};
        pk.format = fmt;
        pk.k = d_ksrc.get();
        pk.v = d_vsrc.get();
        pk.tokens = k_tokens;
        pk.pos0 = k_pos0;
        pk.k_cache = dk_pack.get();
        pk.v_cache = dv_pack.get();
        pk.aux_cache = da_pack.get();
        pk.k_sink = d_ksink.get();
        pk.v_sink = d_vsink.get();
        pk.k_win = d_kwin.get();
        pk.v_win = d_vwin.get();
        pk.shape = shape;
        attn::gqa_pack_kv(pk, ctx.stream.get());
        ctx.sync();

        DeviceArray<uint16_t> d_kwin_step(h_kwin);
        DeviceArray<uint16_t> d_vwin_step(h_vwin);
        DeviceArray<uint8_t> dk_step(nblks * shape.kv_heads * kb);
        DeviceArray<uint8_t> dv_step(nblks * shape.kv_heads * vb);
        DeviceArray<uint8_t> da_step(nblks * shape.kv_heads * ab);
        DeviceArray<int64_t> d_pos(1);
        for (int s = 0; s < k_tokens; s += 8) {
            d_pos.upload(std::vector<int64_t>{static_cast<int64_t>(k_pos0 + s)});
            attn::GqaSealStep ss{};
            ss.format = fmt;
            ss.pos = d_pos.get();
            ss.m = 8;
            ss.layers = 1;
            ss.k_cache[0] = dk_step.get();
            ss.v_cache[0] = dv_step.get();
            ss.aux_cache[0] = da_step.get();
            ss.k_win[0] = d_kwin_step.get();
            ss.v_win[0] = d_vwin_step.get();
            ss.shape = shape;
            attn::gqa_seal_step(ss, ctx.stream.get());
            ctx.sync();
        }

        const auto hk_pack = dk_pack.download();
        const auto hv_pack = dv_pack.download();
        const auto ha_pack = da_pack.download();
        const auto hk_step = dk_step.download();
        const auto hv_step = dv_step.download();
        const auto ha_step = da_step.download();

        const std::size_t k_hbytes = static_cast<std::size_t>(bk * 256 + 32);
        const std::size_t v_hbytes = static_cast<std::size_t>(bv * 256 + 32);
        std::vector<uint8_t> ref_k(k_hbytes);
        std::vector<uint8_t> ref_v(v_hbytes);
        std::vector<uint8_t> ref_a(144);

        for (int bi_l = 0; bi_l < k_blocks; ++bi_l) {
            const int bi = k_b0 + bi_l;
            for (int g = 0; g < shape.kv_heads; ++g) {
                for (int h = 0; h < attn::k_gqa_seal_halves; ++h) {
                    const std::size_t hb =
                        (static_cast<std::size_t>(bi) * shape.kv_heads + static_cast<std::size_t>(g)) *
                            attn::k_gqa_seal_halves +
                        static_cast<std::size_t>(h);
                    const std::size_t win_off =
                        (static_cast<std::size_t>(g) * k_w_ring + static_cast<std::size_t>(bi_l * k_blk)) *
                            static_cast<std::size_t>(shape.head_dim) +
                        static_cast<std::size_t>(h * 128);
                    std::fill(ref_a.begin(), ref_a.end(), uint8_t{0});
                    cpu_seal_half_block_ref(h_kwin.data() + win_off, shape.head_dim, bk, 0,
                                            ref_k.data(), ref_a.data());
                    cpu_seal_half_block_ref(h_vwin.data() + win_off, shape.head_dim, bv, 1,
                                            ref_v.data(), ref_a.data());

                    SEPPIA_TEST_CHECK(std::memcmp(hk_pack.data() + hb * k_hbytes, ref_k.data(), k_hbytes) == 0);
                    SEPPIA_TEST_CHECK(std::memcmp(hv_pack.data() + hb * v_hbytes, ref_v.data(), v_hbytes) == 0);
                    SEPPIA_TEST_CHECK(std::memcmp(ha_pack.data() + hb * 144, ref_a.data(), 144) == 0);
                    SEPPIA_TEST_CHECK(std::memcmp(hk_step.data() + hb * k_hbytes, ref_k.data(), k_hbytes) == 0);
                    SEPPIA_TEST_CHECK(std::memcmp(hv_step.data() + hb * v_hbytes, ref_v.data(), v_hbytes) == 0);
                    SEPPIA_TEST_CHECK(std::memcmp(ha_step.data() + hb * 144, ref_a.data(), 144) == 0);
                }
            }
        }
        std::printf("PASS gqa_viterbi_bit_exact %s (K-%db V-%db pack+step == cpu_ref)\n",
                    std::string(kv::name_of(fmt)).c_str(), bk, bv);
    }
    return true;
}

bool test_gqa_seal_blocks_bit_exact(const GpuContext& ctx, Rng& rng) {
    const attn::GqaShape shape{16, 2, attn::k_gqa_head_dim};
    constexpr int k_layers = 18;
    constexpr int k_b_start = 22;
    constexpr int k_n_blocks = 4;
    constexpr int k_pos0 = k_b_start * k_blk + kv::k_seal_distance_tokens;
    constexpr int k_tokens = k_n_blocks * k_blk;
    constexpr int k_cap = k_pos0 + k_tokens + k_blk;
    const std::size_t win_elems =
        static_cast<std::size_t>(shape.kv_heads) * k_w_ring * static_cast<std::size_t>(shape.head_dim);

    std::vector<std::vector<uint16_t>> h_kwin(k_layers, std::vector<uint16_t>(win_elems, 0u));
    std::vector<std::vector<uint16_t>> h_vwin(k_layers, std::vector<uint16_t>(win_elems, 0u));
    for (int li = 0; li < k_layers; ++li) {
        for (int g = 0; g < shape.kv_heads; ++g) {
            for (int bi_l = 0; bi_l < k_n_blocks; ++bi_l) {
                const int bi = k_b_start + bi_l;
                const int rbase = (bi * k_blk - k_p) & (k_w_ring - 1);
                for (int slot = 0; slot < k_blk; ++slot) {
                    const std::size_t row_off =
                        (static_cast<std::size_t>(g) * k_w_ring +
                         static_cast<std::size_t>(rbase + slot)) *
                        static_cast<std::size_t>(shape.head_dim);
                    for (int d = 0; d < shape.head_dim; ++d) {
                        float kv_val = 0.0f;
                        float vv_val = 0.0f;
                        if (bi_l == 1 && (li & 1) == 0) {
                            kv_val = 0.0f;
                            vv_val = 0.0f;
                        } else if (bi_l == 2 && slot == 0) {
                            kv_val = (d & 1) ? -1.0f : 1.0f;
                            vv_val = (d & 2) ? 0.5f : -0.5f;
                        } else {
                            const double mu_k = 0.8 * std::sin(0.11 * d + g + 0.37 * li);
                            const double mu_v = 0.5 * std::cos(0.09 * d + g + 0.29 * li);
                            kv_val = static_cast<float>(mu_k + 0.45 * rng.normal());
                            vv_val = static_cast<float>(mu_v + 0.65 * rng.normal());
                        }
                        h_kwin[static_cast<std::size_t>(li)][row_off + static_cast<std::size_t>(d)] =
                            f32_to_bf16(kv_val);
                        h_vwin[static_cast<std::size_t>(li)][row_off + static_cast<std::size_t>(d)] =
                            f32_to_bf16(vv_val);
                    }
                }
            }
        }
    }

    std::vector<DeviceArray<uint16_t>> d_kwin;
    std::vector<DeviceArray<uint16_t>> d_vwin;
    d_kwin.reserve(k_layers);
    d_vwin.reserve(k_layers);
    for (int li = 0; li < k_layers; ++li) {
        d_kwin.emplace_back(h_kwin[static_cast<std::size_t>(li)]);
        d_vwin.emplace_back(h_vwin[static_cast<std::size_t>(li)]);
    }

    DeviceArray<uint16_t> d_ksrc(
        static_cast<std::size_t>(k_tokens) * shape.kv_heads * static_cast<std::size_t>(shape.head_dim));
    DeviceArray<uint16_t> d_vsrc(d_ksrc.count());
    DeviceArray<uint16_t> d_ksink(
        static_cast<std::size_t>(shape.kv_heads) * k_p * static_cast<std::size_t>(shape.head_dim));
    DeviceArray<uint16_t> d_vsink(d_ksink.count());
    DeviceArray<int64_t> d_pos(1);

    constexpr uint8_t k_sentinel = 0xA5u;
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const std::size_t nblks = kv::blocks(fmt, k_cap);
        const std::size_t kb = attn::gqa_seal_k_block_bytes(fmt, shape.head_dim);
        const std::size_t vb = attn::gqa_seal_v_block_bytes(fmt, shape.head_dim);
        const std::size_t ab = attn::gqa_seal_aux_block_bytes(shape.head_dim);
        const std::size_t k_total = nblks * static_cast<std::size_t>(shape.kv_heads) * kb;
        const std::size_t v_total = nblks * static_cast<std::size_t>(shape.kv_heads) * vb;
        const std::size_t a_total = nblks * static_cast<std::size_t>(shape.kv_heads) * ab;
        const std::vector<uint8_t> k_init(k_total, k_sentinel);
        const std::vector<uint8_t> v_init(v_total, k_sentinel);
        const std::vector<uint8_t> a_init(a_total, k_sentinel);

        std::vector<DeviceArray<uint8_t>> dk_blk, dv_blk, da_blk;
        std::vector<DeviceArray<uint8_t>> dk_step, dv_step, da_step;
        dk_blk.reserve(k_layers);
        dv_blk.reserve(k_layers);
        da_blk.reserve(k_layers);
        dk_step.reserve(k_layers);
        dv_step.reserve(k_layers);
        da_step.reserve(k_layers);
        for (int li = 0; li < k_layers; ++li) {
            dk_blk.emplace_back(k_init);
            dv_blk.emplace_back(v_init);
            da_blk.emplace_back(a_init);
            dk_step.emplace_back(k_init);
            dv_step.emplace_back(v_init);
            da_step.emplace_back(a_init);
        }

        attn::GqaSealBlocks sb{};
        sb.format = fmt;
        sb.b_start = k_b_start;
        sb.n_blocks = k_n_blocks;
        sb.layers = k_layers;
        sb.shape = shape;
        for (int li = 0; li < k_layers; ++li) {
            const auto u = static_cast<std::size_t>(li);
            sb.k_cache[li] = dk_blk[u].get();
            sb.v_cache[li] = dv_blk[u].get();
            sb.aux_cache[li] = da_blk[u].get();
            sb.k_win[li] = d_kwin[u].get();
            sb.v_win[li] = d_vwin[u].get();
        }
        attn::gqa_seal_blocks(sb, ctx.stream.get());
        ctx.sync();

        for (int s = 0; s < k_tokens; s += 8) {
            d_pos.upload(std::vector<int64_t>{static_cast<int64_t>(k_pos0 + s)});
            attn::GqaSealStep ss{};
            ss.format = fmt;
            ss.pos = d_pos.get();
            ss.m = 8;
            ss.layers = k_layers;
            ss.shape = shape;
            for (int li = 0; li < k_layers; ++li) {
                const auto u = static_cast<std::size_t>(li);
                ss.k_cache[li] = dk_step[u].get();
                ss.v_cache[li] = dv_step[u].get();
                ss.aux_cache[li] = da_step[u].get();
                ss.k_win[li] = d_kwin[u].get();
                ss.v_win[li] = d_vwin[u].get();
            }
            attn::gqa_seal_step(ss, ctx.stream.get());
            ctx.sync();
        }

        DeviceArray<uint16_t> d_kwin_pack(h_kwin[0]);
        DeviceArray<uint16_t> d_vwin_pack(h_vwin[0]);
        DeviceArray<uint8_t> dk_pack(k_init);
        DeviceArray<uint8_t> dv_pack(v_init);
        DeviceArray<uint8_t> da_pack(a_init);
        attn::GqaPackKv pk{};
        pk.format = fmt;
        pk.k = d_ksrc.get();
        pk.v = d_vsrc.get();
        pk.tokens = k_tokens;
        pk.pos0 = k_pos0;
        pk.k_cache = dk_pack.get();
        pk.v_cache = dv_pack.get();
        pk.aux_cache = da_pack.get();
        pk.k_sink = d_ksink.get();
        pk.v_sink = d_vsink.get();
        pk.k_win = d_kwin_pack.get();
        pk.v_win = d_vwin_pack.get();
        pk.shape = shape;
        attn::gqa_pack_kv(pk, ctx.stream.get());
        ctx.sync();

        const auto hk_pack = dk_pack.download();
        const auto hv_pack = dv_pack.download();
        const auto ha_pack = da_pack.download();

        const std::size_t k_blk_stride = static_cast<std::size_t>(shape.kv_heads) * kb;
        const std::size_t v_blk_stride = static_cast<std::size_t>(shape.kv_heads) * vb;
        const std::size_t a_blk_stride = static_cast<std::size_t>(shape.kv_heads) * ab;
        const std::size_t k_lo = static_cast<std::size_t>(k_b_start) * k_blk_stride;
        const std::size_t v_lo = static_cast<std::size_t>(k_b_start) * v_blk_stride;
        const std::size_t a_lo = static_cast<std::size_t>(k_b_start) * a_blk_stride;
        const std::size_t k_span = static_cast<std::size_t>(k_n_blocks) * k_blk_stride;
        const std::size_t v_span = static_cast<std::size_t>(k_n_blocks) * v_blk_stride;
        const std::size_t a_span = static_cast<std::size_t>(k_n_blocks) * a_blk_stride;

        const int bk = attn::gqa_seal_k_bits(fmt);
        const int bv = attn::gqa_seal_v_bits(fmt);
        const std::size_t k_hbytes = static_cast<std::size_t>(bk * 256 + 32);
        const std::size_t v_hbytes = static_cast<std::size_t>(bv * 256 + 32);
        std::vector<uint8_t> ref_k(k_hbytes);
        std::vector<uint8_t> ref_v(v_hbytes);
        std::vector<uint8_t> ref_a(144);

        for (int li = 0; li < k_layers; ++li) {
            const auto u = static_cast<std::size_t>(li);
            const auto hk_b = dk_blk[u].download();
            const auto hv_b = dv_blk[u].download();
            const auto ha_b = da_blk[u].download();
            const auto hk_s = dk_step[u].download();
            const auto hv_s = dv_step[u].download();
            const auto ha_s = da_step[u].download();

            SEPPIA_TEST_CHECK(std::memcmp(hk_b.data(), hk_s.data(), k_total) == 0);
            SEPPIA_TEST_CHECK(std::memcmp(hv_b.data(), hv_s.data(), v_total) == 0);
            SEPPIA_TEST_CHECK(std::memcmp(ha_b.data(), ha_s.data(), a_total) == 0);

            SEPPIA_TEST_CHECK(std::memcmp(hk_b.data(), k_init.data(), k_lo) == 0);
            SEPPIA_TEST_CHECK(std::memcmp(hv_b.data(), v_init.data(), v_lo) == 0);
            SEPPIA_TEST_CHECK(std::memcmp(ha_b.data(), a_init.data(), a_lo) == 0);
            SEPPIA_TEST_CHECK(
                std::memcmp(hk_b.data() + k_lo + k_span, k_init.data(), k_total - k_lo - k_span) == 0);
            SEPPIA_TEST_CHECK(
                std::memcmp(hv_b.data() + v_lo + v_span, v_init.data(), v_total - v_lo - v_span) == 0);
            SEPPIA_TEST_CHECK(
                std::memcmp(ha_b.data() + a_lo + a_span, a_init.data(), a_total - a_lo - a_span) == 0);

            if (li == 0) {
                SEPPIA_TEST_CHECK(std::memcmp(hk_b.data() + k_lo, hk_pack.data() + k_lo, k_span) == 0);
                SEPPIA_TEST_CHECK(std::memcmp(hv_b.data() + v_lo, hv_pack.data() + v_lo, v_span) == 0);
                SEPPIA_TEST_CHECK(std::memcmp(ha_b.data() + a_lo, ha_pack.data() + a_lo, a_span) == 0);
            }
            if (li == 0 || li == k_layers - 1) {
                for (int bi_l = 0; bi_l < k_n_blocks; ++bi_l) {
                    const int bi = k_b_start + bi_l;
                    const int rbase = (bi * k_blk - k_p) & (k_w_ring - 1);
                    for (int g = 0; g < shape.kv_heads; ++g) {
                        for (int h = 0; h < attn::k_gqa_seal_halves; ++h) {
                            const std::size_t hb =
                                (static_cast<std::size_t>(bi) * shape.kv_heads +
                                 static_cast<std::size_t>(g)) *
                                    attn::k_gqa_seal_halves +
                                static_cast<std::size_t>(h);
                            const std::size_t win_off =
                                (static_cast<std::size_t>(g) * k_w_ring +
                                 static_cast<std::size_t>(rbase)) *
                                    static_cast<std::size_t>(shape.head_dim) +
                                static_cast<std::size_t>(h * 128);
                            std::fill(ref_a.begin(), ref_a.end(), uint8_t{0});
                            cpu_seal_half_block_ref(h_kwin[u].data() + win_off, shape.head_dim, bk,
                                                    0, ref_k.data(), ref_a.data());
                            cpu_seal_half_block_ref(h_vwin[u].data() + win_off, shape.head_dim, bv,
                                                    1, ref_v.data(), ref_a.data());
                            SEPPIA_TEST_CHECK(std::memcmp(hk_b.data() + hb * k_hbytes, ref_k.data(),
                                                          k_hbytes) == 0);
                            SEPPIA_TEST_CHECK(std::memcmp(hv_b.data() + hb * v_hbytes, ref_v.data(),
                                                          v_hbytes) == 0);
                            SEPPIA_TEST_CHECK(std::memcmp(ha_b.data() + hb * 144, ref_a.data(),
                                                          144) == 0);
                        }
                    }
                }
            }
        }
        std::printf("PASS gqa_seal_blocks_bit_exact %s (18L x 4blk ring-wrap == step == pack == cpu)\n",
                    std::string(kv::name_of(fmt)).c_str());
    }

    constexpr int k_qsa_layers = 10;
    constexpr int k_b1 = 24;
    const std::size_t nblks1 = kv::blocks(kv::Format::seal42, k_cap);
    const std::size_t kb42 = attn::gqa_seal_k_block_bytes(kv::Format::seal42, shape.head_dim);
    const std::size_t vb42 = attn::gqa_seal_v_block_bytes(kv::Format::seal42, shape.head_dim);
    const std::size_t ab42 = attn::gqa_seal_aux_block_bytes(shape.head_dim);
    const std::size_t k1_tot = nblks1 * static_cast<std::size_t>(shape.kv_heads) * kb42;
    const std::size_t v1_tot = nblks1 * static_cast<std::size_t>(shape.kv_heads) * vb42;
    const std::size_t a1_tot = nblks1 * static_cast<std::size_t>(shape.kv_heads) * ab42;
    std::vector<DeviceArray<uint8_t>> dk1_b, dv1_b, da1_b, dk1_s, dv1_s, da1_s;
    for (int li = 0; li < k_qsa_layers; ++li) {
        dk1_b.emplace_back(k1_tot);
        dv1_b.emplace_back(v1_tot);
        da1_b.emplace_back(a1_tot);
        dk1_s.emplace_back(k1_tot);
        dv1_s.emplace_back(v1_tot);
        da1_s.emplace_back(a1_tot);
    }
    attn::GqaSealBlocks sb1{};
    sb1.format = kv::Format::seal42;
    sb1.b_start = k_b1;
    sb1.n_blocks = 1;
    sb1.layers = k_qsa_layers;
    sb1.shape = shape;
    for (int li = 0; li < k_qsa_layers; ++li) {
        const auto u = static_cast<std::size_t>(li);
        sb1.k_cache[li] = dk1_b[u].get();
        sb1.v_cache[li] = dv1_b[u].get();
        sb1.aux_cache[li] = da1_b[u].get();
        sb1.k_win[li] = d_kwin[u].get();
        sb1.v_win[li] = d_vwin[u].get();
    }
    attn::gqa_seal_blocks(sb1, ctx.stream.get());
    ctx.sync();

    const int64_t p1 = static_cast<int64_t>(k_b1 * k_blk + kv::k_seal_distance_tokens);
    for (int s = 0; s < k_blk; s += 8) {
        d_pos.upload(std::vector<int64_t>{p1 + s});
        attn::GqaSealStep ss1{};
        ss1.format = kv::Format::seal42;
        ss1.pos = d_pos.get();
        ss1.m = 8;
        ss1.layers = k_qsa_layers;
        ss1.shape = shape;
        for (int li = 0; li < k_qsa_layers; ++li) {
            const auto u = static_cast<std::size_t>(li);
            ss1.k_cache[li] = dk1_s[u].get();
            ss1.v_cache[li] = dv1_s[u].get();
            ss1.aux_cache[li] = da1_s[u].get();
            ss1.k_win[li] = d_kwin[u].get();
            ss1.v_win[li] = d_vwin[u].get();
        }
        attn::gqa_seal_step(ss1, ctx.stream.get());
        ctx.sync();
    }
    for (int li = 0; li < k_qsa_layers; ++li) {
        const auto u = static_cast<std::size_t>(li);
        const auto hk_b = dk1_b[u].download();
        const auto hv_b = dv1_b[u].download();
        const auto ha_b = da1_b[u].download();
        const auto hk_s = dk1_s[u].download();
        const auto hv_s = dv1_s[u].download();
        const auto ha_s = da1_s[u].download();
        SEPPIA_TEST_CHECK(std::memcmp(hk_b.data(), hk_s.data(), k1_tot) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(hv_b.data(), hv_s.data(), v1_tot) == 0);
        SEPPIA_TEST_CHECK(std::memcmp(ha_b.data(), ha_s.data(), a1_tot) == 0);
    }
    std::printf("PASS gqa_seal_blocks_bit_exact seal42 (10L x 1blk = 640 warps == step)\n");
    return true;
}

bool test_compact_seal(const GpuContext& ctx) {
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    std::vector<uint16_t> hks(dks.count()), hvs(dvs.count()), hkw(dkw.count()), hvw(dvw.count());
    for (std::size_t i = 0; i < hks.size(); ++i) {
        hks[i] = static_cast<uint16_t>((i * 17 + 3) & 0xFFFFu);
        hvs[i] = static_cast<uint16_t>((i * 31 + 5) & 0xFFFFu);
    }
    for (std::size_t i = 0; i < hkw.size(); ++i) {
        hkw[i] = static_cast<uint16_t>((i * 23 + 7) & 0xFFFFu);
        hvw[i] = static_cast<uint16_t>((i * 29 + 11) & 0xFFFFu);
    }
    dks.upload(hks);
    dvs.upload(hvs);
    dkw.upload(hkw);
    dvw.upload(hvw);

    DeviceArray<uint8_t> dummy(16);
    attn::CompactKv ck{};
    ck.format = kv::Format::seal2;
    ck.window = 0;
    ck.pos0 = 124;
    ck.m = 8;
    ck.path_len = 4;
    ck.path[0] = 0;
    ck.path[1] = 2;
    ck.path[2] = 5;
    ck.path[3] = 7;
    ck.k_cache = dummy.get();
    ck.v_cache = dummy.get();
    ck.k_sink = dks.get();
    ck.v_sink = dvs.get();
    ck.k_win = dkw.get();
    ck.v_win = dvw.get();
    attn::compact_kv(ck, ctx.stream.get());
    ctx.sync();

    const auto got_ks = dks.download();
    const auto got_vs = dvs.download();
    const auto got_kw = dkw.download();
    const auto got_vw = dvw.download();
    auto read_orig = [&](const std::vector<uint16_t>& s, const std::vector<uint16_t>& w, int g,
                         int pos, int d) {
        if (pos < k_p) return s[(static_cast<std::size_t>(g) * k_p + pos) * k_d + d];
        return w[(static_cast<std::size_t>(g) * k_w_ring + ((pos - k_p) & (k_w_ring - 1))) * k_d + d];
    };
    for (int k = 0; k < 4; ++k) {
        const int src_p = 124 + ck.path[k];
        const int dst_p = 124 + k;
        for (int g = 0; g < k_hkv; ++g) {
            for (int d = 0; d < k_d; ++d) {
                SEPPIA_TEST_EQ(read_orig(got_ks, got_kw, g, dst_p, d),
                               read_orig(hks, hkw, g, src_p, d));
                SEPPIA_TEST_EQ(read_orig(got_vs, got_vw, g, dst_p, d),
                               read_orig(hvs, hvw, g, src_p, d));
            }
        }
    }
    std::printf("PASS compact_seal straddle pos0=124 path=[0,2,5,7]\n");
    return true;
}

bool run_decode_case(const GpuContext& ctx, Rng& rng, kv::Format fmt, int p0, int m, bool tree) {
    const int cap = p0 + m + 32;
    const kv::Spec sp = kv::spec(fmt);
    const std::size_t nblks = kv::blocks(fmt, cap);
    DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
    DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
    DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);

    if (p0 > 0) {
        std::vector<float> kh = randn_bf16(rng, static_cast<std::size_t>(p0) * k_hkv * k_d, 0.5);
        std::vector<float> vh = randn_bf16(rng, static_cast<std::size_t>(p0) * k_hkv * k_d, 0.5);
        DeviceArray<uint16_t> dk_in(to_bf16(kh));
        DeviceArray<uint16_t> dv_in(to_bf16(vh));
        pack_sealed_chunk(ctx, fmt, dk_in.get(), dv_in.get(), p0, 0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
        ctx.sync();
    }

    const auto hk_before = dk.download();
    const auto hv_before = dv.download();
    const auto ha_before = da.download();
    const auto hks_before = dks.download();
    const auto hvs_before = dvs.download();
    const auto hkw_before = dkw.download();
    const auto hvw_before = dvw.download();

    const std::vector<float> proj = randn(rng, static_cast<std::size_t>(m) * k_cols, 0.4);
    const std::vector<float> q_scale = randn(rng, k_hq * k_d, 0.3, 1.0);
    const std::vector<float> r_scale = randn(rng, k_hq * k_rd, 0.3, 1.0);
    const std::vector<float> rel_proj = randn(rng, k_rd * k_re, 0.2);
    const std::vector<float> k_conv = randn(rng, 4 * k_hkv * k_d, 0.2);
    const std::vector<float> v_conv = randn(rng, 4 * k_hkv * k_d, 0.2);
    const std::vector<float> conv_k = randn(rng, 3 * k_hkv * k_d, 0.3);
    const std::vector<float> conv_v = randn(rng, 3 * k_hkv * k_d, 0.3);

    std::vector<uint8_t> tmask(m, 0u);
    std::vector<int8_t> pdelta(m, 0);
    if (tree) {
        const uint8_t pat[8] = {0x01, 0x03, 0x05, 0x0B, 0x13, 0x25, 0x4B, 0x85};
        const int8_t del[8] = {0, 1, 1, 2, 2, 2, 3, 2};
        for (int i = 0; i < m; ++i) {
            tmask[i] = pat[i];
            pdelta[i] = del[i];
        }
    }

    DeviceArray<float> d_proj(proj), d_qs(q_scale), d_rs(r_scale), d_rp(rel_proj);
    DeviceArray<float> d_kc(k_conv), d_vc(v_conv), d_ck(conv_k), d_cv(conv_v);
    DeviceArray<int64_t> d_pos(std::vector<int64_t>{p0});
    DeviceArray<uint8_t> d_tmask(tmask);
    DeviceArray<int8_t> d_pdelta(pdelta);
    DeviceArray<uint16_t> d_out(static_cast<std::size_t>(m) * k_hq * k_d);

    const attn::WorkspaceBytes wb = attn::workspace_bytes(ctx.facts, ctx.paths, m, cap, fmt);
    DeviceArray<uint8_t> d_ws(wb.scratch_bytes);
    DeviceArray<uint32_t> d_cnt(wb.counter_bytes / sizeof(uint32_t));

    attn::Decode dec{};
    dec.proj = d_proj.get();
    dec.m = m;
    dec.q_scale = d_qs.get();
    dec.r_scale = d_rs.get();
    dec.rel_proj = d_rp.get();
    dec.k_conv = d_kc.get();
    dec.v_conv = d_vc.get();
    dec.conv_k_state = d_ck.get();
    dec.conv_v_state = d_cv.get();
    dec.k_cache = dk.get();
    dec.v_cache = dv.get();
    dec.aux_cache = da.get();
    dec.k_sink = dks.get();
    dec.v_sink = dvs.get();
    dec.k_win = dkw.get();
    dec.v_win = dvw.get();
    dec.format = fmt;
    dec.cache_rows = cap;
    dec.pos = d_pos.get();
    dec.window = 0;
    dec.log_scaling = true;
    dec.tree_mask = tree ? d_tmask.get() : nullptr;
    dec.pos_delta = tree ? d_pdelta.get() : nullptr;
    dec.workspace = attn::Workspace{d_ws.get(), wb.scratch_bytes, d_cnt.get(), wb.counter_bytes};
    dec.out = d_out.get();

    attn::decode(dec, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const std::vector<float> got = bf16_download(d_out);
    const auto hks_after = dks.download();
    const auto hvs_after = dvs.download();
    const auto hkw_after = dkw.download();
    const auto hvw_after = dvw.download();

    std::vector<double> ref(got.size(), 0.0);
    auto tau_of = [&](int pos) {
        return 1.0 + 0.1 * std::log(std::max(static_cast<double>(pos + 1) / 8192.0, 1.0));
    };
    for (int g = 0; g < k_hkv; ++g) {
        std::vector<std::array<double, k_d>> k_all(p0 + m), v_all(p0 + m);
        for (int t = 0; t < p0; ++t) {
            k_all[t] = read_3region_row(hk_before, ha_before, hks_before, hkw_before, fmt, false,
                                        p0, g, t);
            v_all[t] = read_3region_row(hv_before, ha_before, hvs_before, hvw_before, fmt, true,
                                        p0, g, t);
        }
        for (int i = 0; i < m; ++i) {
            const int pos = p0 + i;
            if (pos < k_p) {
                const std::size_t off = (static_cast<std::size_t>(g) * k_p + pos) * k_d;
                for (int d = 0; d < k_d; ++d) {
                    k_all[pos][d] = bf16_to_f32(hks_after[off + d]);
                    v_all[pos][d] = bf16_to_f32(hvs_after[off + d]);
                }
            } else {
                const int rslot = (pos - k_p) & (k_w_ring - 1);
                const std::size_t off = (static_cast<std::size_t>(g) * k_w_ring + rslot) * k_d;
                for (int d = 0; d < k_d; ++d) {
                    k_all[pos][d] = bf16_to_f32(hkw_after[off + d]);
                    v_all[pos][d] = bf16_to_f32(hvw_after[off + d]);
                }
            }
        }
        for (int ti = 0; ti < m; ++ti) {
            const int qpos = p0 + (tree ? static_cast<int>(pdelta[ti]) : ti);
            const double tau = tau_of(qpos);
            for (int hq_l = 0; hq_l < k_gqa; ++hq_l) {
                const int hq = g * k_gqa + hq_l;
                std::array<double, k_d> qv{};
                double ss = 0.0;
                for (int d = 0; d < k_d; ++d) {
                    const double v = static_cast<double>(proj[static_cast<std::size_t>(ti) * k_cols + hq * k_d + d]) *
                                     q_scale[hq * k_d + d];
                    qv[d] = v;
                    ss += v * v;
                }
                const double cf = std::min(1.0, 22.627416997969522 / (std::sqrt(ss) + 1e-6));
                for (int d = 0; d < k_d; ++d) {
                    qv[d] = round_bf16_f32(static_cast<float>(round_bf16_f32(static_cast<float>(qv[d] * cf)) * tau));
                }
                const auto qrot = rotate_seal_cpu(qv);

                std::array<double, k_rd> rv{};
                double rss = 0.0;
                for (int k = 0; k < k_rd; ++k) {
                    const double v = static_cast<double>(proj[static_cast<std::size_t>(ti) * k_cols + 6144 + hq * k_rd + k]) *
                                     r_scale[hq * k_rd + k];
                    rv[k] = v;
                    rss += v * v;
                }
                const double rcf = std::min(1.0, 8.0 / (std::sqrt(rss) + 1e-6));
                for (int k = 0; k < k_rd; ++k) {
                    rv[k] = round_bf16_f32(static_cast<float>(round_bf16_f32(static_cast<float>(rv[k] * rcf)) * tau));
                }

                const double sink_logit = proj[static_cast<std::size_t>(ti) * k_cols + 6528 + hq];
                double mx = sink_logit;
                std::vector<double> scores(p0 + m, -1e30);
                for (int j = 0; j < p0 + m; ++j) {
                    int dist = 0;
                    bool ok_j = false;
                    if (j < p0) {
                        dist = qpos - j;
                        ok_j = true;
                    } else {
                        const int ji = j - p0;
                        if (tree) {
                            dist = static_cast<int>(pdelta[ti]) - static_cast<int>(pdelta[ji]);
                            ok_j = (((tmask[ti] >> ji) & 1u) != 0u) && dist >= 0;
                        } else {
                            dist = ti - ji;
                            ok_j = (ji <= ti);
                        }
                    }
                    if (!ok_j) continue;
                    double dot = 0.0;
                    for (int d = 0; d < k_d; ++d) dot += qrot[d] * k_all[j][d];
                    double sc = dot / std::sqrt(static_cast<double>(k_d));
                    if (dist < k_re) {
                        double rb = 0.0;
                        for (int k = 0; k < k_rd; ++k) rb += rv[k] * rel_proj[k * k_re + dist];
                        sc += round_bf16_f32(static_cast<float>(rb));
                    }
                    scores[j] = sc;
                    mx = std::max(mx, sc);
                }
                double den = std::exp(sink_logit - mx);
                std::array<double, k_d> acc{};
                for (int j = 0; j < p0 + m; ++j) {
                    if (scores[j] < -1e20) continue;
                    const double w = std::exp(scores[j] - mx);
                    den += w;
                    for (int d = 0; d < k_d; ++d) acc[d] += w * v_all[j][d];
                }
                for (int d = 0; d < k_d; ++d) acc[d] /= den;
                const auto out_rot = unrotate_seal_cpu(acc);
                for (int d = 0; d < k_d; ++d) {
                    const double gl = proj[static_cast<std::size_t>(ti) * k_cols + 3072 + hq * k_d + d];
                    const double sig = 1.0 / (1.0 + std::exp(-gl));
                    ref[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d] =
                        round_bf16_f32(static_cast<float>(out_rot[d])) * sig;
                }
            }
        }
    }

    char label[128];
    std::snprintf(label, sizeof(label), "decode_seal %s p0=%d m=%d tree=%d",
                  std::string(kv::name_of(fmt)).c_str(), p0, m, tree ? 1 : 0);
    OracleCheck chk{label, 0.025, 0.02, 1.0};
    return chk(got, ref);
}

bool run_prefill_case(const GpuContext& ctx, Rng& rng, kv::Format fmt, int pos0, int t_len,
                      bool fused_rel) {
    const int n_total = pos0 + t_len;
    const kv::Spec sp = kv::spec(fmt);
    const std::size_t nblks = kv::blocks(fmt, n_total);
    DeviceArray<uint8_t> dk(nblks * k_hkv * sp.k_block_bytes);
    DeviceArray<uint8_t> dv(nblks * k_hkv * sp.v_block_bytes);
    DeviceArray<uint8_t> da(nblks * k_hkv * sp.aux_block_bytes);
    DeviceArray<uint16_t> dks(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dvs(static_cast<std::size_t>(k_hkv) * k_p * k_d);
    DeviceArray<uint16_t> dkw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);
    DeviceArray<uint16_t> dvw(static_cast<std::size_t>(k_hkv) * k_w_ring * k_d);

    const std::vector<float> kh = randn_bf16(rng, static_cast<std::size_t>(n_total) * k_hkv * k_d, 0.5);
    const std::vector<float> vh = randn_bf16(rng, static_cast<std::size_t>(n_total) * k_hkv * k_d, 0.5);
    const std::vector<uint16_t> k_bf16 = to_bf16(kh);
    const std::vector<uint16_t> v_bf16 = to_bf16(vh);

    if (pos0 > 0) {
        const std::size_t n0 = static_cast<std::size_t>(pos0) * k_hkv * k_d;
        DeviceArray<uint16_t> dk0(std::span<const uint16_t>(k_bf16.data(), n0));
        DeviceArray<uint16_t> dv0(std::span<const uint16_t>(v_bf16.data(), n0));
        pack_sealed_chunk(ctx, fmt, dk0.get(), dv0.get(), pos0, 0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
    }
    {
        const std::size_t off = static_cast<std::size_t>(pos0) * k_hkv * k_d;
        const std::size_t n1 = static_cast<std::size_t>(t_len) * k_hkv * k_d;
        DeviceArray<uint16_t> dk1(std::span<const uint16_t>(k_bf16.data() + off, n1));
        DeviceArray<uint16_t> dv1(std::span<const uint16_t>(v_bf16.data() + off, n1));
        pack_sealed_chunk(ctx, fmt, dk1.get(), dv1.get(), t_len, pos0, dk.get(), dv.get(), da.get(),
                          dks.get(), dvs.get(), dkw.get(), dvw.get());
        ctx.sync();
    }

    const auto hk = dk.download();
    const auto hv = dv.download();
    const auto ha = da.download();
    const auto hks = dks.download();
    const auto hvs = dvs.download();
    const auto hkw = dkw.download();
    const auto hvw = dvw.download();

    const std::vector<float> qh = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_hq * k_d, 0.5);
    const std::vector<float> rel16 = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_hq * k_rd, 0.4);
    const std::vector<float> rel_proj = randn(rng, k_rd * k_re, 0.2);
    const std::vector<float> proj_f = randn_bf16(rng, static_cast<std::size_t>(t_len) * k_cols, 0.4);

    DeviceArray<uint16_t> dq(to_bf16(qh));
    DeviceArray<uint16_t> drel16(to_bf16(rel16));
    DeviceArray<uint16_t> drel_full(static_cast<std::size_t>(t_len) * k_hq * k_re);
    DeviceArray<float> drp(rel_proj);
    DeviceArray<uint16_t> dproj(to_bf16(proj_f));
    DeviceArray<uint16_t> dout(static_cast<std::size_t>(t_len) * k_hq * k_d);

    if (!fused_rel) {
        attn::rel_logits(drel16.get(), drp.get(), t_len, drel_full.get(), ctx.stream.get());
    }
    attn::Prefill pf{};
    pf.q = dq.get();
    pf.k = dk.get();
    pf.v = dv.get();
    pf.aux = da.get();
    pf.k_sink = dks.get();
    pf.v_sink = dvs.get();
    pf.k_win = dkw.get();
    pf.v_win = dvw.get();
    pf.rel_proj = fused_rel ? drp.get() : nullptr;
    pf.format = fmt;
    pf.kv_len = n_total;
    pf.tokens = t_len;
    pf.pos0 = pos0;
    pf.window = 0;
    pf.rel = fused_rel ? drel16.get() : drel_full.get();
    pf.proj = dproj.get();
    pf.proj_ld = k_cols;
    pf.out = dout.get();
    attn::prefill(pf, ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const std::vector<float> got = bf16_download(dout);
    std::vector<double> ref(got.size(), 0.0);
    for (int g = 0; g < k_hkv; ++g) {
        std::vector<std::array<double, k_d>> k_all(n_total), v_all(n_total);
        for (int t = 0; t < n_total; ++t) {
            k_all[t] = read_3region_row(hk, ha, hks, hkw, fmt, false, n_total, g, t);
            v_all[t] = read_3region_row(hv, ha, hvs, hvw, fmt, true, n_total, g, t);
        }
        for (int ti = 0; ti < t_len; ++ti) {
            const int qpos = pos0 + ti;
            for (int hq_l = 0; hq_l < k_gqa; ++hq_l) {
                const int hq = g * k_gqa + hq_l;
                std::array<double, k_d> qv{};
                for (int d = 0; d < k_d; ++d) {
                    qv[d] = qh[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d];
                }
                const auto qrot = rotate_seal_cpu(qv);
                const double sink_logit = proj_f[static_cast<std::size_t>(ti) * k_cols + 6528 + hq];
                double mx = sink_logit;
                std::vector<double> scores(qpos + 1, -1e30);
                for (int j = 0; j <= qpos; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < k_d; ++d) dot += qrot[d] * k_all[j][d];
                    double sc = dot / std::sqrt(static_cast<double>(k_d));
                    const int dist = qpos - j;
                    if (dist < k_re) {
                        double rb = 0.0;
                        for (int k = 0; k < k_rd; ++k) {
                            const double r = rel16[(static_cast<std::size_t>(ti) * k_hq + hq) * k_rd + k];
                            rb += r * round_bf16_f32(rel_proj[k * k_re + dist]);
                        }
                        sc += round_bf16_f32(static_cast<float>(rb));
                    }
                    scores[j] = sc;
                    mx = std::max(mx, sc);
                }
                double den = std::exp(sink_logit - mx);
                std::array<double, k_d> acc{};
                for (int j = 0; j <= qpos; ++j) {
                    const double w = std::exp(scores[j] - mx);
                    den += w;
                    for (int d = 0; d < k_d; ++d) acc[d] += w * v_all[j][d];
                }
                for (int d = 0; d < k_d; ++d) acc[d] /= den;
                const auto out_rot = unrotate_seal_cpu(acc);
                for (int d = 0; d < k_d; ++d) {
                    const double gl = proj_f[static_cast<std::size_t>(ti) * k_cols + 3072 + hq * k_d + d];
                    const double sig = 1.0 / (1.0 + std::exp(-gl));
                    ref[(static_cast<std::size_t>(ti) * k_hq + hq) * k_d + d] =
                        round_bf16_f32(static_cast<float>(out_rot[d])) * sig;
                }
            }
        }
    }

    char label[128];
    std::snprintf(label, sizeof(label), "prefill_seal %s pos0=%d len=%d fused=%d",
                  std::string(kv::name_of(fmt)).c_str(), pos0, t_len, fused_rel ? 1 : 0);
    OracleCheck chk{label, 0.025, 0.02, 1.0};
    return chk(got, ref);
}

}  // namespace

int main() {
    if (skip_without_gpu()) return 77;
    return seppia::test::run("kernels_attn_seal", [] {
        GpuContext ctx;
        Rng rng(261202036ULL);
        bool ok = true;
        ok &= test_pack_and_seal_step(ctx, rng);
        ok &= test_gqa_viterbi_bit_exact(ctx, rng);
        ok &= test_gqa_seal_blocks_bit_exact(ctx, rng);
        ok &= test_compact_seal(ctx);

        for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
            ok &= run_decode_case(ctx, rng, fmt, 50, 1, false);
            ok &= run_decode_case(ctx, rng, fmt, 300, 1, false);
            ok &= run_decode_case(ctx, rng, fmt, 500, 1, false);
            ok &= run_decode_case(ctx, rng, fmt, 1500, 1, false);
            ok &= run_decode_case(ctx, rng, fmt, 500, 2, false);
            ok &= run_decode_case(ctx, rng, fmt, 500, 4, true);
            ok &= run_decode_case(ctx, rng, fmt, 1500, 8, true);
            ok &= run_prefill_case(ctx, rng, fmt, 0, 500, true);
            ok &= run_prefill_case(ctx, rng, fmt, 517, 153, true);
            ok &= run_prefill_case(ctx, rng, fmt, 517, 153, false);
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
