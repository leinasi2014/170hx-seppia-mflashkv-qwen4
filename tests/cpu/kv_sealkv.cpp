#include "core/host/convert.h"
#include "core/host/math.h"
#include "seppia/gpu.h"
#include "seppia/kv.h"
#include "test_support.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

namespace {

using namespace seppia;

inline constexpr std::array<uint16_t, 64> k_cptc10_tab64_f16 = {
    0x46C0u, 0x4600u, 0x45A0u, 0x4560u, 0x4520u, 0x44E0u, 0x44C0u, 0x44A0u,
    0x4480u, 0x4460u, 0x4440u, 0x4420u, 0x43E0u, 0x43A0u, 0x4380u, 0x4340u,
    0x4300u, 0x42E0u, 0x42A0u, 0x4280u, 0x4260u, 0x4220u, 0x4200u, 0x41C0u,
    0x41A0u, 0x4180u, 0x4160u, 0x4140u, 0x4100u, 0x40E0u, 0x40C0u, 0x40A0u,
    0x4080u, 0x4040u, 0x4020u, 0x4000u, 0x3FA0u, 0x3F60u, 0x3F20u, 0x3EC0u,
    0x3E80u, 0x3E40u, 0x3DE0u, 0x3DA0u, 0x3D60u, 0x3D20u, 0x3CE0u, 0x3C80u,
    0x3C40u, 0x3C00u, 0x3B80u, 0x3B00u, 0x3A40u, 0x39C0u, 0x3940u, 0x38C0u,
    0x3800u, 0x3700u, 0x3600u, 0x3500u, 0x3300u, 0x3100u, 0x2C00u, 0x0000u,
};

float cptc10_val(uint32_t w) noexcept {
    const uint32_t x0 = ((0x39C0u * w) & 0xFFFFu) >> 10;
    const uint32_t x1 = ((0x4E00u * w) & 0xFFFFu) >> 10;
    const uint32_t h = x0 + x1;
    const uint16_t bits = (h < 64u) ? k_cptc10_tab64_f16[h]
                                    : static_cast<uint16_t>(k_cptc10_tab64_f16[126u - h] | 0x8000u);
    return f16_to_f32(bits);
}

void test_codebook_stats() {
    std::set<float> distinct;
    double sum = 0.0;
    double sq = 0.0;
    float lo = 1e30f;
    float hi = -1e30f;
    for (uint32_t w = 0; w < 1024u; ++w) {
        const float v = cptc10_val(w);
        distinct.insert(v);
        sum += v;
        sq += static_cast<double>(v) * v;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        uint32_t f32_bits = 0;
        std::memcpy(&f32_bits, &v, sizeof(f32_bits));
        SEPPIA_TEST_EQ(f32_bits & 0xFFFFu, 0u);
    }
    const double mean = sum / 1024.0;
    const double std_v = std::sqrt(sq / 1024.0 - mean * mean);
    SEPPIA_TEST_EQ(distinct.size(), std::size_t{127});
    SEPPIA_TEST_CHECK(std::fabs(mean) < 1e-12);
    SEPPIA_TEST_CHECK(std::fabs(std_v - 2.000764) < 1e-4);
    SEPPIA_TEST_EQ(lo, -6.75f);
    SEPPIA_TEST_EQ(hi, 6.75f);
}

void test_viterbi_effective_bits() {
    std::array<float, 1024> lut{};
    for (uint32_t w = 0; w < 1024u; ++w) lut[w] = cptc10_val(w);

    uint64_t rng = 0x123456789ABCDEF0ULL;
    auto randn = [&]() -> float {
        auto u = [&]() {
            rng = math::splitmix64(rng);
            return std::max(1e-12, static_cast<double>(rng >> 11) * 0x1.0p-53);
        };
        const double r = std::sqrt(-2.0 * std::log(u()));
        const double th = 2.0 * 3.14159265358979323846 * u();
        return static_cast<float>(2.0 * r * std::cos(th));
    };

    auto run_b = [&](int b, double min_eff_bits) {
        const int ns = 1 << (10 - b);
        const int smask = ns - 1;
        const int nb = 1 << b;
        constexpr int k_pad = 12;
        double total_mse = 0.0;
        constexpr int k_trials = 40;
        for (int tr = 0; tr < k_trials; ++tr) {
            std::array<float, 128> z{};
            for (float& x : z) x = randn();

            std::vector<float> cost(ns, 0.0f), ncost(ns, 1e30f);
            auto dp_step = [&](float zd, uint8_t* bp_row) {
                for (int sp = 0; sp < ns; ++sp) {
                    const int base = (sp << b) & smask;
                    float bc = 1e30f;
                    uint8_t best_p = 0;
                    for (int p = 0; p < nb; ++p) {
                        const float df = zd - lut[(sp << b) | p];
                        const float c = cost[base | p] + df * df;
                        if (c < bc) {
                            bc = c;
                            best_p = static_cast<uint8_t>(p);
                        }
                    }
                    ncost[sp] = bc;
                    if (bp_row) bp_row[sp] = best_p;
                }
                cost.swap(ncost);
            };
            std::vector<std::vector<uint8_t>> mini_bp(k_pad, std::vector<uint8_t>(ns, 0));
            for (int step = 0; step < 2 * k_pad; ++step) {
                dp_step(z[(128 - k_pad + step) & 127],
                        step >= k_pad ? mini_bp[step - k_pad].data() : nullptr);
            }
            int s = static_cast<int>(std::min_element(cost.begin(), cost.end()) - cost.begin());
            for (int step = k_pad - 1; step >= 0; --step) {
                s = ((s << b) | mini_bp[step][s]) & smask;
            }
            const int s_init = s;

            std::fill(cost.begin(), cost.end(), 1e30f);
            cost[s_init] = 0.0f;
            std::vector<std::vector<uint8_t>> bp(128, std::vector<uint8_t>(ns, 0));
            for (int d = 0; d < 128; ++d) dp_step(z[d], bp[d].data());
            std::array<uint8_t, 128> syms{};
            s = s_init;
            for (int d = 127; d >= 0; --d) {
                const uint8_t p = bp[d][s];
                syms[d] = p;
                s = ((s << b) | p) & smask;
            }
            SEPPIA_TEST_EQ(s, s_init);

            std::vector<uint32_t> words(4 * b, 0u);
            for (int d = 0; d < 128; ++d) {
                const int bit = b * d;
                const int wi = bit >> 5;
                const int sh = bit & 31;
                words[wi] |= static_cast<uint32_t>(syms[d]) << sh;
                if (sh + b > 32) words[wi + 1] |= static_cast<uint32_t>(syms[d]) >> (32 - sh);
            }
            double mse = 0.0;
            const int nbits = 128 * b;
            for (int d = 0; d < 128; ++d) {
                uint32_t w = 0;
                for (int i = 0; i < 10; ++i) {
                    const int bit = (b * d + i) % nbits;
                    w |= ((words[bit >> 5] >> (bit & 31)) & 1u) << i;
                }
                const double df = static_cast<double>(z[d]) - lut[w];
                mse += df * df;
            }
            SEPPIA_TEST_CHECK(std::fabs(mse - cost[s_init]) < 1e-3);
            total_mse += mse / 128.0;
        }
        const double eff_bits = -0.5 * std::log2((total_mse / k_trials) / 4.0);
        SEPPIA_TEST_CHECK(eff_bits >= min_eff_bits);
    };

    run_b(4, 3.74);
    run_b(3, 2.72);
    run_b(2, 1.83);
}

void test_bms_roundtrip() {
    std::array<float, 128> mu{};
    for (int d = 0; d < 128; ++d) {
        mu[d] = std::sin(static_cast<float>(d) * 0.17f) * 3.5f;
    }
    float amax = 0.0f;
    for (float x : mu) amax = std::max(amax, std::fabs(x));
    const uint16_t m_bf16 = f32_to_bf16(amax / 7.0f);
    const float m_val = bf16_to_f32(m_bf16);
    float max_err = 0.0f;
    for (int d = 0; d < 128; ++d) {
        const int u = std::clamp(static_cast<int>(std::lrintf(mu[d] / m_val)) + 8, 0, 15);
        const float rec = m_val * static_cast<float>(u - 8);
        max_err = std::max(max_err, std::fabs(rec - mu[d]));
    }
    SEPPIA_TEST_CHECK(max_err <= 0.55f * m_val);
}

void test_specs_and_fit_ctx() {
    for (kv::Format fmt : {kv::Format::seal4, kv::Format::seal42, kv::Format::seal3, kv::Format::seal2}) {
        const kv::Spec s = kv::spec(fmt);
        SEPPIA_TEST_CHECK(kv::is_sealed(fmt));
        SEPPIA_TEST_CHECK(kv::is_low_bit(fmt));
        SEPPIA_TEST_EQ(s.block_tokens, 16);
        SEPPIA_TEST_EQ(s.aux_block_bytes, std::size_t{144});
        SEPPIA_TEST_EQ(kv::fixed_bytes(fmt), std::size_t{12} << 20);
    }
    SEPPIA_TEST_CHECK(!kv::is_sealed(kv::Format::tq4));
    SEPPIA_TEST_EQ(kv::fixed_bytes(kv::Format::tq4), std::size_t{0});

    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal4).k_block_bytes, std::size_t{1056});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal4).v_block_bytes, std::size_t{1056});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal42).k_block_bytes, std::size_t{1056});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal42).v_block_bytes, std::size_t{544});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal3).k_block_bytes, std::size_t{800});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal3).v_block_bytes, std::size_t{800});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal2).k_block_bytes, std::size_t{544});
    SEPPIA_TEST_EQ(kv::spec(kv::Format::seal2).v_block_bytes, std::size_t{544});

    const std::size_t free_bytes = std::size_t{6500} << 20;
    const std::size_t margin = std::size_t{320} << 20;
    const int fitted = gpu::fit_ctx(free_bytes, margin, kv::Format::seal2, 1500000);
    SEPPIA_TEST_CHECK(fitted >= 1200000);
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::seal2, fitted) + kv::fixed_bytes(kv::Format::seal2) <=
                      free_bytes - margin);
}

void test_frame_and_rollback_geometry() {
    constexpr int P = kv::k_seal_sink_tokens;
    constexpr int W_ring = kv::k_seal_ring_tokens;
    constexpr int Delta = kv::k_seal_distance_tokens;
    constexpr int B = kv::k_seal_block_tokens;

    for (int p0 = 0; p0 < 4096; ++p0) {
        const int m_cut = kv::seal_boundary(p0);
        if (m_cut > P) {
            SEPPIA_TEST_EQ((m_cut - P) % B, 0);
            SEPPIA_TEST_CHECK(m_cut <= p0 - Delta);
        }
        for (int m = 1; m <= 8; ++m) {
            for (int k = 0; k < m; ++k) {
                const int t = p0 - Delta + k;
                if (t < P) continue;
                const int blk_start = (t / B) * B;
                const int blk_end = blk_start + B;
                SEPPIA_TEST_CHECK(blk_end <= p0);
                SEPPIA_TEST_CHECK(blk_start >= p0 - W_ring);
            }
            for (int commit = 1; commit <= m; ++commit) {
                const int p_next = p0 + commit;
                const int m_next = kv::seal_boundary(p_next);
                const int oldest_untouched = p0 + m - W_ring;
                if (m_next < p_next) {
                    SEPPIA_TEST_CHECK(std::max(P, m_next) >= oldest_untouched);
                }
            }
        }
    }
}

void test_seal42_checkpoint_park_ring_wrap() {
    constexpr int P = kv::k_seal_sink_tokens;
    constexpr int W_ring = kv::k_seal_ring_tokens;
    constexpr int B = kv::k_seal_block_tokens;
    constexpr std::array<int, 9> k_prompt_lens = {127, 128, 129, 367, 368, 369, 383, 384, 512};
    constexpr std::array<int, 7> k_gen_lens = {1, 16, 17, 31, 32, 33, 300};

    int clobber_cases = 0;
    for (int n : k_prompt_lens) {
        const int m_n = kv::seal_boundary(n);
        SEPPIA_TEST_CHECK(static_cast<int>(kv::blocks(kv::Format::seal42, n)) * B >= m_n);

        for (int g : k_gen_lens) {
            const int total = n + g;
            const int num_blocks = static_cast<int>(kv::blocks(kv::Format::seal42, total));
            std::vector<int> sink(static_cast<std::size_t>(P), -1);
            std::vector<int> win(static_cast<std::size_t>(W_ring), -1);
            std::vector<int> sealed(static_cast<std::size_t>(num_blocks) * B, -1);

            int sealed_up_to = P;
            for (int t = 0; t < n; ++t) {
                if (t < P) {
                    sink[static_cast<std::size_t>(t)] = t;
                } else {
                    win[static_cast<std::size_t>(t % W_ring)] = t;
                }
                const int m_cur = kv::seal_boundary(t + 1);
                while (sealed_up_to < m_cur) {
                    sealed[static_cast<std::size_t>(sealed_up_to)] =
                        win[static_cast<std::size_t>(sealed_up_to % W_ring)];
                    ++sealed_up_to;
                }
            }
            SEPPIA_TEST_EQ(sealed_up_to, std::max(P, m_n));

            const std::vector<int> ckpt_sink = sink;
            const std::vector<int> ckpt_win = win;

            for (int t = n; t < total; ++t) {
                if (t < P) {
                    sink[static_cast<std::size_t>(t)] = t;
                } else {
                    win[static_cast<std::size_t>(t % W_ring)] = t;
                }
                const int m_cur = kv::seal_boundary(t + 1);
                while (sealed_up_to < m_cur) {
                    sealed[static_cast<std::size_t>(sealed_up_to)] =
                        win[static_cast<std::size_t>(sealed_up_to % W_ring)];
                    ++sealed_up_to;
                }
            }

            const int unsealed_lo = std::max(P, m_n);
            const bool expect_clobber = (n > unsealed_lo) && (total > unsealed_lo + W_ring);
            if (expect_clobber) {
                ++clobber_cases;
                bool live_corrupted = false;
                for (int t = unsealed_lo; t < n; ++t) {
                    if (win[static_cast<std::size_t>(t % W_ring)] != t) {
                        live_corrupted = true;
                        break;
                    }
                }
                SEPPIA_TEST_CHECK(live_corrupted);
            }

            sink = ckpt_sink;
            win = ckpt_win;
            for (int t = 0; t < n; ++t) {
                const int got = t < P   ? sink[static_cast<std::size_t>(t)]
                                : t < m_n ? sealed[static_cast<std::size_t>(t)]
                                          : win[static_cast<std::size_t>(t % W_ring)];
                SEPPIA_TEST_EQ(got, t);
            }
        }
    }
    SEPPIA_TEST_CHECK(clobber_cases > 0);

    ModelConfig q4{};
    q4.num_layers = 40;
    q4.full_visits = 10;
    q4.q_heads = 16;
    q4.kv_heads = 2;
    q4.head_dim = 256;
    q4.indexer_compress_ratio = 4;
    q4.indexer_head_dim = 128;
    const std::size_t free_tight = std::size_t{400} << 20;
    const std::size_t margin = std::size_t{320} << 20;
    const int fitted_q4 = gpu::fit_ctx(free_tight, margin, kv::Format::seal42, 131072, q4);
    SEPPIA_TEST_CHECK(fitted_q4 > 0 && fitted_q4 < 131072);
    const std::size_t qsa_tail = std::size_t{10} * 4 * 128 * sizeof(float);
    const std::size_t qsa_pool =
        std::size_t{10} * static_cast<std::size_t>(math::ceil_div(fitted_q4, 4)) * 128;
    SEPPIA_TEST_CHECK(kv::total_bytes(kv::Format::seal42, fitted_q4, q4) +
                          kv::fixed_bytes(kv::Format::seal42, q4) + qsa_tail + qsa_pool <=
                      free_tight - margin);
}

void test_post_commit_block_frontier() {
    static constexpr int P = kv::k_seal_sink_tokens;
    static constexpr int W = kv::k_seal_ring_tokens;
    static constexpr int D = kv::k_seal_distance_tokens;
    static constexpr int B = kv::k_seal_block_tokens;
    auto frontier = [](int pos) noexcept { return std::max(P, pos - D) / B; };
    auto prefill_b_start = [](int pos0) noexcept { return std::max(P, pos0 - D) / B; };
    auto prefill_b_end = [](int end_pos) noexcept {
        return std::max(P, end_pos - D + B - 1) / B;
    };

    for (int p = 0; p <= 2048; ++p) {
        const int sb = frontier(p);
        SEPPIA_TEST_EQ(sb, prefill_b_start(p));
        const int sealed_hi = sb * B;
        for (int m = 1; m <= 8; ++m) {
            SEPPIA_TEST_CHECK(kv::seal_boundary(p + m) <= sealed_hi);
        }
    }

    constexpr int k_cap = 1600;
    uint64_t rng = 0x5EED42A2ULL;
    for (int prompt_len : {127, 128, 336, 337, 351, 352, 500, 777}) {
        std::vector<int> sink(static_cast<std::size_t>(P), -1);
        std::vector<int> win(static_cast<std::size_t>(W), -1);
        std::vector<int> sealed(static_cast<std::size_t>(k_cap), -1);
        int sealed_blocks = P / B;
        int cur_pos = 0;

        auto do_prefill = [&](int start_pos, int len, int tag) {
            if (start_pos < cur_pos) {
                sealed_blocks = std::min(sealed_blocks, frontier(start_pos));
            }
            const int end_pos = start_pos + len;
            const int b0 = prefill_b_start(start_pos);
            const int b1 = prefill_b_end(end_pos);
            SEPPIA_TEST_CHECK(b0 <= sealed_blocks);
            for (int bi = b0; bi < b1; ++bi) {
                for (int slot = 0; slot < B; ++slot) {
                    const int t = bi * B + slot;
                    const int val = (t < start_pos)
                                        ? win[static_cast<std::size_t>((t - P) & (W - 1))]
                                        : (tag * 100000 + t);
                    sealed[static_cast<std::size_t>(t)] = val;
                }
            }
            for (int t = start_pos; t < end_pos; ++t) {
                const int val = tag * 100000 + t;
                if (t < P) sink[static_cast<std::size_t>(t)] = val;
                else win[static_cast<std::size_t>((t - P) & (W - 1))] = val;
            }
            cur_pos = end_pos;
            sealed_blocks = std::max(sealed_blocks, b1);
        };

        auto do_seal_committed = [&](int pos) {
            const int target = frontier(pos);
            if (target <= sealed_blocks) return;
            for (int bi = sealed_blocks; bi < target; ++bi) {
                for (int slot = 0; slot < B; ++slot) {
                    const int t = bi * B + slot;
                    sealed[static_cast<std::size_t>(t)] =
                        win[static_cast<std::size_t>((t - P) & (W - 1))];
                }
            }
            sealed_blocks = target;
        };

        auto verify_visible = [&](int len, const std::vector<int>& expected) {
            const int m_cut = kv::seal_boundary(len);
            for (int t = 0; t < len; ++t) {
                const int got = t < P     ? sink[static_cast<std::size_t>(t)]
                                : t < m_cut ? sealed[static_cast<std::size_t>(t)]
                                            : win[static_cast<std::size_t>((t - P) & (W - 1))];
                SEPPIA_TEST_EQ(got, expected[static_cast<std::size_t>(t)]);
            }
        };

        do_prefill(0, prompt_len, 1);
        std::vector<int> truth1(static_cast<std::size_t>(prompt_len));
        for (int t = 0; t < prompt_len; ++t) truth1[static_cast<std::size_t>(t)] = 100000 + t;
        verify_visible(prompt_len, truth1);

        const auto ckpt_sink = sink;
        const auto ckpt_win = win;
        const int ckpt_pos = cur_pos;

        while (cur_pos < prompt_len + 320) {
            rng = math::splitmix64(rng);
            const int m = static_cast<int>(rng % 8u) + 1;
            const int keep = static_cast<int>((rng >> 8) % static_cast<uint64_t>(m)) + 1;
            for (int i = 0; i < m; ++i) {
                const int t = cur_pos + i;
                const int val = (i < keep) ? (100000 + t) : (-999999 - t);
                if (t < P) sink[static_cast<std::size_t>(t)] = val;
                else win[static_cast<std::size_t>((t - P) & (W - 1))] = val;
            }
            for (int i = 0; i < keep; ++i) truth1.push_back(100000 + cur_pos + i);
            verify_visible(cur_pos + keep, truth1);
            cur_pos += keep;
            do_seal_committed(cur_pos);
            verify_visible(cur_pos, truth1);
        }

        const int ext_len = 97;
        do_prefill(cur_pos, ext_len, 1);
        for (int t = static_cast<int>(truth1.size()); t < cur_pos; ++t) {
            truth1.push_back(100000 + t);
        }
        verify_visible(cur_pos, truth1);

        sink = ckpt_sink;
        win = ckpt_win;
        cur_pos = ckpt_pos;
        sealed_blocks = frontier(cur_pos);
        std::vector<int> truth2(truth1.begin(), truth1.begin() + ckpt_pos);
        verify_visible(cur_pos, truth2);

        while (cur_pos < prompt_len + 320) {
            rng = math::splitmix64(rng);
            const int m = static_cast<int>(rng % 8u) + 1;
            const int keep = static_cast<int>((rng >> 8) % static_cast<uint64_t>(m)) + 1;
            for (int i = 0; i < m; ++i) {
                const int t = cur_pos + i;
                const int val = (i < keep) ? (200000 + t) : (-888888 - t);
                if (t < P) sink[static_cast<std::size_t>(t)] = val;
                else win[static_cast<std::size_t>((t - P) & (W - 1))] = val;
            }
            for (int i = 0; i < keep; ++i) truth2.push_back(200000 + cur_pos + i);
            verify_visible(cur_pos + keep, truth2);
            cur_pos += keep;
            do_seal_committed(cur_pos);
            verify_visible(cur_pos, truth2);
        }
    }
}

}  // namespace

int main() {
    return seppia::test::run("kv_sealkv", [] {
        test_codebook_stats();
        test_viterbi_effective_bits();
        test_bms_roundtrip();
        test_specs_and_fit_ctx();
        test_frame_and_rollback_geometry();
        test_seal42_checkpoint_park_ring_wrap();
        test_post_commit_block_frontier();
    });
}
