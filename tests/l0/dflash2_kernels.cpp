#include "core/host/convert.h"
#include "kernels/common/quant_blocks.cuh"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "kernels/rope/rope.h"
#include "l0_common.h"
#include "models/common/dflash2.h"
#include "nn/ctx.h"
#include "nn/head.h"
#include "dflash2_oracle.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::dflash2;
using namespace seppia::test::l0;

std::vector<double> to_f64(const std::vector<float>& v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<double>(v[i]);
    return out;
}

void test_grouped_conv(GpuContext& ctx) {
    Rng rng(101);
    const int tokens = 8;
    const int hidden = 2304;
    const int block_size = 8;
    const int taps = 2;
    const int group_size = 16;
    const int num_groups = hidden / group_size;
    const int delta_stride = 2 * taps * num_groups;

    const auto x_f = randn_bf16(rng, tokens * hidden, 0.5);
    const auto d_f = randn_bf16(rng, tokens * delta_stride, 0.25);
    const auto b_f = randn_bf16(rng, 2 * taps * hidden, 0.5);
    const auto res_f = randn_bf16(rng, tokens * hidden, 0.5);

    DeviceArray<uint16_t> x_dev(to_bf16(x_f));
    DeviceArray<uint16_t> d_dev(to_bf16(d_f));
    DeviceArray<uint16_t> b_dev(to_bf16(b_f));
    DeviceArray<uint16_t> out_dev(tokens * hidden);

    dflash2::kernels::grouped_conv(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(b_dev.get()),
                          reinterpret_cast<__nv_bfloat16*>(out_dev.get()), tokens, hidden,
                          block_size, taps, group_size, delta_stride, 0, false, ctx.stream.get());
    ctx.sync();

    const auto x_d = to_f64(x_f);
    const auto d_d = to_f64(d_f);
    const auto b0_d = to_f64(std::vector<float>(b_f.begin(), b_f.begin() + taps * hidden));
    const auto ref0 = grouped_conv_ref(x_d, d_d, b0_d, tokens, hidden, block_size, taps, group_size,
                                       delta_stride, 0);
    OracleCheck chk0{"dflash2_grouped_conv_side0", 1e-2, 1e-2, 1.0};
    SEPPIA_TEST_CHECK(chk0(bf16_download(out_dev), ref0));

    DeviceArray<uint16_t> res_dev(to_bf16(res_f));
    dflash2::kernels::grouped_conv(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
                          reinterpret_cast<const __nv_bfloat16*>(b_dev.get()) +
                              static_cast<std::size_t>(taps) * hidden,
                          reinterpret_cast<__nv_bfloat16*>(res_dev.get()), tokens, hidden,
                          block_size, taps, group_size, delta_stride, taps * num_groups, true,
                          ctx.stream.get());
    ctx.sync();

    const auto b1_d = to_f64(std::vector<float>(b_f.begin() + taps * hidden, b_f.end()));
    auto ref1 = grouped_conv_ref(x_d, d_d, b1_d, tokens, hidden, block_size, taps, group_size,
                                 delta_stride, taps * num_groups);
    for (std::size_t i = 0; i < ref1.size(); ++i) {
        ref1[i] = static_cast<double>(res_f[i]) + ref1[i];
    }
    OracleCheck chk1{"dflash2_grouped_conv_side1_add", 1.5e-2, 1.5e-2, 1.0};
    SEPPIA_TEST_CHECK(chk1(bf16_download(res_dev), ref1));
}

void run_block_attn_case(GpuContext& ctx, int q_heads, int kv_heads, int head_dim,
                         int64_t prefix_len, int ring_slots, int sliding_window, bool is_causal,
                         uint64_t seed, const char* label, double max_abs_tol = 1.5e-2) {
    Rng rng(seed);
    const int block_size = 8;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;

    const auto q_f = randn_bf16(rng, block_size * q_dim, 0.35);
    const auto kb_f = randn_bf16(rng, block_size * kv_dim, 0.35);
    const auto vb_f = randn_bf16(rng, block_size * kv_dim, 0.35);
    const auto kr_f = randn_bf16(rng, ring_slots * kv_dim, 0.35);
    const auto vr_f = randn_bf16(rng, ring_slots * kv_dim, 0.35);

    DeviceArray<uint16_t> q_dev(to_bf16(q_f));
    DeviceArray<uint16_t> kb_dev(to_bf16(kb_f));
    DeviceArray<uint16_t> vb_dev(to_bf16(vb_f));
    DeviceArray<uint16_t> kr_dev(to_bf16(kr_f));
    DeviceArray<uint16_t> vr_dev(to_bf16(vr_f));
    DeviceArray<uint16_t> out_dev(block_size * q_dim);
    DeviceArray<int64_t> pos_dev(std::vector<int64_t>{prefix_len});

    dflash2::kernels::block_attention(
        reinterpret_cast<const __nv_bfloat16*>(q_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(kb_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(vb_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(kr_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(vr_dev.get()),
        reinterpret_cast<__nv_bfloat16*>(out_dev.get()), block_size, q_heads, kv_heads, head_dim,
        pos_dev.get(), 0, ring_slots, sliding_window, is_causal, ctx.stream.get());
    ctx.sync();

    const auto ref =
        block_attention_ref(to_f64(q_f), to_f64(kb_f), to_f64(vb_f), to_f64(kr_f), to_f64(vr_f),
                            block_size, q_heads, kv_heads, head_dim, prefix_len, ring_slots,
                            sliding_window, is_causal);
    const auto got = bf16_download(out_dev);
    OracleCheck chk{label, max_abs_tol, 1e-2, 1.0};
    SEPPIA_TEST_CHECK(chk(got, ref));
    double max_abs = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - ref[i]));
    }
    SEPPIA_TEST_CHECK(max_abs < max_abs_tol);
}

void test_block_attention(GpuContext& ctx) {
    run_block_attn_case(ctx, 32, 8, 128, 0, 256, 256, false, 201, "dflash2_attn_d128_empty");
    run_block_attn_case(ctx, 32, 8, 128, 73, 256, 256, false, 202, "dflash2_attn_d128_mid");
    run_block_attn_case(ctx, 32, 8, 128, 619, 256, 256, false, 203, "dflash2_attn_d128_wrap");
    run_block_attn_case(ctx, 32, 8, 64, 150, 128, 128, false, 204, "dflash2_attn_d64_wrap");
    run_block_attn_case(ctx, 32, 8, 128, 0, 256, 256, true, 205, "dflash2_attn_d128_causal_empty");
    run_block_attn_case(ctx, 32, 8, 128, 619, 256, 256, true, 206, "dflash2_attn_d128_causal_wrap");
    run_block_attn_case(ctx, 16, 2, 128, 0, 2048, 2048, false, 207, "dflash2_attn_q16kv2_w2048_p0",
                        1e-2);
    run_block_attn_case(ctx, 16, 2, 128, 256, 2048, 2048, false, 208,
                        "dflash2_attn_q16kv2_w2048_p256", 1e-3);
    run_block_attn_case(ctx, 16, 2, 128, 2048, 2048, 2048, false, 209,
                        "dflash2_attn_q16kv2_w2048_p2048", 1e-3);
    run_block_attn_case(ctx, 16, 2, 128, 4096, 2048, 2048, false, 210,
                        "dflash2_attn_q16kv2_w2048_p4096", 1e-3);
    run_block_attn_case(ctx, 16, 2, 128, 2048, 2048, 2048, true, 211,
                        "dflash2_attn_q16kv2_w2048_causal", 1e-3);
}

void test_topk_candidates(GpuContext& ctx) {
    Rng rng(301);
    const int rows = 7;
    const int valid_vocab = 200058;
    const int row_stride = 200064;
    const int top_k = 16;

    std::vector<float> logits(static_cast<std::size_t>(rows) * row_stride, 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < valid_vocab; ++c) {
            logits[static_cast<std::size_t>(r) * row_stride + c] =
                static_cast<float>(rng.normal() * 4.0);
        }
        logits[static_cast<std::size_t>(r) * row_stride + 100] = 25.0f;
        logits[static_cast<std::size_t>(r) * row_stride + 50000] = 25.0f;
        for (int c = valid_vocab; c < row_stride; ++c) {
            logits[static_cast<std::size_t>(r) * row_stride + c] = 1e6f;
        }
    }

    DeviceArray<float> logits_dev(logits);
    DeviceArray<float> stage_vals(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> stage_ids(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> cand_ids(static_cast<std::size_t>(rows) * top_k);
    DeviceArray<float> unary_logits(static_cast<std::size_t>(rows) * top_k);

    dflash2::kernels::topk_candidates(logits_dev.get(), rows, valid_vocab, row_stride, top_k, 1.0f, 0.0f,
                             stage_vals.get(), stage_ids.get(), cand_ids.get(), unary_logits.get(),
                             ctx.stream.get());
    ctx.sync();

    const auto got_ids = cand_ids.download();
    const auto got_vals = unary_logits.download();

    for (int r = 0; r < rows; ++r) {
        std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
        std::iota(order.begin(), order.end(), 0);
        const float* row_p = logits.data() + static_cast<std::size_t>(r) * row_stride;
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                          [row_p](int32_t a, int32_t b) {
                              if (row_p[a] != row_p[b]) return row_p[a] > row_p[b];
                              return a < b;
                          });
        for (int k = 0; k < top_k; ++k) {
            const std::size_t idx = static_cast<std::size_t>(r) * top_k + k;
            SEPPIA_TEST_CHECK(got_ids[idx] < valid_vocab);
            SEPPIA_TEST_EQ(got_ids[idx], order[static_cast<std::size_t>(k)]);
            SEPPIA_TEST_NEAR(got_vals[idx], row_p[order[static_cast<std::size_t>(k)]], 1e-6);
        }
    }
}

void test_topk_nan_safety(GpuContext& ctx) {
    Rng rng(309);
    const int rows = 3;
    const int valid_vocab = 4096;
    const int row_stride = 4096;
    const int top_k = 16;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    std::vector<float> logits(static_cast<std::size_t>(rows) * row_stride, 0.0f);
    for (int c = 0; c < valid_vocab; ++c) {
        logits[static_cast<std::size_t>(c)] = static_cast<float>(rng.normal() * 3.0);
    }
    logits[0] = qnan;
    logits[1] = qnan;
    logits[256] = qnan;
    logits[1024] = qnan;
    logits[17] = 50.0f;
    logits[1025] = 50.0f;

    std::fill(logits.begin() + row_stride, logits.begin() + 2 * row_stride, qnan);

    float* row2 = logits.data() + static_cast<std::size_t>(2) * row_stride;
    std::fill(row2, row2 + valid_vocab, ninf);
    row2[0] = qnan;
    row2[10] = -0.0f;
    row2[20] = +0.0f;
    row2[30] = pinf;
    row2[40] = -0.0f;

    DeviceArray<float> logits_dev(logits);
    DeviceArray<float> stage_vals(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> stage_ids(static_cast<std::size_t>(rows) * k_topk_chunks * top_k);
    DeviceArray<int32_t> cand_ids(static_cast<std::size_t>(rows) * top_k);
    DeviceArray<float> unary_logits(static_cast<std::size_t>(rows) * top_k);

    dflash2::kernels::topk_candidates(logits_dev.get(), rows, valid_vocab, row_stride, top_k, 1.0f,
                                      0.0f, stage_vals.get(), stage_ids.get(), cand_ids.get(),
                                      unary_logits.get(), ctx.stream.get());
    ctx.sync();

    const auto got_ids = cand_ids.download();
    const auto got_vals = unary_logits.download();

    {
        std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
        std::iota(order.begin(), order.end(), 0);
        const float* row0 = logits.data();
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                          [row0, ninf](int32_t a, int32_t b) {
                              const float va = std::isnan(row0[a]) ? ninf : row0[a];
                              const float vb = std::isnan(row0[b]) ? ninf : row0[b];
                              if (va != vb) return va > vb;
                              return a < b;
                          });
        for (int k = 0; k < top_k; ++k) {
            SEPPIA_TEST_CHECK(got_ids[k] >= 0 && got_ids[k] < valid_vocab);
            SEPPIA_TEST_EQ(got_ids[k], order[static_cast<std::size_t>(k)]);
            SEPPIA_TEST_CHECK(!std::isnan(got_vals[k]));
        }
    }

    for (int k = 0; k < top_k; ++k) {
        const std::size_t idx = static_cast<std::size_t>(top_k + k);
        SEPPIA_TEST_EQ(got_ids[idx], k);
        SEPPIA_TEST_CHECK(!std::isnan(got_vals[idx]));
    }

    {
        const std::size_t base = static_cast<std::size_t>(2 * top_k);
        SEPPIA_TEST_EQ(got_ids[base + 0], 30);
        SEPPIA_TEST_EQ(got_ids[base + 1], 10);
        SEPPIA_TEST_EQ(got_ids[base + 2], 20);
        SEPPIA_TEST_EQ(got_ids[base + 3], 40);
        for (int k = 0; k < top_k; ++k) {
            SEPPIA_TEST_CHECK(got_ids[base + k] >= 0 && got_ids[base + k] < valid_vocab);
            SEPPIA_TEST_CHECK(!std::isnan(got_vals[base + k]));
        }
    }
}

void run_gemv_topk_case(GpuContext& ctx, const DeviceArray<uint16_t>& x_dev,
                        const weights::Dense& w, int m, int k, int valid_vocab, int top_k,
                        float output_multiplier, float pre_softcap) {
    const int n_blocks = seppia::kernels::dense::gemv_topk_blocks(valid_vocab);
    DeviceArray<float> fused_stage_vals(static_cast<std::size_t>(m) * n_blocks * top_k);
    DeviceArray<int32_t> fused_stage_ids(static_cast<std::size_t>(m) * n_blocks * top_k);
    DeviceArray<int32_t> fused_ids(static_cast<std::size_t>(m) * top_k);
    DeviceArray<float> fused_vals(static_cast<std::size_t>(m) * top_k);

    seppia::kernels::dense::gemv_topk(x_dev.get(), m, k, w, valid_vocab, top_k,
                                      fused_stage_vals.get(), fused_stage_ids.get(), ctx.facts,
                                      ctx.paths, ctx.stream.get());
    dflash2::kernels::topk_merge(fused_stage_vals.get(), fused_stage_ids.get(), m, n_blocks, top_k,
                                 output_multiplier, pre_softcap, fused_ids.get(), fused_vals.get(),
                                 ctx.stream.get());

    DeviceArray<float> logits_dev(static_cast<std::size_t>(m) * w.rows);
    DeviceArray<float> ref_stage_vals(static_cast<std::size_t>(m) * k_topk_chunks * top_k);
    DeviceArray<int32_t> ref_stage_ids(static_cast<std::size_t>(m) * k_topk_chunks * top_k);
    DeviceArray<int32_t> ref_ids(static_cast<std::size_t>(m) * top_k);
    DeviceArray<float> ref_vals(static_cast<std::size_t>(m) * top_k);

    seppia::kernels::dense::gemv(x_dev.get(), m, k, w, logits_dev.get(), ctx.facts, ctx.paths,
                                 ctx.stream.get());
    dflash2::kernels::topk_candidates(logits_dev.get(), m, valid_vocab, w.rows, top_k,
                                      output_multiplier, pre_softcap, ref_stage_vals.get(),
                                      ref_stage_ids.get(), ref_ids.get(), ref_vals.get(),
                                      ctx.stream.get());
    ctx.sync();

    const auto got_ids = fused_ids.download();
    const auto exp_ids = ref_ids.download();
    const auto got_vals = fused_vals.download();
    const auto exp_vals = ref_vals.download();
    for (std::size_t i = 0; i < got_ids.size(); ++i) {
        SEPPIA_TEST_CHECK(got_ids[i] >= 0 && got_ids[i] < valid_vocab);
        SEPPIA_TEST_EQ(got_ids[i], exp_ids[i]);
        SEPPIA_TEST_NEAR(got_vals[i], exp_vals[i], 1e-4);
    }
}

void test_gemv_topk(GpuContext& ctx) {
    Rng rng(351);
    const int m = 7;
    const int k = 2304;
    const int padded_vocab = 4224;
    const int valid_vocab = 4150;
    const int top_k = 16;

    const auto x_f = randn_bf16(rng, m * k, 0.3);
    auto w_f = randn_bf16(rng, padded_vocab * k, 0.25);
    for (int r = valid_vocab; r < padded_vocab; ++r) {
        for (int c = 0; c < k; ++c) {
            w_f[static_cast<std::size_t>(r) * k + c] = (r % 2 == 0) ? 8.0f : -8.0f;
        }
    }

    DeviceArray<uint16_t> x_dev(to_bf16(x_f));
    DeviceArray<uint16_t> w_bf16_dev(to_bf16(w_f));
    const weights::Dense w_bf16{w_bf16_dev.get(), nullptr, nullptr, nullptr, padded_vocab, k, 0,
                                weights::DenseFormat::bf16};

    DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(padded_vocab) * k);
    DeviceArray<float> w_i8_s(static_cast<std::size_t>(padded_vocab));
    seppia::kernels::dense::quantize_int8_rows(w_bf16_dev.get(), padded_vocab, k, w_i8_q.get(),
                                               w_i8_s.get(), ctx.stream.get());
    const weights::Dense w_i8{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, padded_vocab, k, 0,
                              weights::DenseFormat::int8};

    DeviceArray<uint8_t> w_fp8_q(static_cast<std::size_t>(padded_vocab) * k);
    DeviceArray<float> w_fp8_s(static_cast<std::size_t>(padded_vocab));
    seppia::kernels::dense::quantize_fp8_rows(w_bf16_dev.get(), padded_vocab, k, w_fp8_q.get(),
                                              w_fp8_s.get(), ctx.stream.get());
    const weights::Dense w_fp8{w_fp8_q.get(), w_fp8_s.get(), nullptr, nullptr, padded_vocab, k, 0,
                               weights::DenseFormat::fp8};

    for (float cap : {0.0f, 30.0f}) {
        run_gemv_topk_case(ctx, x_dev, w_bf16, m, k, valid_vocab, top_k, 1.0f, cap);
        run_gemv_topk_case(ctx, x_dev, w_i8, m, k, valid_vocab, top_k, 1.0f, cap);
        run_gemv_topk_case(ctx, x_dev, w_fp8, m, k, valid_vocab, top_k, 1.0f, cap);
    }
}

void test_gemv_dflash2_shapes(GpuContext& ctx) {
    Rng rng(361);
    const int m = 8;
    const int n = 256;
    for (int k : {4096, 6912}) {
        const auto x_f = randn_bf16(rng, m * k, 0.25);
        const auto w_f = randn_bf16(rng, n * k, 0.25);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> w_dev(to_bf16(w_f));
        DeviceArray<float> out_bf16(static_cast<std::size_t>(m) * n);
        const weights::Dense wb{w_dev.get(), nullptr, nullptr, nullptr, n, k, 0,
                                weights::DenseFormat::bf16};
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wb, out_bf16.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get());

        DeviceArray<uint8_t> w_i8_q(static_cast<std::size_t>(n) * k);
        DeviceArray<float> w_i8_s(static_cast<std::size_t>(n));
        DeviceArray<float> out_i8(static_cast<std::size_t>(m) * n);
        seppia::kernels::dense::quantize_int8_rows(w_dev.get(), n, k, w_i8_q.get(), w_i8_s.get(),
                                                   ctx.stream.get());
        const weights::Dense wi{w_i8_q.get(), w_i8_s.get(), nullptr, nullptr, n, k, 0,
                                weights::DenseFormat::int8};
        seppia::kernels::dense::gemv(x_dev.get(), m, k, wi, out_i8.get(), ctx.facts, ctx.paths,
                                     ctx.stream.get());
        ctx.sync();

        std::vector<double> ref(static_cast<std::size_t>(m) * n, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int row = 0; row < n; ++row) {
                double acc = 0.0;
                for (int c = 0; c < k; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(r) * k + c]) *
                           static_cast<double>(w_f[static_cast<std::size_t>(row) * k + c]);
                }
                ref[static_cast<std::size_t>(r) * n + row] = acc;
            }
        }
        DeviceArray<uint16_t> w_i8_deq(static_cast<std::size_t>(n) * k);
        seppia::kernels::dense::dequant_rows(wi, w_i8_deq.get(), ctx.stream.get());
        ctx.sync();
        const auto w_i8_h = w_i8_deq.download();
        std::vector<float> w_i8_f(w_i8_h.size());
        for (std::size_t i = 0; i < w_i8_h.size(); ++i) {
            const uint32_t bits = static_cast<uint32_t>(w_i8_h[i]) << 16;
            std::memcpy(&w_i8_f[i], &bits, sizeof(float));
        }
        std::vector<double> ref_i8(static_cast<std::size_t>(m) * n, 0.0);
        for (int r = 0; r < m; ++r) {
            for (int row = 0; row < n; ++row) {
                double acc = 0.0;
                for (int c = 0; c < k; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(r) * k + c]) *
                           static_cast<double>(w_i8_f[static_cast<std::size_t>(row) * k + c]);
                }
                ref_i8[static_cast<std::size_t>(r) * n + row] = acc;
            }
        }
        OracleCheck chk_bf16{"dflash2_gemv_bf16", 2e-2, 2e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_bf16(out_bf16.download(), ref));
        OracleCheck chk_i8{"dflash2_gemv_int8", 2e-2, 2e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_i8(out_i8.download(), ref_i8));
    }
}

void test_selector_walk(GpuContext& ctx) {
    Rng rng(401);
    const int slots = 7;
    const int top_k = 16;
    const int rank = 256;
    const int vocab = 2048;
    const int32_t anchor = 42;

    std::vector<int32_t> cand_ids(static_cast<std::size_t>(slots) * top_k);
    for (int i = 0; i < slots * top_k; ++i) {
        cand_ids[static_cast<std::size_t>(i)] = static_cast<int32_t>(rng.next() % vocab);
    }
    const auto unary_f = randn(rng, slots * top_k, 3.0);
    const auto h_f = randn_bf16(rng, slots * rank, 0.3);
    const auto pred_f = randn_bf16(rng, vocab * rank, 0.3);
    const auto succ_f = randn_bf16(rng, vocab * rank, 0.3);

    DeviceArray<int32_t> cand_dev(cand_ids);
    DeviceArray<float> unary_dev(unary_f);
    DeviceArray<uint16_t> h_dev(to_bf16(h_f));
    DeviceArray<uint16_t> pred_dev(to_bf16(pred_f));
    DeviceArray<uint16_t> succ_dev(to_bf16(succ_f));
    DeviceArray<int32_t> out_toks(slots);
    DeviceArray<int32_t> out_cnt(1);
    DeviceArray<float> out_conf(slots);

    weights::Dense pred_bf16{pred_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                             weights::DenseFormat::bf16};
    weights::Dense succ_bf16{succ_dev.get(), nullptr, nullptr, nullptr, vocab, rank, 0,
                             weights::DenseFormat::bf16};

    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_bf16,
                           succ_bf16, nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k,
                           rank, 30.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f,
                           ctx.stream.get());
    ctx.sync();

    const auto ref_greedy = selector_walk_ref(cand_ids, to_f64(unary_f), to_f64(h_f),
                                              to_f64(pred_f), to_f64(succ_f), anchor, slots, top_k,
                                              rank, 30.0, 0.0, 0);
    SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);
    const auto conf_t0 = out_conf.download();
    for (int s = 0; s < slots; ++s) {
        double max_sc = ref_greedy.scores[static_cast<std::size_t>(s) * top_k];
        for (int c = 1; c < top_k; ++c) {
            max_sc = std::max(max_sc, ref_greedy.scores[static_cast<std::size_t>(s) * top_k + c]);
        }
        double sum_p = 0.0;
        for (int c = 0; c < top_k; ++c) {
            sum_p += std::exp(ref_greedy.scores[static_cast<std::size_t>(s) * top_k + c] - max_sc);
        }
        SEPPIA_TEST_NEAR(conf_t0[static_cast<std::size_t>(s)], 1.0 / sum_p, 1e-3);
    }

    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_bf16,
                           succ_bf16, nullptr, anchor, nullptr, 0.7f, nullptr, 1337, slots, top_k,
                           rank, 30.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f,
                           ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);
    const auto conf_t07 = out_conf.download();
    for (int s = 0; s < slots; ++s) {
        double max_sc = ref_greedy.scores[static_cast<std::size_t>(s) * top_k];
        for (int c = 1; c < top_k; ++c) {
            max_sc = std::max(max_sc, ref_greedy.scores[static_cast<std::size_t>(s) * top_k + c]);
        }
        double sum_p = 0.0;
        for (int c = 0; c < top_k; ++c) {
            sum_p += std::exp((ref_greedy.scores[static_cast<std::size_t>(s) * top_k + c] - max_sc) / 0.7);
        }
        SEPPIA_TEST_NEAR(conf_t07[static_cast<std::size_t>(s)], 1.0 / sum_p, 1e-3);
    }

    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_bf16,
                           succ_bf16, nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k,
                           rank, 30.0f, out_toks.get(), out_cnt.get(), out_conf.get(), 0.35f,
                           ctx.stream.get());
    ctx.sync();
    const auto conf_th = out_conf.download();
    for (int s = 0; s < slots; ++s) {
        const float want = conf_t0[static_cast<std::size_t>(s)] > 0.35f ? 1.0f : 0.0f;
        SEPPIA_TEST_EQ(conf_th[static_cast<std::size_t>(s)], want);
    }

    DeviceArray<uint8_t> pred_q(static_cast<std::size_t>(vocab) * rank);
    DeviceArray<float> pred_s(static_cast<std::size_t>(vocab));
    DeviceArray<uint8_t> succ_q(static_cast<std::size_t>(vocab) * rank);
    DeviceArray<float> succ_s(static_cast<std::size_t>(vocab));
    seppia::kernels::dense::quantize_int8_rows(pred_dev.get(), vocab, rank, pred_q.get(), pred_s.get(),
                                       ctx.stream.get());
    seppia::kernels::dense::quantize_int8_rows(succ_dev.get(), vocab, rank, succ_q.get(), succ_s.get(),
                                       ctx.stream.get());
    weights::Dense pred_i8{pred_q.get(), pred_s.get(), nullptr, nullptr, vocab, rank, 0,
                           weights::DenseFormat::int8};
    weights::Dense succ_i8{succ_q.get(), succ_s.get(), nullptr, nullptr, vocab, rank, 0,
                           weights::DenseFormat::int8};
    const std::vector<float> zero_unary(static_cast<std::size_t>(slots) * top_k, 0.0f);
    DeviceArray<float> zero_unary_dev(zero_unary);
    const auto ref_sel_only = selector_walk_ref(cand_ids, to_f64(zero_unary), to_f64(h_f),
                                                to_f64(pred_f), to_f64(succ_f), anchor, slots,
                                                top_k, rank, 30.0, 0.0, 0);
    dflash2::kernels::selector_walk(cand_dev.get(), zero_unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_i8, succ_i8,
                           nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k, rank, 30.0f,
                           out_toks.get(), out_cnt.get(), nullptr, 0.0f, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(out_toks.download() == ref_sel_only.tokens);

    DeviceArray<uint32_t> pred_q4(static_cast<std::size_t>(vocab) * (rank / 8));
    DeviceArray<uint16_t> pred_s4(static_cast<std::size_t>(vocab) * (rank / 128));
    DeviceArray<uint32_t> succ_q4(static_cast<std::size_t>(vocab) * (rank / 8));
    DeviceArray<uint16_t> succ_s4(static_cast<std::size_t>(vocab) * (rank / 128));
    dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(pred_dev.get()),
                                         vocab, rank, pred_q4.get(), pred_s4.get(), ctx.stream.get());
    dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(succ_dev.get()),
                                         vocab, rank, succ_q4.get(), succ_s4.get(), ctx.stream.get());
    weights::Dense pred_i4{pred_q4.get(), pred_s4.get(), nullptr, nullptr, vocab, rank, 128,
                           weights::DenseFormat::int4};
    weights::Dense succ_i4{succ_q4.get(), succ_s4.get(), nullptr, nullptr, vocab, rank, 128,
                           weights::DenseFormat::int4};
    dflash2::kernels::selector_walk(cand_dev.get(), unary_dev.get(),
                           reinterpret_cast<const __nv_bfloat16*>(h_dev.get()), pred_i4, succ_i4,
                           nullptr, anchor, nullptr, 0.0f, nullptr, 0, slots, top_k, rank, 30.0f,
                           out_toks.get(), out_cnt.get(), out_conf.get(), 0.0f, ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_EQ(out_cnt.download()[0], slots);
    SEPPIA_TEST_CHECK(out_toks.download() == ref_greedy.tokens);
}

void test_int4_quant_and_gemv(GpuContext& ctx) {
    Rng rng(501);
    struct Shape { int m; int rows; int cols; bool add; const char* label; };
    const Shape shapes[] = {
        {8, 2048, 2048, false, "dflash2_int4_2048x2048_m8"},
        {8, 2048, 2048, true,  "dflash2_int4_2048x2048_m8_add"},
        {7, 512,  2048, false, "dflash2_int4_512x2048_m7_sk8"},
        {8, 2304, 6912, false, "dflash2_int4_2304x6912_m8"},
        {1, 2048, 10240, false, "dflash2_int4_2048x10240_m1"},
        {3, 256,  2304, true,  "dflash2_int4_256x2304_m3_sk8_add"},
    };
    for (const Shape& sh : shapes) {
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(sh.m) * sh.cols, 0.3);
        const auto w_f = randn_bf16(rng, static_cast<std::size_t>(sh.rows) * sh.cols, 0.25);
        const auto init_f = randn_bf16(rng, static_cast<std::size_t>(sh.m) * sh.rows, 0.5);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        DeviceArray<uint16_t> w_dev(to_bf16(w_f));
        DeviceArray<uint32_t> q_dev(static_cast<std::size_t>(sh.rows) * (sh.cols / 8));
        DeviceArray<uint16_t> s_dev(static_cast<std::size_t>(sh.rows) * (sh.cols / 128));
        dflash2::kernels::quantize_int4_g128(reinterpret_cast<const __nv_bfloat16*>(w_dev.get()),
                                             sh.rows, sh.cols, q_dev.get(), s_dev.get(),
                                             ctx.stream.get());
        weights::Dense w_i4{q_dev.get(), s_dev.get(), nullptr, nullptr, sh.rows, sh.cols, 128,
                            weights::DenseFormat::int4};
        DeviceArray<uint16_t> w_dq_dev(static_cast<std::size_t>(sh.rows) * sh.cols);
        seppia::kernels::dense::dequant_rows(w_i4, w_dq_dev.get(), ctx.stream.get());
        DeviceArray<uint16_t> out_dev(to_bf16(init_f));
        dflash2::kernels::int4_gemv_bf16(reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
                                         sh.m, w_i4,
                                         reinterpret_cast<__nv_bfloat16*>(out_dev.get()), sh.add,
                                         ctx.stream.get());
        ctx.sync();
        const auto q_h = q_dev.download();
        const auto s_h = s_dev.download();
        const auto w_dq = bf16_download(w_dq_dev);
        const int ng = sh.cols / 128;
        std::vector<double> w_exact(static_cast<std::size_t>(sh.rows) * sh.cols, 0.0);
        for (int r = 0; r < sh.rows; ++r) {
            for (int c = 0; c < sh.cols; ++c) {
                const uint32_t qw = q_h[static_cast<std::size_t>(r) * (sh.cols / 8) + (c >> 3)];
                const int qi = static_cast<int>((qw >> (4 * (c & 7))) & 0x0Fu) - 8;
                const float sc = seppia::kernels::quant_f16_to_f32(
                    s_h[static_cast<std::size_t>(r) * ng + (c >> 7)]);
                w_exact[static_cast<std::size_t>(r) * sh.cols + c] = static_cast<double>(qi) * sc;
            }
        }
        OracleCheck chk_dq{"dflash2_int4_dequant_layout", 1e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_dq(w_dq, w_exact));
        std::vector<double> ref(static_cast<std::size_t>(sh.m) * sh.rows, 0.0);
        for (int mi = 0; mi < sh.m; ++mi) {
            for (int r = 0; r < sh.rows; ++r) {
                double acc = sh.add ? static_cast<double>(init_f[static_cast<std::size_t>(mi) * sh.rows + r]) : 0.0;
                for (int c = 0; c < sh.cols; ++c) {
                    acc += static_cast<double>(x_f[static_cast<std::size_t>(mi) * sh.cols + c]) *
                           w_exact[static_cast<std::size_t>(r) * sh.cols + c];
                }
                ref[static_cast<std::size_t>(mi) * sh.rows + r] = acc;
            }
        }
        OracleCheck chk{sh.label, 1.5e-2, 1.5e-2, 1.0};
        SEPPIA_TEST_CHECK(chk(bf16_download(out_dev), ref));
    }
}

void test_q6k_lm_head_topk(GpuContext& ctx) {
    Rng rng(601);
    struct Case { int m; int rows; int valid; int cols; int top_k; float mult; float cap; };
    const Case cases[] = {
        {7, 4096, 4096, 2048, 16, 1.0f, 0.0f},
        {1, 1024, 997,  2048, 16, 0.5f, 30.0f},
        {4, 2051, 2051, 2048, 16, 1.0f, 30.0f},
    };
    for (const Case& tc : cases) {
        const int nchunks = tc.cols / 256;
        std::vector<uint8_t> raw(static_cast<std::size_t>(tc.rows) * nchunks *
                                 sizeof(seppia::kernels::BlockQ6_K));
        for (int r = 0; r < tc.rows; ++r) {
            uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * nchunks *
                                           sizeof(seppia::kernels::BlockQ6_K);
            for (int b = 0; b < nchunks; ++b) {
                seppia::kernels::BlockQ6_K blk{};
                blk.d = f32_to_f16(static_cast<float>(0.002 * rng.uniform(0.5, 1.5)));
                for (uint8_t& v : blk.ql) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (uint8_t& v : blk.qh) v = static_cast<uint8_t>(rng.next() & 0xFFu);
                for (int8_t& s : blk.scales) {
                    s = static_cast<int8_t>(static_cast<int>(rng.next() % 127) - 63);
                }
                std::memcpy(rp + static_cast<std::size_t>(b) * sizeof(blk), &blk, sizeof(blk));
            }
        }
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(tc.m) * tc.cols, 0.5);
        DeviceArray<uint8_t> w_dev(raw);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        weights::Dense w_q6k{w_dev.get(), nullptr, nullptr, nullptr, tc.rows, tc.cols, 0,
                             weights::DenseFormat::q6_k};

        const int n_blocks = q6k_topk_blocks(tc.valid);
        const int n_q8 = tc.cols / 32;
        DeviceArray<int32_t> q8_qs(static_cast<std::size_t>(tc.m) * n_q8 * 8);
        DeviceArray<float> q8_d(static_cast<std::size_t>(tc.m) * n_q8);
        DeviceArray<float> st_vals(static_cast<std::size_t>(tc.m) * n_blocks * tc.top_k);
        DeviceArray<int32_t> st_ids(static_cast<std::size_t>(tc.m) * n_blocks * tc.top_k);
        DeviceArray<int32_t> got_ids(static_cast<std::size_t>(tc.m) * tc.top_k);
        DeviceArray<float> got_vals(static_cast<std::size_t>(tc.m) * tc.top_k);
        dflash2::kernels::q6k_lm_head_topk(
            reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), tc.m, tc.cols, w_q6k, tc.valid,
            tc.top_k, q8_qs.get(), q8_d.get(), st_vals.get(), st_ids.get(), ctx.stream.get());
        dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), tc.m, n_blocks, tc.top_k,
                                     tc.mult, tc.cap, got_ids.get(), got_vals.get(),
                                     ctx.stream.get());

        DeviceArray<float> logits(static_cast<std::size_t>(tc.m) * tc.rows);
        seppia::kernels::dense::gemv(x_dev.get(), tc.m, tc.cols, w_q6k, logits.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
        DeviceArray<float> ref_st_vals(static_cast<std::size_t>(tc.m) * k_topk_chunks * tc.top_k);
        DeviceArray<int32_t> ref_st_ids(static_cast<std::size_t>(tc.m) * k_topk_chunks * tc.top_k);
        DeviceArray<int32_t> ref_ids(static_cast<std::size_t>(tc.m) * tc.top_k);
        DeviceArray<float> ref_vals(static_cast<std::size_t>(tc.m) * tc.top_k);
        dflash2::kernels::topk_candidates(logits.get(), tc.m, tc.valid, tc.rows, tc.top_k, tc.mult,
                                          tc.cap, ref_st_vals.get(), ref_st_ids.get(),
                                          ref_ids.get(), ref_vals.get(), ctx.stream.get());
        ctx.sync();
        SEPPIA_TEST_CHECK(got_ids.download() == ref_ids.download());
        const auto gv = got_vals.download();
        const auto rv = ref_vals.download();
        for (std::size_t i = 0; i < gv.size(); ++i) {
            SEPPIA_TEST_NEAR(gv[i], rv[i], 1e-4);
        }
    }
}

void test_fused_norm_rope_and_conv(GpuContext& ctx) {
    Rng rng(701);
    for (int head_dim : {128, 64}) {
        const int tokens = 8;
        const int q_heads = 16;
        const int kv_heads = 4;
        const int q_dim = q_heads * head_dim;
        const int kv_dim = kv_heads * head_dim;
        const float eps = 1e-6f;
        const float theta = 10000000.0f;
        const int64_t prefix = 2045;

        const auto qkv_f = randn_bf16(rng, static_cast<std::size_t>(tokens) * (q_dim + 2 * kv_dim), 0.5);
        const auto qw_f = randn_bf16(rng, head_dim, 0.5);
        const auto kw_f = randn_bf16(rng, head_dim, 0.5);
        DeviceArray<uint16_t> qkv_dev(to_bf16(qkv_f));
        DeviceArray<uint16_t> qw_dev(to_bf16(qw_f));
        DeviceArray<uint16_t> kw_dev(to_bf16(kw_f));
        DeviceArray<int64_t> pos_dev(std::vector<int64_t>{prefix});

        DeviceArray<uint16_t> q_fused(tokens * q_dim), k_fused(tokens * kv_dim), v_fused(tokens * kv_dim);
        DeviceArray<uint16_t> q_ref(tokens * q_dim), k_ref(tokens * kv_dim), v_ref(tokens * kv_dim);
        dflash2::kernels::fused_qkv_norm_rope(
            reinterpret_cast<const __nv_bfloat16*>(qkv_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(qw_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
            reinterpret_cast<__nv_bfloat16*>(q_fused.get()),
            reinterpret_cast<__nv_bfloat16*>(k_fused.get()),
            reinterpret_cast<__nv_bfloat16*>(v_fused.get()), tokens, q_heads, kv_heads, head_dim,
            eps, theta, pos_dev.get(), 0, ctx.stream.get());

        dflash2::kernels::split_qkv(
            reinterpret_cast<const __nv_bfloat16*>(qkv_dev.get()),
            reinterpret_cast<__nv_bfloat16*>(q_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(k_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(v_ref.get()), tokens, q_dim, kv_dim, ctx.stream.get());
        seppia::kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(q_ref.get()),
                                        reinterpret_cast<const __nv_bfloat16*>(qw_dev.get()),
                                        tokens * q_heads, head_dim, eps,
                                        reinterpret_cast<__nv_bfloat16*>(q_ref.get()), ctx.stream.get());
        seppia::kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(k_ref.get()),
                                        reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
                                        tokens * kv_heads, head_dim, eps,
                                        reinterpret_cast<__nv_bfloat16*>(k_ref.get()), ctx.stream.get());
        seppia::kernels::rope::Args rargs{};
        rargs.q = reinterpret_cast<__nv_bfloat16*>(q_ref.get());
        rargs.k = reinterpret_cast<__nv_bfloat16*>(k_ref.get());
        rargs.tokens = tokens;
        rargs.q_heads = q_heads;
        rargs.kv_heads = kv_heads;
        rargs.positions = pos_dev.get();
        rargs.pos_stride = 0;
        rargs.params.head_dim = head_dim;
        rargs.params.theta = theta;
        seppia::kernels::rope::apply_neox(rargs, ctx.stream.get());
        ctx.sync();
        OracleCheck chk_q{"dflash2_fused_qkv_q", 1e-2, 1e-2, 1.0};
        OracleCheck chk_k{"dflash2_fused_qkv_k", 1e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_q(bf16_download(q_fused), to_f64(bf16_download(q_ref))));
        SEPPIA_TEST_CHECK(chk_k(bf16_download(k_fused), to_f64(bf16_download(k_ref))));
        SEPPIA_TEST_CHECK(v_fused.download() == v_ref.download());

        const int ring_slots = 2048;
        const auto kv_f = randn_bf16(rng, static_cast<std::size_t>(tokens) * 2 * kv_dim, 0.5);
        DeviceArray<uint16_t> kv_dev(to_bf16(kv_f));
        DeviceArray<uint16_t> kr_fused(ring_slots * kv_dim), vr_fused(ring_slots * kv_dim);
        DeviceArray<uint16_t> kr_ref(ring_slots * kv_dim), vr_ref(ring_slots * kv_dim);
        CUDA_CHECK(cudaMemsetAsync(kr_fused.get(), 0, kr_fused.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(vr_fused.get(), 0, vr_fused.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(kr_ref.get(), 0, kr_ref.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(vr_ref.get(), 0, vr_ref.bytes(), ctx.stream.get()));
        dflash2::kernels::fused_kv_norm_rope_store(
            reinterpret_cast<const __nv_bfloat16*>(kv_dev.get()),
            reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
            reinterpret_cast<__nv_bfloat16*>(kr_fused.get()),
            reinterpret_cast<__nv_bfloat16*>(vr_fused.get()), tokens, kv_heads, head_dim, eps,
            theta, pos_dev.get(), 0, ring_slots, ctx.stream.get());
        DeviceArray<uint16_t> k_tmp(tokens * kv_dim), v_tmp(tokens * kv_dim);
        dflash2::kernels::split_kv(reinterpret_cast<const __nv_bfloat16*>(kv_dev.get()),
                                   reinterpret_cast<__nv_bfloat16*>(k_tmp.get()),
                                   reinterpret_cast<__nv_bfloat16*>(v_tmp.get()), tokens, kv_dim,
                                   ctx.stream.get());
        seppia::kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(k_tmp.get()),
                                        reinterpret_cast<const __nv_bfloat16*>(kw_dev.get()),
                                        tokens * kv_heads, head_dim, eps,
                                        reinterpret_cast<__nv_bfloat16*>(k_tmp.get()), ctx.stream.get());
        seppia::kernels::rope::Args krargs{};
        krargs.q = reinterpret_cast<__nv_bfloat16*>(k_tmp.get());
        krargs.tokens = tokens;
        krargs.q_heads = kv_heads;
        krargs.pos_offset = prefix;
        krargs.params.head_dim = head_dim;
        krargs.params.theta = theta;
        seppia::kernels::rope::apply_neox(krargs, ctx.stream.get());
        dflash2::kernels::store_ring_kv(
            reinterpret_cast<const __nv_bfloat16*>(k_tmp.get()),
            reinterpret_cast<const __nv_bfloat16*>(v_tmp.get()),
            reinterpret_cast<__nv_bfloat16*>(kr_ref.get()),
            reinterpret_cast<__nv_bfloat16*>(vr_ref.get()), tokens, prefix, ring_slots, kv_dim,
            ctx.stream.get());
        ctx.sync();
        OracleCheck chk_kr{"dflash2_fused_kv_ring_k", 1e-2, 1e-2, 1.0};
        SEPPIA_TEST_CHECK(chk_kr(bf16_download(kr_fused), to_f64(bf16_download(kr_ref))));
        SEPPIA_TEST_CHECK(vr_fused.download() == vr_ref.download());
    }

    const int tokens = 8;
    const int hidden = 2304;
    const int taps = 2;
    const int group = 16;
    const int ng = hidden / group;
    const int dstride = 2 * taps * ng;
    const auto x_f = randn_bf16(rng, tokens * hidden, 0.5);
    const auto d_f = randn_bf16(rng, tokens * dstride, 0.25);
    const auto b_f = randn_bf16(rng, taps * hidden, 0.5);
    const auto nw_f = randn_bf16(rng, hidden, 0.5);
    const auto res_f = randn_bf16(rng, tokens * hidden, 0.5);
    DeviceArray<uint16_t> x_dev(to_bf16(x_f)), d_dev(to_bf16(d_f)), b_dev(to_bf16(b_f)), nw_dev(to_bf16(nw_f));
    DeviceArray<uint16_t> res_fused(to_bf16(res_f)), h_fused(tokens * hidden);
    DeviceArray<uint16_t> res_ref(to_bf16(res_f)), h_ref(tokens * hidden);
    dflash2::kernels::grouped_conv_add_norm(
        reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(b_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(nw_dev.get()),
        reinterpret_cast<__nv_bfloat16*>(res_fused.get()),
        reinterpret_cast<__nv_bfloat16*>(h_fused.get()), tokens, hidden, tokens, taps, group,
        dstride, taps * ng, 1e-6f, ctx.stream.get());
    dflash2::kernels::grouped_conv(
        reinterpret_cast<const __nv_bfloat16*>(x_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(d_dev.get()),
        reinterpret_cast<const __nv_bfloat16*>(b_dev.get()),
        reinterpret_cast<__nv_bfloat16*>(res_ref.get()), tokens, hidden, tokens, taps, group,
        dstride, taps * ng, true, ctx.stream.get());
    seppia::kernels::norm::rms_norm(reinterpret_cast<const __nv_bfloat16*>(res_ref.get()),
                                    reinterpret_cast<const __nv_bfloat16*>(nw_dev.get()), tokens,
                                    hidden, 1e-6f,
                                    reinterpret_cast<__nv_bfloat16*>(h_ref.get()), ctx.stream.get());
    ctx.sync();
    SEPPIA_TEST_CHECK(res_fused.download() == res_ref.download());
    OracleCheck chk_cn{"dflash2_grouped_conv_add_norm", 5e-3, 5e-3, 1.0};
    SEPPIA_TEST_CHECK(chk_cn(bf16_download(h_fused), to_f64(bf16_download(h_ref))));
}

void make_split_q8_0(Rng& rng, int rows, int cols, double scale, std::vector<int8_t>& qs,
                     std::vector<uint16_t>& ds) {
    const int nblocks = cols / 32;
    qs.resize(static_cast<std::size_t>(rows) * cols);
    ds.resize(static_cast<std::size_t>(rows) * nblocks);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            const float d = static_cast<float>(scale * rng.uniform(0.5, 1.5) / 127.0);
            ds[static_cast<std::size_t>(r) * nblocks + b] = f32_to_f16(d);
            int8_t* qp = qs.data() + (static_cast<std::size_t>(r) * nblocks + b) * 32u;
            for (int i = 0; i < 32; ++i) {
                const int q = static_cast<int>(rng.next() % 255) - 127;
                qp[i] = static_cast<int8_t>(q);
            }
        }
    }
}

void test_gemv_topk_q8_split(GpuContext& ctx) {
    Rng rng(801);
    const int rows = 4224;
    const int valid_vocab = 4150;
    const int cols = 2048;
    const int nblocks = cols / 32;

    std::vector<int8_t> qs;
    std::vector<uint16_t> ds;
    make_split_q8_0(rng, rows, cols, 0.25, qs, ds);

    const auto copy_row = [&](int dst_r, int src_r) {
        std::memcpy(qs.data() + static_cast<std::size_t>(dst_r) * cols,
                    qs.data() + static_cast<std::size_t>(src_r) * cols,
                    static_cast<std::size_t>(cols));
        std::memcpy(ds.data() + static_cast<std::size_t>(dst_r) * nblocks,
                    ds.data() + static_cast<std::size_t>(src_r) * nblocks,
                    static_cast<std::size_t>(nblocks) * sizeof(uint16_t));
    };
    for (int b = 0; b < nblocks; ++b) {
        ds[static_cast<std::size_t>(17) * nblocks + b] = f32_to_f16(0.05f);
        int8_t* qp = qs.data() + (static_cast<std::size_t>(17) * nblocks + b) * 32u;
        for (int i = 0; i < 32; ++i) qp[i] = 100;
    }
    copy_row(2051, 17);

    for (int r = valid_vocab; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            ds[static_cast<std::size_t>(r) * nblocks + b] = f32_to_f16(0.5f);
            int8_t* qp = qs.data() + (static_cast<std::size_t>(r) * nblocks + b) * 32u;
            for (int i = 0; i < 32; ++i) qp[i] = 127;
        }
    }

    DeviceArray<int8_t> w_qs(qs);
    DeviceArray<uint16_t> w_ds(ds);
    const weights::Dense w_q8{w_qs.get(), w_ds.get(), nullptr, nullptr, rows, cols, 0,
                              weights::DenseFormat::q8_0};
    weights::Dense w_interleaved = w_q8;
    w_interleaved.scales = nullptr;
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_q8, 1, 1));
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_q8, 7, 16));
    SEPPIA_TEST_CHECK(seppia::kernels::dense::supports_gemv_topk(w_q8, 8, 1));
    SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_interleaved, 7, 16));
    weights::Dense w_bad_k = w_q8;
    w_bad_k.cols = 256;
    SEPPIA_TEST_CHECK(!seppia::kernels::dense::supports_gemv_topk(w_bad_k, 7, 16));

    for (const int m : {1, 4, 7, 8}) {
        auto x_f = randn_bf16(rng, static_cast<std::size_t>(m) * cols, 0.35);
        for (int c = 0; c < cols; ++c) x_f[c] = std::fabs(x_f[c]) + 0.1f;
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));

        DeviceArray<float> logits_dev(static_cast<std::size_t>(m) * rows);
        seppia::kernels::dense::gemv(x_dev.get(), m, cols, w_q8, logits_dev.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
        ctx.sync();
        const auto logits_h = logits_dev.download();

        for (const int top_k : {1, 16}) {
            const int n_blocks =
                seppia::kernels::dense::gemv_topk_blocks(w_q8, valid_vocab, ctx.facts);
            DeviceArray<float> st_vals(static_cast<std::size_t>(m) * n_blocks * top_k);
            DeviceArray<int32_t> st_ids(static_cast<std::size_t>(m) * n_blocks * top_k);
            DeviceArray<int32_t> got_ids(static_cast<std::size_t>(m) * top_k);
            DeviceArray<float> got_vals(static_cast<std::size_t>(m) * top_k);

            seppia::kernels::dense::gemv_topk(x_dev.get(), m, cols, w_q8, valid_vocab, top_k,
                                              st_vals.get(), st_ids.get(), ctx.facts, ctx.paths,
                                              ctx.stream.get());
            seppia::kernels::dense::gemv_topk_merge(st_vals.get(), st_ids.get(), m, n_blocks, top_k,
                                                    got_ids.get(), got_vals.get(),
                                                    ctx.stream.get());

            DeviceArray<int32_t> df_ids(static_cast<std::size_t>(m) * top_k);
            DeviceArray<float> df_vals(static_cast<std::size_t>(m) * top_k);
            dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), m, n_blocks, top_k, 1.0f,
                                         0.0f, df_ids.get(), df_vals.get(), ctx.stream.get());
            ctx.sync();

            const auto ids_h = got_ids.download();
            const auto vals_h = got_vals.download();
            SEPPIA_TEST_CHECK(ids_h == df_ids.download());
            SEPPIA_TEST_CHECK(vals_h == df_vals.download());

            for (int r = 0; r < m; ++r) {
                std::vector<int32_t> order(static_cast<std::size_t>(valid_vocab));
                std::iota(order.begin(), order.end(), 0);
                const float* row_p = logits_h.data() + static_cast<std::size_t>(r) * rows;
                std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                                  [row_p](int32_t a, int32_t b) {
                                      if (row_p[a] != row_p[b]) return row_p[a] > row_p[b];
                                      return a < b;
                                  });
                if (r == 0) SEPPIA_TEST_EQ(order[0], 17);
                for (int k = 0; k < top_k; ++k) {
                    const std::size_t idx = static_cast<std::size_t>(r) * top_k + k;
                    SEPPIA_TEST_CHECK(ids_h[idx] >= 0 && ids_h[idx] < valid_vocab);
                    SEPPIA_TEST_EQ(ids_h[idx], order[static_cast<std::size_t>(k)]);
                    SEPPIA_TEST_EQ(vals_h[idx], row_p[order[static_cast<std::size_t>(k)]]);
                }
            }
        }

        nn::LmHead lm_head{w_q8, &ctx.facts, &ctx.paths, {}, 0};
        SEPPIA_TEST_CHECK(lm_head.supports_argmax_fused(m));
        nn::Ctx mc = nn::Ctx::measure();
        const nn::Tensor<const __nv_bfloat16> x_t{
            reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m, cols};
        SEPPIA_TEST_CHECK(lm_head.argmax_fused(mc, x_t, nullptr, valid_vocab));
        const std::size_t ws_bytes = mc.total_bytes();
        SEPPIA_TEST_CHECK(ws_bytes > 0);

        DeviceArray<uint8_t> ws_dev(ws_bytes);
        DeviceArray<int32_t> out_ids(m);
        nn::Ctx run_c = nn::Ctx::over(ws_dev.get(), ws_bytes, ctx.stream.get());
        SEPPIA_TEST_CHECK(lm_head.argmax_fused(run_c, x_t, out_ids.get(), valid_vocab));
        ctx.sync();
        const auto fused_argmax = out_ids.download();
        for (int r = 0; r < m; ++r) {
            const float* row_p = logits_h.data() + static_cast<std::size_t>(r) * rows;
            int32_t best = 0;
            for (int v = 1; v < valid_vocab; ++v) {
                if (row_p[v] > row_p[best]) best = v;
            }
            SEPPIA_TEST_EQ(fused_argmax[static_cast<std::size_t>(r)], best);
        }

        if (m >= 4) {
            std::vector<int32_t> drafts(static_cast<std::size_t>(m - 1));
            drafts[0] = fused_argmax[0];
            drafts[1] = fused_argmax[1];
            drafts[2] = (fused_argmax[2] + 1) % valid_vocab;
            for (int i = 3; i < m - 1; ++i) drafts[static_cast<std::size_t>(i)] = fused_argmax[static_cast<std::size_t>(i)];
            DeviceArray<int32_t> ddraft(drafts);
            DeviceArray<seppia::kernels::head::AcceptResult> dacc(1);
            nn::Sampler sampler{};
            nn::Ctx sc = nn::Ctx::over(ws_dev.get(), ws_bytes, ctx.stream.get());
            sampler.verify_greedy_from_argmax(sc, out_ids.get(), ddraft.get(), m, dacc.get());
            ctx.sync();
            const auto acc = dacc.download()[0];
            SEPPIA_TEST_EQ(acc.accepted, 2);
            SEPPIA_TEST_EQ(acc.next, fused_argmax[2]);
        }
    }
}

void test_int4_g32_lm_head_topk(GpuContext& ctx) {
    Rng rng(851);
    const int rows = 4224;
    const int valid_vocab = 4150;
    const int cols = 2048;
    const int nblocks = cols / 32;
    const int top_k = 16;

    std::vector<int8_t> qs;
    std::vector<uint16_t> ds;
    make_split_q8_0(rng, rows, cols, 0.25, qs, ds);
    for (int r = valid_vocab; r < rows; ++r) {
        for (int b = 0; b < nblocks; ++b) {
            ds[static_cast<std::size_t>(r) * nblocks + b] = f32_to_f16(0.5f);
            int8_t* qp = qs.data() + (static_cast<std::size_t>(r) * nblocks + b) * 32u;
            for (int i = 0; i < 32; ++i) qp[i] = 127;
        }
    }
    for (int p = 0; p < 20; ++p) {
        const int r = 50 + p * 173;
        const float amp = 0.04f + 0.004f * static_cast<float>(p);
        for (int b = 0; b < nblocks; ++b) {
            ds[static_cast<std::size_t>(r) * nblocks + b] = f32_to_f16(amp);
            int8_t* qp = qs.data() + (static_cast<std::size_t>(r) * nblocks + b) * 32u;
            for (int i = 0; i < 32; ++i) qp[i] = static_cast<int8_t>(96 + ((i + p) & 15));
        }
    }

    DeviceArray<int8_t> w_qs(qs);
    DeviceArray<uint16_t> w_ds(ds);
    const weights::Dense w_q8{w_qs.get(), w_ds.get(), nullptr, nullptr, rows, cols, 0,
                              weights::DenseFormat::q8_0};

    DeviceArray<uint32_t> q4_words(static_cast<std::size_t>(rows) * (cols / 8));
    DeviceArray<uint16_t> q4_scales(static_cast<std::size_t>(rows) * nblocks);
    dflash2::kernels::quantize_q8_split_to_int4_g32(w_q8, q4_words.get(), q4_scales.get(),
                                                    ctx.stream.get());
    ctx.sync();

    const weights::Dense w_i4{q4_words.get(), q4_scales.get(), nullptr, nullptr, rows, cols, 32,
                              weights::DenseFormat::int4};
    SEPPIA_TEST_CHECK(dflash2::kernels::supports_int4_g32_lm_head_topk(w_i4, 7, top_k));

    const auto q4_h = q4_words.download();
    const auto s4_h = q4_scales.download();
    std::vector<double> w_i4_ref(static_cast<std::size_t>(valid_vocab) * cols, 0.0);
    for (int r = 0; r < valid_vocab; ++r) {
        for (int blk = 0; blk < nblocks; ++blk) {
            const std::size_t gblk = static_cast<std::size_t>(r) * nblocks + blk;
            const double d = static_cast<double>(f16_to_f32(s4_h[gblk]));
            for (int t = 0; t < 4; ++t) {
                const uint32_t word = q4_h[gblk * 4u + static_cast<std::size_t>(t)];
                for (int b = 0; b < 4; ++b) {
                    const uint32_t byte = (word >> (8 * b)) & 0xFFu;
                    const int ul = static_cast<int>(byte & 0x0Fu);
                    const int uh = static_cast<int>((byte >> 4) & 0x0Fu);
                    SEPPIA_TEST_CHECK(ul >= 1 && ul <= 15);
                    SEPPIA_TEST_CHECK(uh >= 1 && uh <= 15);
                    const int c_lo = blk * 32 + 4 * t + b;
                    const int c_hi = blk * 32 + 16 + 4 * t + b;
                    w_i4_ref[static_cast<std::size_t>(r) * cols + c_lo] = d * static_cast<double>(ul - 8);
                    w_i4_ref[static_cast<std::size_t>(r) * cols + c_hi] = d * static_cast<double>(uh - 8);
                }
            }
        }
    }

    for (const int m : {1, 4, 7}) {
        auto x_f = randn_bf16(rng, static_cast<std::size_t>(m) * cols, 0.25);
        for (int mi = 0; mi < m; ++mi) {
            for (int c = 0; c < cols; ++c) {
                x_f[static_cast<std::size_t>(mi) * cols + c] =
                    std::fabs(x_f[static_cast<std::size_t>(mi) * cols + c]) + 0.05f;
            }
        }
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));

        const int n_blocks = int4_g32_topk_blocks(valid_vocab, ctx.facts.sms);
        DeviceArray<float> st_vals(static_cast<std::size_t>(m) * n_blocks * top_k);
        DeviceArray<int32_t> st_ids(static_cast<std::size_t>(m) * n_blocks * top_k);
        DeviceArray<int32_t> got_ids(static_cast<std::size_t>(m) * top_k);
        DeviceArray<float> got_vals(static_cast<std::size_t>(m) * top_k);

        dflash2::kernels::int4_g32_lm_head_topk(
            reinterpret_cast<const __nv_bfloat16*>(x_dev.get()), m, cols, w_i4, valid_vocab, top_k,
            st_vals.get(), st_ids.get(), ctx.facts, ctx.paths, ctx.stream.get());
        dflash2::kernels::topk_merge(st_vals.get(), st_ids.get(), m, n_blocks, top_k, 1.0f, 0.0f,
                                     got_ids.get(), got_vals.get(), ctx.stream.get());

        DeviceArray<float> q8_logits(static_cast<std::size_t>(m) * rows);
        seppia::kernels::dense::gemv(x_dev.get(), m, cols, w_q8, q8_logits.get(), ctx.facts,
                                     ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto ids_h = got_ids.download();
        const auto vals_h = got_vals.download();
        const auto q8_h = q8_logits.download();

        for (int mi = 0; mi < m; ++mi) {
            const float* xm = x_f.data() + static_cast<std::size_t>(mi) * cols;
            std::vector<int32_t> q8_order(static_cast<std::size_t>(valid_vocab));
            std::iota(q8_order.begin(), q8_order.end(), 0);
            const float* q8_row = q8_h.data() + static_cast<std::size_t>(mi) * rows;
            std::partial_sort(q8_order.begin(), q8_order.begin() + top_k, q8_order.end(),
                              [q8_row](int32_t a, int32_t b) {
                                  if (q8_row[a] != q8_row[b]) return q8_row[a] > q8_row[b];
                                  return a < b;
                              });

            int overlap = 0;
            for (int k = 0; k < top_k; ++k) {
                const int32_t id = ids_h[static_cast<std::size_t>(mi) * top_k + k];
                const float got_v = vals_h[static_cast<std::size_t>(mi) * top_k + k];
                SEPPIA_TEST_CHECK(id >= 0 && id < valid_vocab);
                SEPPIA_TEST_CHECK(std::isfinite(got_v));
                double dot_i4 = 0.0;
                const double* wr = w_i4_ref.data() + static_cast<std::size_t>(id) * cols;
                for (int c = 0; c < cols; ++c) dot_i4 += static_cast<double>(xm[c]) * wr[c];
                const double tol = 0.02 * std::fabs(dot_i4) + 0.5;
                SEPPIA_TEST_CHECK(std::fabs(static_cast<double>(got_v) - dot_i4) <= tol);
                if (std::find(q8_order.begin(), q8_order.begin() + top_k, id) !=
                    q8_order.begin() + top_k) {
                    ++overlap;
                }
            }
            SEPPIA_TEST_EQ(ids_h[static_cast<std::size_t>(mi) * top_k], q8_order[0]);
            SEPPIA_TEST_CHECK(overlap >= 14);
        }
    }
}

void test_gemv_q8_split_k2_cta(GpuContext& ctx) {
    Rng rng(901);
    struct Case { int m; int rows; int cols; };
    const Case cases[] = {
        {8, 2048, 4096},
        {7, 2048, 4096},
        {4, 2048, 4096},
        {8, 2040, 4096},
        {8, 2048, 2048},
        {8, 1024, 4096},
    };
    gpu::Facts facts_sm80 = ctx.facts;
    facts_sm80.sms = 74;
    gpu::Facts facts_sk1 = ctx.facts;
    facts_sk1.sms = 128;

    for (const Case& tc : cases) {
        const int nblocks = tc.cols / 32;
        std::vector<int8_t> qs;
        std::vector<uint16_t> ds;
        make_split_q8_0(rng, tc.rows, tc.cols, 0.25, qs, ds);
        const auto x_f = randn_bf16(rng, static_cast<std::size_t>(tc.m) * tc.cols, 0.3);

        DeviceArray<int8_t> w_qs(qs);
        DeviceArray<uint16_t> w_ds(ds);
        DeviceArray<uint16_t> x_dev(to_bf16(x_f));
        const weights::Dense w_q8{w_qs.get(), w_ds.get(), nullptr, nullptr, tc.rows, tc.cols, 0,
                                  weights::DenseFormat::q8_0};

        DeviceArray<float> out_k2(static_cast<std::size_t>(tc.m) * tc.rows);
        DeviceArray<float> out_sk1(static_cast<std::size_t>(tc.m) * tc.rows);
        DeviceArray<uint16_t> out_bf16(static_cast<std::size_t>(tc.m) * tc.rows);

        seppia::kernels::dense::gemv(x_dev.get(), tc.m, tc.cols, w_q8, out_k2.get(), facts_sm80,
                                     ctx.paths, ctx.stream.get());
        seppia::kernels::dense::gemv(x_dev.get(), tc.m, tc.cols, w_q8, out_sk1.get(), facts_sk1,
                                     ctx.paths, ctx.stream.get());
        seppia::kernels::dense::gemv_bf16(x_dev.get(), tc.m, tc.cols, w_q8, out_bf16.get(),
                                          facts_sm80, ctx.paths, ctx.stream.get());
        ctx.sync();

        const auto got_k2 = out_k2.download();
        const auto got_sk1 = out_sk1.download();
        const auto got_bf16 = bf16_download(out_bf16);
        SEPPIA_TEST_CHECK(got_k2 == got_bf16);

        double err2 = 0.0;
        double ref2 = 0.0;
        double max_sk_diff = 0.0;
        for (int mi = 0; mi < tc.m; ++mi) {
            const float* xm = x_f.data() + static_cast<std::size_t>(mi) * tc.cols;
            for (int r = 0; r < tc.rows; ++r) {
                const std::size_t idx = static_cast<std::size_t>(mi) * tc.rows + r;
                SEPPIA_TEST_CHECK(std::isfinite(got_k2[idx]));
                max_sk_diff = std::max(max_sk_diff,
                                       std::fabs(static_cast<double>(got_k2[idx]) -
                                                 static_cast<double>(got_sk1[idx])));
                double acc = 0.0;
                for (int b = 0; b < nblocks; ++b) {
                    const double d = static_cast<double>(
                        f16_to_f32(ds[static_cast<std::size_t>(r) * nblocks + b]));
                    const int8_t* qp = qs.data() + (static_cast<std::size_t>(r) * nblocks + b) * 32u;
                    double bdot = 0.0;
                    for (int i = 0; i < 32; ++i) {
                        bdot += static_cast<double>(qp[i]) * static_cast<double>(xm[b * 32 + i]);
                    }
                    acc += d * bdot;
                }
                const double diff = static_cast<double>(got_k2[idx]) - acc;
                err2 += diff * diff;
                ref2 += acc * acc;
            }
        }
        const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
        const double rms = std::sqrt(ref2 / static_cast<double>(got_k2.size()));
        SEPPIA_TEST_CHECK(rel_l2 < 1.5e-2);
        SEPPIA_TEST_CHECK(max_sk_diff <= 0.01 * rms + 1e-2);
    }
}

}

int main() {
    if (skip_without_gpu()) return 77;
    GpuContext ctx;
    return seppia::test::run("dflash2_kernels", [&] {
        test_grouped_conv(ctx);
        test_block_attention(ctx);
        test_topk_candidates(ctx);
        test_topk_nan_safety(ctx);
        test_gemv_topk(ctx);
        test_gemv_dflash2_shapes(ctx);
        test_selector_walk(ctx);
        test_int4_quant_and_gemv(ctx);
        test_q6k_lm_head_topk(ctx);
        test_fused_norm_rope_and_conv(ctx);
        test_gemv_topk_q8_split(ctx);
        test_int4_g32_lm_head_topk(ctx);
        test_gemv_q8_split_k2_cta(ctx);
    });
}
