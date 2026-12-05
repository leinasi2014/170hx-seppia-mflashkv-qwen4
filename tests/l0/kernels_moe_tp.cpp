#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"
#include "models/common/nvfp4_reorder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <optional>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;
namespace kq = seppia::kernels;

namespace {

constexpr int k_hidden = 2048;
constexpr int k_inter_full = 512;
constexpr int k_inter_half = 256;
constexpr int k_experts = 256;
constexpr int k_alloc = 12;
constexpr int k_topk = 8;

constexpr moe::Shape k_shape_full{.hidden = k_hidden, .inter = k_inter_full, .experts = k_experts,
                                  .top_k = k_topk, .softcap_act = false};
constexpr moe::Shape k_shape_half{.hidden = k_hidden, .inter = k_inter_half, .experts = k_experts,
                                  .top_k = k_topk, .softcap_act = false};

std::size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    if (a.size() != b.size()) return a.size() + b.size() + 1;
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, &a[i], sizeof(uint32_t));
        std::memcpy(&bb, &b[i], sizeof(uint32_t));
        if (ba != bb) ++diffs;
    }
    return diffs;
}

bool all_zeros_u32(const std::vector<uint32_t>& v) noexcept {
    for (uint32_t x : v) {
        if (x != 0u) return false;
    }
    return true;
}

struct Raw {
    weights::ExpertFormat fmt = weights::ExpertFormat::bf16;
    int rows = 0;
    int cols = 0;
    std::size_t row_bytes = 0;
    std::vector<uint8_t> bytes;
};

weights::Storage storage_of(weights::ExpertFormat f) {
    switch (f) {
        case weights::ExpertFormat::bf16: return weights::Storage::bf16;
        case weights::ExpertFormat::q8_0: return weights::Storage::q8_0;
        case weights::ExpertFormat::q4_k: return weights::Storage::q4_k;
        case weights::ExpertFormat::iq4_xs: return weights::Storage::iq4_xs;
        default: throw std::invalid_argument("kernels_moe_tp: unsupported test format");
    }
}

std::string fmt_name(weights::ExpertFormat f) {
    const auto n = weights::name_of(f);
    return std::string(n.data(), n.size());
}

std::size_t row_bytes_of(weights::ExpertFormat f, int cols) {
    return weights::storage_bytes(storage_of(f), static_cast<std::size_t>(cols)).value();
}

void fill_row(Rng& rng, weights::ExpertFormat f, int cols, double sd, uint8_t* rp) {
    if (f == weights::ExpertFormat::bf16) {
        const std::vector<float> v = randn_bf16(rng, static_cast<std::size_t>(cols), sd);
        const auto bf = to_bf16(v);
        std::memcpy(rp, bf.data(), bf.size() * 2);
    } else if (f == weights::ExpertFormat::q8_0) {
        for (int b = 0; b < cols / 32; ++b) {
            kq::BlockQ8_0 blk{};
            blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
            for (int j = 0; j < 32; ++j) {
                blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
            }
            std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
        }
    } else if (f == weights::ExpertFormat::q4_k) {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockQ4_K blk{};
            blk.d = f32_to_f16(static_cast<float>(sd / 8.0 * rng.uniform(0.5, 1.5)));
            blk.dmin = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.2, 1.0)));
            for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
            std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
        }
    } else {
        for (int b = 0; b < cols / 256; ++b) {
            kq::BlockIQ4_XS blk{};
            blk.d = f32_to_f16(static_cast<float>(sd / 128.0 * rng.uniform(0.5, 1.5)));
            blk.scales_h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
            for (uint8_t& sl : blk.scales_l) sl = static_cast<uint8_t>(rng.next() & 0xFFu);
            for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
            std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
        }
    }
}

Raw make_raw(Rng& rng, weights::ExpertFormat f, int rows, int cols, double sd) {
    Raw r;
    r.fmt = f;
    r.rows = rows;
    r.cols = cols;
    r.row_bytes = row_bytes_of(f, cols);
    r.bytes.resize(static_cast<std::size_t>(k_alloc) * rows * r.row_bytes);
    for (std::size_t i = 0; i < static_cast<std::size_t>(k_alloc) * rows; ++i) {
        fill_row(rng, f, cols, sd, r.bytes.data() + i * r.row_bytes);
    }
    return r;
}

std::vector<float> decode(const Raw& r) {
    std::vector<float> out(static_cast<std::size_t>(k_alloc) * r.rows * r.cols);
    for (std::size_t i = 0; i < static_cast<std::size_t>(k_alloc) * r.rows; ++i) {
        const uint8_t* rp = r.bytes.data() + i * r.row_bytes;
        if (r.fmt == weights::ExpertFormat::bf16) {
            for (int c = 0; c < r.cols; ++c) {
                uint16_t bits = 0;
                std::memcpy(&bits, rp + static_cast<std::size_t>(c) * 2, 2);
                out[i * r.cols + c] = bf16_to_f32(bits);
            }
        } else {
            model::dequant_row_f32(storage_of(r.fmt), rp, r.cols, &out[i * r.cols]);
        }
        for (int c = 0; c < r.cols; ++c) out[i * r.cols + c] = round_bf16_f32(out[i * r.cols + c]);
    }
    return out;
}

Raw slice_w13(const Raw& full, weights::GateUpLayout layout, int half) {
    Raw r;
    r.fmt = full.fmt;
    r.rows = 2 * k_inter_half;
    r.cols = full.cols;
    r.row_bytes = full.row_bytes;
    r.bytes.resize(static_cast<std::size_t>(k_alloc) * r.rows * r.row_bytes);
    for (int e = 0; e < k_alloc; ++e) {
        for (int row = 0; row < r.rows; ++row) {
            int src = 0;
            if (layout == weights::GateUpLayout::split) {
                src = row < k_inter_half ? half * k_inter_half + row
                                         : k_inter_full + half * k_inter_half + (row - k_inter_half);
            } else {
                src = 2 * half * k_inter_half + row;
            }
            std::memcpy(r.bytes.data() + (static_cast<std::size_t>(e) * r.rows + row) * r.row_bytes,
                        full.bytes.data() + (static_cast<std::size_t>(e) * full.rows + src) * full.row_bytes,
                        r.row_bytes);
        }
    }
    return r;
}

Raw slice_w2(const Raw& full, int half) {
    Raw r;
    r.fmt = full.fmt;
    r.rows = full.rows;
    r.cols = k_inter_half;
    r.row_bytes = row_bytes_of(full.fmt, k_inter_half);
    r.bytes.resize(static_cast<std::size_t>(k_alloc) * r.rows * r.row_bytes);
    for (std::size_t row = 0; row < static_cast<std::size_t>(k_alloc) * r.rows; ++row) {
        std::memcpy(r.bytes.data() + row * r.row_bytes,
                    full.bytes.data() + row * full.row_bytes + static_cast<std::size_t>(half) * r.row_bytes,
                    r.row_bytes);
    }
    return r;
}

struct DevExpert {
    DeviceArray<uint8_t> w13;
    std::optional<DeviceArray<uint8_t>> w13_sc;
    DeviceArray<uint8_t> w2;
    std::optional<DeviceArray<uint8_t>> w2_sc;
    weights::Expert desc{};

    static void load_part(const GpuContext& ctx, const Raw& r, bool split_q8,
                          DeviceArray<uint8_t>& dst, std::optional<DeviceArray<uint8_t>>& sc,
                          const void*& out_w, const void*& out_sc) {
        if (split_q8 && r.fmt == weights::ExpertFormat::q8_0) {
            const std::size_t n_blk =
                static_cast<std::size_t>(k_alloc) * r.rows * static_cast<std::size_t>(r.cols / 32);
            DeviceArray<uint8_t> raw_dev(r.bytes);
            dst = DeviceArray<uint8_t>(moe::q8_0_split_qs_bytes(n_blk));
            sc.emplace(moe::q8_0_split_ds_bytes(n_blk));
            moe::split_q8_0_experts(raw_dev.get(), n_blk, dst.get(), sc->get(), ctx.stream.get());
            ctx.sync();
            out_w = dst.get();
            out_sc = sc->get();
            return;
        }
        dst = DeviceArray<uint8_t>(r.bytes);
        out_w = dst.get();
        out_sc = nullptr;
    }

    DevExpert(const GpuContext& ctx, const Raw& a, const Raw& b, weights::GateUpLayout layout,
              bool split_q8 = false) {
        load_part(ctx, a, split_q8, w13, w13_sc, desc.w13, desc.w13_scale);
        load_part(ctx, b, split_q8, w2, w2_sc, desc.w2, desc.w2_scale);
        desc.w13_format = a.fmt;
        desc.w2_format = b.fmt;
        desc.gate_up = layout;
    }
};

struct Stats {
    double rel_l2 = 0.0;
    double max_rel = 0.0;
};

Stats compare(const std::vector<float>& got, const std::vector<float>& want) {
    double num = 0.0, den = 0.0, worst = 0.0, big = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - want[i];
        num += d * d;
        den += static_cast<double>(want[i]) * want[i];
        worst = std::max(worst, std::fabs(d));
        big = std::max(big, static_cast<double>(std::fabs(want[i])));
    }
    return {std::sqrt(num / std::max(1e-30, den)), worst / std::max(1e-30, big)};
}

std::vector<int32_t> make_routing(Rng& rng, int m) {
    std::vector<int32_t> idx;
    for (int i = 0; i < m; ++i) {
        std::vector<int> p(k_alloc);
        std::iota(p.begin(), p.end(), 0);
        for (int k = k_alloc - 1; k > 0; --k) std::swap(p[k], p[rng.next() % static_cast<uint64_t>(k + 1)]);
        idx.insert(idx.end(), p.begin(), p.begin() + k_topk);
    }
    return idx;
}

bool eight_bit(weights::ExpertFormat f) {
    return f == weights::ExpertFormat::q4_k || f == weights::ExpertFormat::iq4_xs;
}

struct Bars {
    double l2;
    double max_rel;
};

bool judge(const char* what, const Stats& s, const Bars& bars) {
    const bool ok = std::isfinite(s.rel_l2) && s.rel_l2 < bars.l2 && s.max_rel < bars.max_rel;
    std::printf("%s %-58s rel_l2=%.5f (bar %.4f) max_err/max|ref|=%.5f (bar %.4f)\n", ok ? "PASS" : "FAIL",
                what, s.rel_l2, bars.l2, s.max_rel, bars.max_rel);
    return ok;
}

struct HalfPair {
    Raw w13_full, w2_full;
    Raw w13_h[2], w2_h[2];
    std::vector<float> dec13_h[2], dec2_h[2];
};

HalfPair make_pair(Rng& rng, weights::ExpertFormat up_fmt, weights::ExpertFormat dn_fmt,
                   weights::GateUpLayout layout) {
    HalfPair p;
    p.w13_full = make_raw(rng, up_fmt, 2 * k_inter_full, k_hidden, 0.03);
    p.w2_full = make_raw(rng, dn_fmt, k_hidden, k_inter_full, 0.03);
    for (int h = 0; h < 2; ++h) {
        p.w13_h[h] = slice_w13(p.w13_full, layout, h);
        p.w2_h[h] = slice_w2(p.w2_full, h);
        p.dec13_h[h] = decode(p.w13_h[h]);
        p.dec2_h[h] = decode(p.w2_h[h]);
    }
    return p;
}

double swiglu(double g, double u) { return g / (1.0 + std::exp(-g)) * u; }

bool test_decode(const GpuContext& ctx, Rng& rng, const HalfPair& p, weights::GateUpLayout layout,
                 int m, bool split_q8 = false) {
    const bool split = layout == weights::GateUpLayout::split;
    const DevExpert full(ctx, p.w13_full, p.w2_full, layout, split_q8);
    const DevExpert half0(ctx, p.w13_h[0], p.w2_h[0], layout, split_q8);
    const DevExpert half1(ctx, p.w13_h[1], p.w2_h[1], layout, split_q8);
    const DevExpert* halves[2] = {&half0, &half1};
    const weights::ExpertFormat uf = p.w13_full.fmt;
    const weights::ExpertFormat df = p.w2_full.fmt;
    const bool lossy = eight_bit(uf) || eight_bit(df);
    const Bars decode_bars =
        split_q8 ? (lossy ? Bars{0.02, 0.06} : Bars{0.01, 0.04})
                 : (lossy ? Bars{0.02, 0.06} : Bars{0.004, 0.02});
    const std::string tag = fmt_name(uf) + "/" + fmt_name(df) + (split_q8 ? " q8split" : "") +
                            (split ? " split" : " interleaved") + " M=" + std::to_string(m);

    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_hidden, 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int32_t> didx(idx);
    const std::size_t pairs = static_cast<std::size_t>(m) * k_topk;

    DeviceArray<uint16_t> act_full(pairs * k_inter_full);
    moe::up(dx.get(), m, didx.get(), full.desc, act_full.get(), ctx.facts, ctx.paths, ctx.stream.get(), k_shape_full);
    DeviceArray<uint16_t> act_half[2] = {DeviceArray<uint16_t>(pairs * k_inter_half), DeviceArray<uint16_t>(pairs * k_inter_half)};
    for (int h = 0; h < 2; ++h) {
        moe::up(dx.get(), m, didx.get(), halves[h]->desc, act_half[h].get(), ctx.facts, ctx.paths, ctx.stream.get(), k_shape_half);
    }
    ctx.sync();
    const auto a_full = bf16_download(act_full);
    const auto a_h0 = bf16_download(act_half[0]);
    const auto a_h1 = bf16_download(act_half[1]);

    std::vector<float> cat(a_full.size());
    for (std::size_t pr = 0; pr < pairs; ++pr) {
        for (int i = 0; i < k_inter_half; ++i) {
            cat[pr * k_inter_full + i] = a_h0[pr * k_inter_half + i];
            cat[pr * k_inter_full + k_inter_half + i] = a_h1[pr * k_inter_half + i];
        }
    }
    bool ok = judge((tag + " up: halves vs inter=512").c_str(), compare(cat, a_full), decode_bars);

    std::vector<float> got_h(pairs * k_inter_half * 2), ref_cpu(got_h.size());
    for (int h = 0; h < 2; ++h) {
        const std::vector<float>& dec = p.dec13_h[h];
        const auto& got = h == 0 ? a_h0 : a_h1;
        for (int mi = 0; mi < m; ++mi) {
            for (int k = 0; k < k_topk; ++k) {
                const int e = idx[static_cast<std::size_t>(mi) * k_topk + k];
                const std::size_t pr = static_cast<std::size_t>(mi) * k_topk + k;
                for (int i = 0; i < k_inter_half; ++i) {
                    const int gr = split ? i : 2 * i;
                    const int ur = split ? k_inter_half + i : 2 * i + 1;
                    const float* grow = &dec[(static_cast<std::size_t>(e) * 2 * k_inter_half + gr) * k_hidden];
                    const float* urow = &dec[(static_cast<std::size_t>(e) * 2 * k_inter_half + ur) * k_hidden];
                    double g = 0.0, u = 0.0;
                    for (int c = 0; c < k_hidden; ++c) {
                        const double xv = x[static_cast<std::size_t>(mi) * k_hidden + c];
                        g += static_cast<double>(grow[c]) * xv;
                        u += static_cast<double>(urow[c]) * xv;
                    }
                    ref_cpu[(static_cast<std::size_t>(h) * pairs + pr) * k_inter_half + i] = static_cast<float>(swiglu(g, u));
                    got_h[(static_cast<std::size_t>(h) * pairs + pr) * k_inter_half + i] = got[pr * k_inter_half + i];
                }
            }
        }
    }
    ok &= judge((tag + " up i=256 vs CPU FP64 oracle").c_str(), compare(got_h, ref_cpu), decode_bars);

    const std::vector<float> act2 = randn_bf16(rng, pairs * k_inter_full, 0.5);
    std::vector<float> wts(pairs);
    for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 1.0));
    DeviceArray<uint16_t> dact_full(to_bf16(act2));
    DeviceArray<float> dwts(wts);
    const moe::WorkspaceBytes wbf = moe::workspace_bytes(ctx.facts, ctx.paths, 8, 256, k_shape_full);
    const moe::WorkspaceBytes wbh = moe::workspace_bytes(ctx.facts, ctx.paths, 8, 256, k_shape_half);
    DeviceArray<uint8_t> scratch_f(wbf.scratch_bytes), scratch_h(wbh.scratch_bytes);
    DeviceArray<uint32_t> counters_f(std::max<std::size_t>(wbf.counter_bytes / 4, 64)),
        counters_h(std::max<std::size_t>(wbh.counter_bytes / 4, 64));
    const moe::Workspace ws_f{scratch_f.get(), scratch_f.bytes(), counters_f.get(), counters_f.bytes()};
    const moe::Workspace ws_h{scratch_h.get(), scratch_h.bytes(), counters_h.get(), counters_h.bytes()};
    DeviceArray<float> out_full(static_cast<std::size_t>(m) * k_hidden);
    moe::down(dact_full.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr, out_full.get(), nullptr,
              ws_f, ctx.facts, ctx.paths, ctx.stream.get(), k_shape_full);
    DeviceArray<float> out_half[2] = {DeviceArray<float>(static_cast<std::size_t>(m) * k_hidden), DeviceArray<float>(static_cast<std::size_t>(m) * k_hidden)};
    for (int h = 0; h < 2; ++h) {
        std::vector<float> slice(pairs * k_inter_half);
        for (std::size_t pr = 0; pr < pairs; ++pr) {
            for (int i = 0; i < k_inter_half; ++i) slice[pr * k_inter_half + i] = act2[pr * k_inter_full + h * k_inter_half + i];
        }
        DeviceArray<uint16_t> dact_h(to_bf16(slice));
        moe::down(dact_h.get(), m, didx.get(), dwts.get(), halves[h]->desc, nullptr, nullptr, out_half[h].get(),
                  nullptr, ws_h, ctx.facts, ctx.paths, ctx.stream.get(), k_shape_half);
        ctx.sync();
    }
    ctx.sync();
    const auto o_full = out_full.download();
    const auto o_h0 = out_half[0].download();
    const auto o_h1 = out_half[1].download();
    std::vector<float> sum(o_full.size());
    for (std::size_t i = 0; i < sum.size(); ++i) sum[i] = o_h0[i] + o_h1[i];
    ok &= judge((tag + " down: sum(halves) vs inter=512").c_str(), compare(sum, o_full), decode_bars);

    if (split_q8) {
        const DevExpert raw_full(ctx, p.w13_full, p.w2_full, layout, false);
        DeviceArray<uint16_t> act_raw(pairs * k_inter_full);
        DeviceArray<float> out_raw(static_cast<std::size_t>(m) * k_hidden);
        moe::up(dx.get(), m, didx.get(), raw_full.desc, act_raw.get(), ctx.facts, ctx.paths,
                ctx.stream.get(), k_shape_full);
        moe::down(dact_full.get(), m, didx.get(), dwts.get(), raw_full.desc, nullptr, nullptr,
                  out_raw.get(), nullptr, ws_f, ctx.facts, ctx.paths, ctx.stream.get(),
                  k_shape_full);
        ctx.sync();
        ok &= judge((tag + " up: split vs unsplit q8_0").c_str(),
                    compare(a_full, bf16_download(act_raw)), decode_bars);
        ok &= judge((tag + " down: split vs unsplit q8_0").c_str(),
                    compare(o_full, out_raw.download()), decode_bars);

        if (uf == weights::ExpertFormat::q8_0 && df == weights::ExpertFormat::q8_0 &&
            moe::supports_q8_fused_up_down(full.desc, k_shape_full) &&
            moe::supports_q8_fused_up_down(half0.desc, k_shape_half)) {
            DeviceArray<int8_t> dx_i8(static_cast<std::size_t>(m) * k_hidden);
            DeviceArray<float> dx_ds(static_cast<std::size_t>(m) * (k_hidden / 32) * 2);
            moe::quantize_q8(dx.get(), m, k_hidden, dx_i8.get(), dx_ds.get(), ctx.stream.get());
            const auto* x_q8_qs = reinterpret_cast<const int32_t*>(dx_i8.get());
            const float* x_q8_ds = dx_ds.get();

            DeviceArray<moe::MoeRoutePlan> dplan(1);
            const void* plan_ptr = nullptr;
            if (m >= 2) {
                moe::build_route_plan(didx.get(), m, dplan.get(), ctx.stream.get(), k_shape_full);
                plan_ptr = dplan.get();
            }

            std::vector<uint16_t> nan_f(pairs * k_inter_full, 0x7FC0u);
            std::vector<uint16_t> nan_h(pairs * k_inter_half, 0x7FC0u);
            DeviceArray<uint16_t> dnan_f(nan_f), dnan_h(nan_h);
            DeviceArray<uint16_t> du_f(pairs * k_inter_full), du_h0(pairs * k_inter_half);
            DeviceArray<float> df_fused(static_cast<std::size_t>(m) * k_hidden),
                df_fused2(static_cast<std::size_t>(m) * k_hidden),
                df_noplan(static_cast<std::size_t>(m) * k_hidden),
                df_unfused(static_cast<std::size_t>(m) * k_hidden),
                dh0_fused(static_cast<std::size_t>(m) * k_hidden),
                dh0_fused2(static_cast<std::size_t>(m) * k_hidden),
                dh0_noplan(static_cast<std::size_t>(m) * k_hidden),
                dh0_unfused(static_cast<std::size_t>(m) * k_hidden),
                dh1_fused(static_cast<std::size_t>(m) * k_hidden);

            moe::up(dx.get(), m, didx.get(), full.desc, dnan_f.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_full, x_q8_qs, x_q8_ds, ws_f.scratch, plan_ptr);
            moe::down(dnan_f.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr,
                      df_fused.get(), nullptr, ws_f, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_full, true, plan_ptr);

            moe::up(dx.get(), m, didx.get(), full.desc, dnan_f.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_full, x_q8_qs, x_q8_ds, ws_f.scratch, plan_ptr);
            moe::down(dnan_f.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr,
                      df_fused2.get(), nullptr, ws_f, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_full, true, plan_ptr);

            moe::up(dx.get(), m, didx.get(), full.desc, dnan_f.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_full, x_q8_qs, x_q8_ds, ws_f.scratch, nullptr);
            moe::down(dnan_f.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr,
                      df_noplan.get(), nullptr, ws_f, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_full, true, nullptr);

            moe::up(dx.get(), m, didx.get(), full.desc, du_f.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_full, x_q8_qs, x_q8_ds, nullptr, plan_ptr);
            moe::down(du_f.get(), m, didx.get(), dwts.get(), full.desc, nullptr, nullptr,
                      df_unfused.get(), nullptr, ws_f, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_full, false, plan_ptr);

            moe::up(dx.get(), m, didx.get(), half0.desc, dnan_h.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_half, x_q8_qs, x_q8_ds, ws_h.scratch, plan_ptr);
            moe::down(dnan_h.get(), m, didx.get(), dwts.get(), half0.desc, nullptr, nullptr,
                      dh0_fused.get(), nullptr, ws_h, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_half, true, plan_ptr);

            moe::up(dx.get(), m, didx.get(), half0.desc, dnan_h.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_half, x_q8_qs, x_q8_ds, ws_h.scratch, plan_ptr);
            moe::down(dnan_h.get(), m, didx.get(), dwts.get(), half0.desc, nullptr, nullptr,
                      dh0_fused2.get(), nullptr, ws_h, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_half, true, plan_ptr);

            moe::up(dx.get(), m, didx.get(), half0.desc, dnan_h.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_half, x_q8_qs, x_q8_ds, ws_h.scratch, nullptr);
            moe::down(dnan_h.get(), m, didx.get(), dwts.get(), half0.desc, nullptr, nullptr,
                      dh0_noplan.get(), nullptr, ws_h, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_half, true, nullptr);

            moe::up(dx.get(), m, didx.get(), half0.desc, du_h0.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_half, x_q8_qs, x_q8_ds, nullptr, plan_ptr);
            moe::down(du_h0.get(), m, didx.get(), dwts.get(), half0.desc, nullptr, nullptr,
                      dh0_unfused.get(), nullptr, ws_h, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_half, false, plan_ptr);

            moe::up(dx.get(), m, didx.get(), half1.desc, dnan_h.get(), ctx.facts, ctx.paths,
                    ctx.stream.get(), k_shape_half, x_q8_qs, x_q8_ds, ws_h.scratch, plan_ptr);
            moe::down(dnan_h.get(), m, didx.get(), dwts.get(), half1.desc, nullptr, nullptr,
                      dh1_fused.get(), nullptr, ws_h, ctx.facts, ctx.paths, ctx.stream.get(),
                      k_shape_half, true, plan_ptr);
            ctx.sync();

            const auto ff = df_fused.download();
            const auto ff2 = df_fused2.download();
            const auto ff_np = df_noplan.download();
            const auto fu = df_unfused.download();
            const auto h0f = dh0_fused.download();
            const auto h0f2 = dh0_fused2.download();
            const auto h0_np = dh0_noplan.download();
            const auto h0u = dh0_unfused.download();
            const auto h1f = dh1_fused.download();
            std::vector<float> hsum(ff.size());
            for (std::size_t i = 0; i < hsum.size(); ++i) hsum[i] = h0f[i] + h1f[i];
            const Bars fused_bars{1e-4, 5e-4};
            ok &= judge((tag + " fused Q8 i=512 vs unfused").c_str(), compare(ff, fu), fused_bars);
            ok &= judge((tag + " fused Q8 i=256 vs unfused").c_str(), compare(h0f, h0u), fused_bars);
            ok &= judge((tag + " fused Q8 sum(halves) vs i=512").c_str(), compare(hsum, ff),
                        decode_bars);
            const std::size_t det_f = count_bit_diffs(ff, ff2) + count_bit_diffs(ff, ff_np);
            const std::size_t det_h = count_bit_diffs(h0f, h0f2) + count_bit_diffs(h0f, h0_np);
            const bool cnt_ok =
                all_zeros_u32(counters_f.download()) && all_zeros_u32(counters_h.download());
            const bool ok_det = det_f == 0 && det_h == 0 && cnt_ok;
            std::printf("%s %-58s det_i512=%zu det_i256=%zu cnt0=%d\n", ok_det ? "PASS" : "FAIL",
                        (tag + " fused Q8 det/cnt0").c_str(), det_f, det_h, cnt_ok ? 1 : 0);
            ok &= ok_det;
        }
    }

    std::vector<float> ref_down(o_h0.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < k_hidden; ++c) {
            double acc = 0.0;
            for (int k = 0; k < k_topk; ++k) {
                const std::size_t pr = static_cast<std::size_t>(mi) * k_topk + k;
                const int e = idx[pr];
                const float* row = &p.dec2_h[0][(static_cast<std::size_t>(e) * k_hidden + c) * k_inter_half];
                double y = 0.0;
                for (int i = 0; i < k_inter_half; ++i) y += static_cast<double>(row[i]) * act2[pr * k_inter_full + i];
                acc += static_cast<double>(wts[pr]) * y;
            }
            ref_down[static_cast<std::size_t>(mi) * k_hidden + c] = static_cast<float>(acc);
        }
    }
    ok &= judge((tag + " down i=256 (half 0) vs CPU FP64 oracle").c_str(), compare(o_h0, ref_down),
                decode_bars);
    return ok;
}

struct PrefillRun {
    std::vector<float> out;
    std::vector<int32_t> idx;
};

PrefillRun run_prefill(const GpuContext& ctx, const DevExpert& ex, const moe::Shape& shape,
                       const std::vector<float>& logits, const std::vector<float>& bias,
                       const std::vector<float>& x, int tokens, bool q8_path) {
    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(static_cast<std::size_t>(tokens) * k_topk);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_topk), d_counts(k_experts);
    DeviceArray<uint16_t> d_x(to_bf16(x)), d_act(static_cast<std::size_t>(tokens) * k_topk * shape.inter),
        d_down(static_cast<std::size_t>(tokens) * k_topk * shape.hidden),
        d_out(static_cast<std::size_t>(tokens) * shape.hidden);
    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens, shape);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(std::max<std::size_t>(wb.counter_bytes / 4, 64));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens, shape);
    moe::topk(d_logits.get(), d_bias.get(), tokens, d_idx.get(), d_wts.get(), d_counts.get(), ctx.stream.get(), shape);
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    if (q8_path) {
        DeviceArray<int8_t> x_i8(static_cast<std::size_t>(tokens) * shape.hidden),
            a_i8(static_cast<std::size_t>(tokens) * k_topk * shape.inter);
        DeviceArray<float> x_ds(static_cast<std::size_t>(tokens) * (shape.hidden / 32) * 2),
            a_ds(static_cast<std::size_t>(tokens) * k_topk * (shape.inter / 32) * 2);
        moe::quantize_q8(d_x.get(), tokens, shape.hidden, x_i8.get(), x_ds.get(), ctx.stream.get());
        moe::wgemm_gate_up_q8(ex.desc, x_i8.get(), x_ds.get(), tokens, work, d_act.get(), ctx.facts, ctx.stream.get());
        moe::quantize_q8(d_act.get(), tokens * k_topk, shape.inter, a_i8.get(), a_ds.get(), ctx.stream.get());
        moe::wgemm_down_q8(ex.desc, a_i8.get(), a_ds.get(), tokens, work, d_down.get(), ctx.facts, ctx.stream.get());
    } else {
        moe::wgemm_gate_up(ex.desc, d_x.get(), tokens, work, d_act.get(), ctx.facts, ctx.stream.get());
        moe::wgemm_down(ex.desc, d_act.get(), tokens, work, d_down.get(), ctx.facts, ctx.stream.get());
    }
    moe::combine(d_down.get(), d_wts.get(), tokens, d_out.get(), ctx.stream.get(), shape);
    ctx.sync();
    return {bf16_download(d_out), d_idx.download()};
}

std::vector<int32_t> cpu_topk(const std::vector<float>& logits, const std::vector<float>& bias, int tokens) {
    std::vector<int32_t> out;
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> order(k_experts);
        std::iota(order.begin(), order.end(), 0);
        auto score = [&](int e) {
            return 1.0 / (1.0 + std::exp(-static_cast<double>(logits[static_cast<std::size_t>(t) * k_experts + e]))) + bias[e];
        };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score(a) > score(b); });
        std::vector<int> top(order.begin(), order.begin() + k_topk);
        std::sort(top.begin(), top.end());
        out.insert(out.end(), top.begin(), top.end());
    }
    return out;
}

std::vector<int32_t> sorted_rows(std::vector<int32_t> idx) {
    for (std::size_t t = 0; t < idx.size() / k_topk; ++t) std::sort(idx.begin() + t * k_topk, idx.begin() + (t + 1) * k_topk);
    return idx;
}

bool test_prefill(const GpuContext& ctx, Rng& rng, const HalfPair& p, weights::GateUpLayout layout, int tokens,
                  bool q8_path, bool split_q8 = false) {
    const bool split = layout == weights::GateUpLayout::split;
    const DevExpert full(ctx, p.w13_full, p.w2_full, layout, split_q8);
    const DevExpert half0(ctx, p.w13_h[0], p.w2_h[0], layout, split_q8);
    const DevExpert half1(ctx, p.w13_h[1], p.w2_h[1], layout, split_q8);
    const bool lossy = eight_bit(p.w13_full.fmt) || eight_bit(p.w2_full.fmt);
    const std::string tag = fmt_name(p.w13_full.fmt) + "/" + fmt_name(p.w2_full.fmt) +
                            (split_q8 ? " q8split" : "") + (split ? " split" : " interleaved") +
                            " T=" + std::to_string(tokens) + (q8_path ? " q8-act" : " bf16-act");

    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_experts);
    std::vector<float> bias(k_experts, -1e30f);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int e = 0; e < k_alloc; ++e) bias[e] = static_cast<float>(rng.uniform(-0.1, 0.1));
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_hidden, 1.0);

    const PrefillRun rf = run_prefill(ctx, full, k_shape_full, logits, bias, x, tokens, q8_path);
    const PrefillRun r0 = run_prefill(ctx, half0, k_shape_half, logits, bias, x, tokens, q8_path);
    const PrefillRun r1 = run_prefill(ctx, half1, k_shape_half, logits, bias, x, tokens, q8_path);

    std::vector<float> sum(rf.out.size());
    for (std::size_t i = 0; i < sum.size(); ++i) sum[i] = r0.out[i] + r1.out[i];
    const Bars prefill_bars =
        lossy ? Bars{0.03, 0.08} : (q8_path ? Bars{0.01, 0.04} : Bars{0.01, 0.02});
    bool ok = judge((tag + " prefill: sum(halves) vs inter=512").c_str(), compare(sum, rf.out),
                    prefill_bars);
    if (split_q8) {
        const DevExpert raw_full(ctx, p.w13_full, p.w2_full, layout, false);
        const PrefillRun rr = run_prefill(ctx, raw_full, k_shape_full, logits, bias, x, tokens, q8_path);
        ok &= judge((tag + " prefill: split vs unsplit").c_str(), compare(rf.out, rr.out),
                    q8_path ? Bars{1e-5, 1e-4} : Bars{1e-5, 1e-4});
        if (q8_path) {
            const PrefillRun rb =
                run_prefill(ctx, raw_full, k_shape_full, logits, bias, x, tokens, false);
            ok &= judge((tag + " prefill: split q8 vs unsplit bf16 (2-stage)").c_str(),
                        compare(rf.out, rb.out), lossy ? Bars{0.03, 0.08} : Bars{0.015, 0.04});
        }
    }
    const std::vector<int32_t> want = cpu_topk(logits, bias, tokens);
    const bool same = sorted_rows(rf.idx) == want && sorted_rows(r0.idx) == want && sorted_rows(r1.idx) == want;
    std::printf("%s %-58s top-8 identical across full/half0/half1 and CPU: %d tokens\n", same ? "PASS" : "FAIL",
                (tag + " routing").c_str(), tokens);
    return ok && same;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_tp", [] {
        const GpuContext ctx;
        Rng rng(0x7a11c0deULL);
        struct Combo {
            weights::ExpertFormat up;
            weights::ExpertFormat dn;
            bool split_q8;
        };
        const Combo combos[] = {
            {weights::ExpertFormat::bf16, weights::ExpertFormat::bf16, false},
            {weights::ExpertFormat::q8_0, weights::ExpertFormat::q8_0, false},
            {weights::ExpertFormat::q8_0, weights::ExpertFormat::q8_0, true},
            {weights::ExpertFormat::iq4_xs, weights::ExpertFormat::q4_k, false},
            {weights::ExpertFormat::q4_k, weights::ExpertFormat::q8_0, false},
            {weights::ExpertFormat::q4_k, weights::ExpertFormat::q8_0, true},
        };
        bool ok = true;
        for (const Combo& c : combos) {
            for (const auto layout : {weights::GateUpLayout::split, weights::GateUpLayout::interleaved}) {
                const HalfPair p = make_pair(rng, c.up, c.dn, layout);
                if (c.split_q8) {
                    for (const int m : {1, 2, 4, 7, 8}) ok &= test_decode(ctx, rng, p, layout, m, true);
                } else {
                    for (const int m : {1, 2, 4, 8}) ok &= test_decode(ctx, rng, p, layout, m, false);
                }
                for (const int t : {16, 130, 700}) {
                    ok &= test_prefill(ctx, rng, p, layout, t, false, c.split_q8);
                    if (moe::wgemm_q8_supported(c.up, layout, true, ctx.facts, k_shape_half) &&
                        moe::wgemm_q8_supported(c.dn, weights::GateUpLayout::interleaved, false, ctx.facts, k_shape_half)) {
                        ok &= test_prefill(ctx, rng, p, layout, t, true, c.split_q8);
                    }
                }
            }
        }
        SEPPIA_TEST_CHECK(ok);
    });
}
