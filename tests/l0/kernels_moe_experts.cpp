#include "l0_common.h"

#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/moe.h"
#include "models/common/nvfp4_reorder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <vector>
#include "models/inkling2/arch.h"

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;
namespace kq = seppia::kernels;

namespace {

constexpr int k_h = seppia::models::inkling2::k_hidden;
constexpr int k_i = seppia::models::inkling2::k_inter;
constexpr int k_topk = seppia::models::inkling2::k_top_k;
constexpr int k_e_total = seppia::models::inkling2::k_experts;
constexpr int k_e_alloc = 10;

double softcap(double x, double c) noexcept { return std::tanh(x / c) * c; }

double calc_rel_l2(const std::vector<float>& g, const std::vector<double>& r) noexcept {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < g.size(); ++i) {
        const double d = static_cast<double>(g[i]) - r[i];
        num += d * d;
        den += r[i] * r[i];
    }
    return std::sqrt(num / std::max(1e-30, den));
}

double swiglu_vals(double gr, double ur) noexcept {
    return softcap(gr, 4.0) / (1.0 + std::exp(-gr)) * softcap(ur, 25.0);
}

moe::MoeRoutePlan make_cpu_route_plan(const std::vector<int32_t>& idx, int m) {
    moe::MoeRoutePlan p{};
    const int nslots = m * k_topk;
    int nu = 0;
    for (int s = 0; s < nslots; ++s) {
        const int e = idx[static_cast<std::size_t>(s)];
        int found = -1;
        for (int u = 0; u < nu; ++u) {
            if (p.uexp[u] == e) {
                found = u;
                break;
            }
        }
        if (found < 0) {
            found = nu++;
            p.uexp[found] = e;
            p.umask[found] = 0ull;
        }
        p.umask[found] |= (1ull << s);
    }
    p.num_unique = nu;
    for (int u = 0; u < nu; ++u) {
        int nt = 0;
        for (int mi = 0; mi < 8; ++mi) {
            const uint32_t km =
                mi < m ? static_cast<uint32_t>((p.umask[u] >> (8 * mi)) & 0xFFu) : 0u;
            if (km != 0u) {
                int k = 0;
                while (((km >> k) & 1u) == 0u) ++k;
                const int8_t sl = static_cast<int8_t>(mi * k_topk + k);
                p.tok_id[u][nt] = static_cast<int8_t>(mi);
                p.tok_slot[u][nt] = sl;
                p.slot_for_m[u][mi] = sl;
                ++nt;
            } else {
                p.slot_for_m[u][mi] = static_cast<int8_t>(-1);
            }
        }
        p.ntok[u] = static_cast<uint8_t>(nt);
        for (int ti = nt; ti < 8; ++ti) {
            p.tok_id[u][ti] = static_cast<int8_t>(-1);
            p.tok_slot[u][ti] = static_cast<int8_t>(-1);
        }
    }
    return p;
}

bool check_route_plan_equal(const moe::MoeRoutePlan& got, const moe::MoeRoutePlan& ref) noexcept {
    if (got.num_unique != ref.num_unique) return false;
    for (int u = 0; u < ref.num_unique; ++u) {
        if (got.uexp[u] != ref.uexp[u] || got.umask[u] != ref.umask[u] ||
            got.ntok[u] != ref.ntok[u]) {
            return false;
        }
        for (int j = 0; j < 8; ++j) {
            if (got.tok_id[u][j] != ref.tok_id[u][j] ||
                got.tok_slot[u][j] != ref.tok_slot[u][j] ||
                got.slot_for_m[u][j] != ref.slot_for_m[u][j]) {
                return false;
            }
        }
    }
    return true;
}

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

double swiglu_ref(double g, double u) noexcept {
    const double gr = rbf(g);
    const double ur = rbf(u);
    return softcap(gr, 4.0) / (1.0 + std::exp(-gr)) * softcap(ur, 25.0);
}

struct ExpertMatrix {
    int rows = 0;
    int cols = 0;
    weights::ExpertFormat fmt = weights::ExpertFormat::nvfp4;
    std::vector<float> decoded;
    std::optional<DeviceArray<uint8_t>> codes;
    std::optional<DeviceArray<uint8_t>> scales;
    std::optional<DeviceArray<float>> factor;
};

ExpertMatrix make_expert_matrix(Rng& rng, int rows, int cols, weights::ExpertFormat fmt, double sd) {
    ExpertMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    const std::size_t n = static_cast<std::size_t>(k_e_alloc) * rows * cols;
    m.decoded.resize(n);

    if (fmt == weights::ExpertFormat::nvfp4) {
        std::vector<uint8_t> codes(n / 2), scales(n / 16);
        std::vector<float> factor(k_e_total, 0.0f);
        for (uint8_t& c : codes) c = static_cast<uint8_t>(rng.next());
        for (uint8_t& s : scales) s = f32_to_e4m3(static_cast<float>(rng.uniform(16.0, 448.0)));
        for (int e = 0; e < k_e_alloc; ++e) {
            factor[e] = static_cast<float>(rng.uniform(0.5, 1.5) * (sd / 0.03) * 0.002 / 448.0 * 64.0);
        }
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                model::dequant_nvfp4_native_row_f32(
                    &codes[row_idx * (cols / 2)], &scales[row_idx * (cols / 16)], cols,
                    &m.decoded[row_idx * cols], factor[e]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(codes);
        m.scales.emplace(scales);
        m.factor.emplace(factor);
    } else if (fmt == weights::ExpertFormat::mxfp8) {
        std::vector<uint8_t> codes(n), scales(n / 32);
        for (uint8_t& c : codes) {
            c = static_cast<uint8_t>(rng.next());
            if ((c & 0x7Fu) == 0x7Fu) c ^= 1u;
        }
        for (uint8_t& s : scales) s = static_cast<uint8_t>(112 + (rng.next() % 6));
        for (std::size_t i = 0; i < n; ++i) {
            m.decoded[i] = round_bf16_f32(
                fp8_e4m3_to_f32(codes[i]) * std::ldexp(1.0f, static_cast<int>(scales[i / 32]) - 127));
        }
        m.codes.emplace(codes);
        m.scales.emplace(scales);
    } else if (fmt == weights::ExpertFormat::bf16) {
        std::vector<float> vals = randn_bf16(rng, n, sd);
        m.decoded = vals;
        const auto bf = to_bf16(vals);
        std::vector<uint8_t> raw(bf.size() * 2);
        std::memcpy(raw.data(), bf.data(), raw.size());
        m.codes.emplace(raw);
    } else if (fmt == weights::ExpertFormat::q4_k) {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::q4_k, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockQ4_K blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 8.0 * rng.uniform(0.5, 1.5)));
                    blk.dmin = f32_to_f16(static_cast<float>(sd / 12.0 * rng.uniform(0.2, 1.0)));
                    for (uint8_t& sc : blk.scales) sc = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::q4_k, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    } else if (fmt == weights::ExpertFormat::iq4_xs) {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::iq4_xs, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 256; ++b) {
                    kq::BlockIQ4_XS blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 128.0 * rng.uniform(0.5, 1.5)));
                    blk.scales_h = static_cast<uint16_t>(rng.next() & 0xFFFFu);
                    for (uint8_t& sl : blk.scales_l) sl = static_cast<uint8_t>(rng.next() & 0xFFu);
                    for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(rng.next() & 0xFFu);
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::iq4_xs, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    } else {
        const std::size_t row_bytes =
            weights::storage_bytes(weights::Storage::q8_0, static_cast<std::size_t>(cols)).value();
        std::vector<uint8_t> raw(static_cast<std::size_t>(k_e_alloc) * rows * row_bytes);
        for (int e = 0; e < k_e_alloc; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                uint8_t* rp = raw.data() + row_idx * row_bytes;
                for (int b = 0; b < cols / 32; ++b) {
                    kq::BlockQ8_0 blk{};
                    blk.d = f32_to_f16(static_cast<float>(sd / 64.0 * rng.uniform(0.5, 1.5)));
                    for (int j = 0; j < 32; ++j) {
                        blk.qs[j] = static_cast<int8_t>(static_cast<int>(rng.next() % 255) - 127);
                    }
                    std::memcpy(rp + b * sizeof(blk), &blk, sizeof(blk));
                }
                model::dequant_row_f32(weights::Storage::q8_0, rp, cols, &m.decoded[row_idx * cols]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
        m.codes.emplace(raw);
    }
    return m;
}

ExpertMatrix split_q8_0_matrix(const GpuContext& ctx, const ExpertMatrix& raw) {
    ExpertMatrix out;
    out.rows = raw.rows;
    out.cols = raw.cols;
    out.fmt = raw.fmt;
    out.decoded = raw.decoded;
    const std::size_t n_blk =
        static_cast<std::size_t>(k_e_alloc) * raw.rows * static_cast<std::size_t>(raw.cols / 32);
    out.codes.emplace(moe::q8_0_split_qs_bytes(n_blk));
    out.scales.emplace(moe::q8_0_split_ds_bytes(n_blk));
    moe::split_q8_0_experts(raw.codes->get(), n_blk, out.codes->get(), out.scales->get(),
                            ctx.stream.get());
    ctx.sync();
    return out;
}

weights::Expert make_expert_desc(const ExpertMatrix& w13, const ExpertMatrix& w2,
                                 weights::GateUpLayout layout) {
    weights::Expert e{};
    e.w13 = w13.codes->get();
    e.w13_scale = w13.scales ? w13.scales->get() : nullptr;
    e.w13_factor = w13.factor ? w13.factor->get() : nullptr;
    e.w2 = w2.codes->get();
    e.w2_scale = w2.scales ? w2.scales->get() : nullptr;
    e.w2_factor = w2.factor ? w2.factor->get() : nullptr;
    e.w13_format = w13.fmt;
    e.w2_format = w2.fmt;
    e.gate_up = layout;
    return e;
}

std::vector<int32_t> make_routing(Rng& rng, int m) {
    std::vector<int32_t> idx;
    for (int i = 0; i < m; ++i) {
        std::vector<int> p(k_e_alloc);
        std::iota(p.begin(), p.end(), 0);
        for (int k = k_e_alloc - 1; k > 0; --k) {
            std::swap(p[k], p[rng.next() % static_cast<uint64_t>(k + 1)]);
        }
        idx.insert(idx.end(), p.begin(), p.begin() + k_topk);
    }
    return idx;
}

bool test_dequant(const GpuContext& ctx, const ExpertMatrix& w) {
    if (w.fmt != weights::ExpertFormat::nvfp4 && w.fmt != weights::ExpertFormat::mxfp8 &&
        !(w.fmt == weights::ExpertFormat::q8_0 && w.scales.has_value())) {
        return true;
    }
    const std::vector<int32_t> experts = {k_e_alloc - 1, 0, 3};
    DeviceArray<int32_t> de(experts);
    DeviceArray<uint16_t> out(experts.size() * w.rows * w.cols);
    moe::dequant_experts(w.codes->get(), w.scales->get(), w.factor ? w.factor->get() : nullptr,
                         de.get(), static_cast<int>(experts.size()), w.rows, w.cols, w.fmt,
                         out.get(), ctx.stream.get());
    ctx.sync();
    const auto got = bf16_download(out);
    std::size_t bad = 0;
    for (std::size_t s = 0; s < experts.size(); ++s) {
        for (std::size_t i = 0; i < static_cast<std::size_t>(w.rows) * w.cols; ++i) {
            const float want = w.decoded[static_cast<std::size_t>(experts[s]) * w.rows * w.cols + i];
            if (got[s * w.rows * w.cols + i] != want) ++bad;
        }
    }
    std::printf("%s dequant_experts %.*s [%d, %d]: %zu mismatches\n", bad == 0 ? "PASS" : "FAIL",
                static_cast<int>(weights::name_of(w.fmt).size()), weights::name_of(w.fmt).data(),
                w.rows, w.cols, bad);
    return bad == 0;
}

bool test_decode_up_down(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                         const ExpertMatrix& w2, weights::GateUpLayout layout, int m,
                         gpu::MoeDownPath down_path) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * k_h, 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x)), dact(static_cast<std::size_t>(m) * k_topk * k_i);
    DeviceArray<int32_t> didx(idx);

    moe::up(dx.get(), m, didx.get(), ex, dact.get(), ctx.facts, ctx.paths, ctx.stream.get());
    ctx.sync();

    const bool split = (layout == weights::GateUpLayout::split);
    const auto got_act = bf16_download(dact);
    std::vector<double> ref_act(static_cast<std::size_t>(m) * k_topk * k_i), rnd_act(ref_act.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int k = 0; k < k_topk; ++k) {
            const int e = idx[static_cast<std::size_t>(mi) * k_topk + k];
            for (int i = 0; i < k_i; ++i) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (k_i + i) : (2 * i + 1);
                const float* grow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + gr) * k_h];
                const float* urow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + ur) * k_h];
                double g = 0.0, u = 0.0;
                for (int h = 0; h < k_h; ++h) {
                    const double xv = x[static_cast<std::size_t>(mi) * k_h + h];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const std::size_t o = (static_cast<std::size_t>(mi) * k_topk + k) * k_i + i;
                const auto [g0, g1] = bf16_tie_pair(g);
                const auto [u0, u1] = bf16_tie_pair(u);
                const double base = swiglu_ref(g, u);
                double best = base;
                double best_d = std::fabs(static_cast<double>(got_act[o]) - base);
                for (double gv : {g0, g1}) {
                    for (double uv : {u0, u1}) {
                        const double cand = swiglu_vals(gv, uv);
                        const double d = std::fabs(static_cast<double>(got_act[o]) - cand);
                        if (d < best_d) {
                            best_d = d;
                            best = cand;
                        }
                    }
                }
                ref_act[o] = best;
                rnd_act[o] = rbf(base);
            }
        }
    }
    const bool up_8bit =
        w13.fmt == weights::ExpertFormat::q4_k || w13.fmt == weights::ExpertFormat::iq4_xs;
    char what[96];
    std::snprintf(what, sizeof(what), "moe::up %.*s/%s M=%d",
                  static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), split ? "split" : "interleaved", m);
    bool ok = true;
    if (up_8bit) {
        const double l2 = calc_rel_l2(got_act, ref_act);
        const bool pass = std::isfinite(l2) && l2 < 0.02;
        std::printf("%s %s (8bit): rel_l2=%.5f (bar=0.02)\n", pass ? "PASS" : "FAIL", what, l2);
        ok &= pass;
    } else {
        ok &= OracleCheck{what, 1.0 / 64.0, 2e-3, 0.02}(got_act, ref_act, &rnd_act);
    }

    const std::vector<float> act2 = randn_bf16(rng, static_cast<std::size_t>(m) * k_topk * k_i, 0.5);
    std::vector<float> wts(static_cast<std::size_t>(m) * k_topk);
    for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));
    const std::vector<float> cw = randn(rng, static_cast<std::size_t>(k_h) * 4, 0.5);
    const std::vector<float> st0 = randn_bf16(rng, static_cast<std::size_t>(3) * k_h, 0.3);

    DeviceArray<uint16_t> dact2(to_bf16(act2));
    DeviceArray<float> dwts(wts), dcw(cw), dst(st0), dout(static_cast<std::size_t>(m) * k_h),
        dhist(static_cast<std::size_t>(m) * k_h);

    gpu::Paths p = ctx.paths;
    p.moe_down_nvfp4 = down_path;
    p.moe_down_mxfp8 = down_path;
    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, p, 8, 256);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};

    moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, dcw.get(), dst.get(), dout.get(),
              dhist.get(), ws, ctx.facts, p, ctx.stream.get());
    ctx.sync();

    const auto got_hist = dhist.download();
    const auto got_out = dout.download();
    const auto got_st = dst.download();

    std::vector<double> ref_hist(got_hist.size()), rnd_hist(got_hist.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < k_h; ++c) {
            double sum = 0.0;
            double sum_lo = 0.0;
            double sum_hi = 0.0;
            for (int k = 0; k < k_topk; ++k) {
                const int e = idx[static_cast<std::size_t>(mi) * k_topk + k];
                const float* row = &w2.decoded[(static_cast<std::size_t>(e) * k_h + c) * k_i];
                double y = 0.0;
                for (int i = 0; i < k_i; ++i) {
                    y += static_cast<double>(row[i]) * act2[(static_cast<std::size_t>(mi) * k_topk + k) * k_i + i];
                }
                const double w = static_cast<double>(wts[static_cast<std::size_t>(mi) * k_topk + k]);
                const auto [y0, y1] = bf16_tie_pair(y);
                sum += w * rbf(y);
                sum_lo += std::min(w * y0, w * y1);
                sum_hi += std::max(w * y0, w * y1);
            }
            const std::size_t o = static_cast<std::size_t>(mi) * k_h + c;
            ref_hist[o] = std::clamp(static_cast<double>(got_hist[o]), sum_lo, sum_hi);
            rnd_hist[o] = rbf(sum);
        }
    }
    const bool down_8bit =
        w2.fmt == weights::ExpertFormat::q4_k || w2.fmt == weights::ExpertFormat::iq4_xs;
    std::snprintf(what, sizeof(what), "moe::down %.*s M=%d (%s)",
                  static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), m,
                  down_path == gpu::MoeDownPath::split_k ? "split_k" : "persistent");
    if (down_8bit) {
        const double l2 = calc_rel_l2(got_hist, ref_hist);
        const bool pass = std::isfinite(l2) && l2 < 0.02;
        std::printf("%s %s (8bit): rel_l2=%.5f (bar=0.02)\n", pass ? "PASS" : "FAIL", what, l2);
        ok &= pass;
    } else {
        ok &= OracleCheck{what, 1.0 / 64.0, 1e-4, 0.02}(got_hist, ref_hist, &rnd_hist);
    }

    std::vector<double> ref_out(got_out.size()), ref_st(got_st.size());
    for (int c = 0; c < k_h; ++c) {
        std::vector<double> ext(m + 3);
        for (int j = 0; j < 3; ++j) ext[j] = st0[static_cast<std::size_t>(j) * k_h + c];
        for (int mi = 0; mi < m; ++mi) ext[3 + mi] = got_hist[static_cast<std::size_t>(mi) * k_h + c];
        for (int mi = 0; mi < m; ++mi) {
            double a = 0.0;
            for (int j = 0; j < 4; ++j) a += static_cast<double>(cw[static_cast<std::size_t>(c) * 4 + j]) * ext[mi + j];
            ref_out[static_cast<std::size_t>(mi) * k_h + c] = (a + ext[mi + 3]) / std::sqrt(5.0);
        }
        for (int j = 0; j < 3; ++j) ref_st[static_cast<std::size_t>(j) * k_h + c] = ext[m + j];
    }
    double big = 0.0;
    for (float v : got_hist) big = std::max(big, static_cast<double>(std::fabs(v)));
    for (float v : st0) big = std::max(big, static_cast<double>(std::fabs(v)));
    ok &= OracleCheck{"moe::down conv_out", 1e-5, 4e-7 * big + 1e-6, 1.0}(got_out, ref_out);
    ok &= OracleCheck{"moe::down conv_state", 0.0, 0.0, 0.0}(got_st, ref_st);
    return ok;
}

bool test_prefill_moe(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                      const ExpertMatrix& w2, weights::GateUpLayout layout, int tokens) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_e_total);
    std::vector<float> bias(k_e_total);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int e = 0; e < k_e_total; ++e) {
        bias[e] = (e < k_e_alloc) ? static_cast<float>(rng.uniform(-0.1, 0.1)) : -1e30f;
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_h, 1.0);

    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(static_cast<std::size_t>(tokens) * k_topk);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_topk), d_counts(k_e_total);
    DeviceArray<uint16_t> d_x(to_bf16(x)), d_act(static_cast<std::size_t>(tokens) * k_topk * k_i),
        d_down(static_cast<std::size_t>(tokens) * k_topk * k_h),
        d_out(static_cast<std::size_t>(tokens) * k_h);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens);

    moe::topk(d_logits.get(), d_bias.get(), tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get());
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    moe::wgemm_gate_up(ex, d_x.get(), tokens, work, d_act.get(), ctx.facts, ctx.stream.get());
    moe::wgemm_down(ex, d_act.get(), tokens, work, d_down.get(), ctx.facts, ctx.stream.get());
    moe::combine(d_down.get(), d_wts.get(), tokens, d_out.get(), ctx.stream.get());
    ctx.sync();

    const auto idx = d_idx.download();
    const auto wts = d_wts.download();
    bool ok = true;

    for (int t = 0; t < tokens; ++t) {
        std::vector<int> order(k_e_total);
        std::iota(order.begin(), order.end(), 0);
        std::vector<double> s(k_e_total);
        for (int e = 0; e < k_e_total; ++e) {
            s[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[static_cast<std::size_t>(t) * k_e_total + e])));
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a] + bias[a] > s[b] + bias[b]; });
        double sum = 0.0;
        for (int k = 0; k < k_topk; ++k) sum += s[order[k]];
        for (int k = 0; k < k_topk; ++k) {
            if (idx[static_cast<std::size_t>(t) * k_topk + k] != order[k]) ok = false;
            const double ref_w = s[order[k]] / (sum + 1e-20) * 8.0;
            if (std::fabs(wts[static_cast<std::size_t>(t) * k_topk + k] - ref_w) > 1e-5 * ref_w + 1e-7) ok = false;
        }
    }

    int nt = 0;
    CUDA_CHECK(cudaMemcpy(&nt, work.tiles_n, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<moe::TileDesc> tiles(static_cast<std::size_t>(nt));
    if (nt > 0) CUDA_CHECK(cudaMemcpy(tiles.data(), work.tiles, tiles.size() * sizeof(moe::TileDesc), cudaMemcpyDeviceToHost));
    std::vector<int32_t> ptok(static_cast<std::size_t>(tokens) * k_topk), pdst(static_cast<std::size_t>(tokens) * k_topk);
    CUDA_CHECK(cudaMemcpy(ptok.data(), work.pair_token, ptok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    std::vector<int> seen(static_cast<std::size_t>(tokens) * k_topk, 0);
    int covered = 0;
    for (const auto& tl : tiles) {
        covered += tl.pairs;
        if (tl.pairs <= 0 || tl.pairs > work.tile_rows) ok = false;
        for (int r = 0; r < tl.pairs; ++r) {
            const int pp = tl.pair_begin + r;
            const int dst = pdst[pp];
            if (dst / k_topk != ptok[pp] || idx[dst] != tl.expert) ok = false;
            ++seen[dst];
        }
    }
    for (int v : seen) if (v != 1) ok = false;
    if (covered != tokens * k_topk) ok = false;

    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);
    const auto out_g = bf16_download(d_out);

    std::vector<int> pos_of(static_cast<std::size_t>(tokens) * k_topk);
    for (int pp = 0; pp < tokens * k_topk; ++pp) pos_of[pdst[pp]] = pp;

    const bool split = (layout == weights::GateUpLayout::split);
    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d;
    for (int t = 0; t < tokens; t += 17) {
        for (int k = 0; k < k_topk; ++k) {
            const int dst = t * k_topk + k;
            const int e = idx[dst];
            const int pp = pos_of[dst];
            for (int i = 0; i < k_i; i += 19) {
                double g = 0.0, u = 0.0;
                const int gr = split ? i : (2 * i);
                const int ur = split ? (k_i + i) : (2 * i + 1);
                const float* grow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + gr) * k_h];
                const float* urow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + ur) * k_h];
                for (int c = 0; c < k_h; ++c) {
                    const double xv = x[static_cast<std::size_t>(t) * k_h + c];
                    g += static_cast<double>(grow[c]) * xv;
                    u += static_cast<double>(urow[c]) * xv;
                }
                ref_a.push_back(swiglu_ref(g, u));
                got_a.push_back(act_g[static_cast<std::size_t>(pp) * k_i + i]);
            }
            for (int n = 0; n < k_h; n += 31) {
                double acc = 0.0;
                const float* drow = &w2.decoded[(static_cast<std::size_t>(e) * k_h + n) * k_i];
                for (int c = 0; c < k_i; ++c) {
                    acc += static_cast<double>(drow[c]) * act_g[static_cast<std::size_t>(pp) * k_i + c];
                }
                ref_d.push_back(acc);
                got_d.push_back(down_g[static_cast<std::size_t>(dst) * k_h + n]);
            }
        }
    }
    char what[96];
    std::snprintf(what, sizeof(what), "wgemm_gate_up %.*s/%s T=%d",
                  static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), split ? "split" : "interleaved", tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 2e-3, 1.0}(got_a, ref_a);
    std::snprintf(what, sizeof(what), "wgemm_down %.*s T=%d",
                  static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3, 1.0}(got_d, ref_d);

    std::vector<double> ref_comb(static_cast<std::size_t>(tokens) * k_h);
    for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < k_h; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < k_topk; ++k) {
                const float p = down_g[(static_cast<std::size_t>(t) * k_topk + k) * k_h + c] *
                                wts[static_cast<std::size_t>(t) * k_topk + k];
                acc = (k == 0) ? p : (acc + p);
            }
            ref_comb[static_cast<std::size_t>(t) * k_h + c] = rbf(acc);
        }
    }
    ok &= OracleCheck{"moe::combine", 0.0, 0.0, 0.0}(out_g, ref_comb);
    return ok;
}


bool test_prefill_moe_fp8(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                          const ExpertMatrix& w2, int tokens) {
    if (!moe::wgemm_fp8_supported(w13.fmt, weights::GateUpLayout::interleaved, true, ctx.facts) ||
        !moe::wgemm_fp8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, ctx.facts)) {
        return true;
    }
    const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_e_total);
    std::vector<float> bias(k_e_total);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int e = 0; e < k_e_total; ++e) {
        bias[e] = (e < k_e_alloc) ? static_cast<float>(rng.uniform(-0.1, 0.1)) : -1e30f;
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_h, 1.0);

    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(static_cast<std::size_t>(tokens) * k_topk);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_topk), d_counts(k_e_total);
    DeviceArray<uint16_t> d_x(to_bf16(x)), d_act(static_cast<std::size_t>(tokens) * k_topk * k_i),
        d_down(static_cast<std::size_t>(tokens) * k_topk * k_h);
    DeviceArray<uint8_t> d_x_fp8(static_cast<std::size_t>(tokens) * k_h),
        d_act_fp8(static_cast<std::size_t>(tokens) * k_topk * k_i);
    DeviceArray<float> d_x_scales(static_cast<std::size_t>(tokens)),
        d_act_scales(static_cast<std::size_t>(tokens) * k_topk);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens);

    moe::topk(d_logits.get(), d_bias.get(), tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get());
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    moe::quantize_fp8(d_x.get(), tokens, k_h, d_x_fp8.get(), d_x_scales.get(), ctx.stream.get());
    moe::wgemm_gate_up_fp8(ex, d_x_fp8.get(), d_x_scales.get(), tokens, work, d_act.get(),
                           ctx.facts, ctx.stream.get());
    moe::quantize_fp8(d_act.get(), tokens * k_topk, k_i, d_act_fp8.get(), d_act_scales.get(),
                      ctx.stream.get());
    moe::wgemm_down_fp8(ex, d_act_fp8.get(), d_act_scales.get(), tokens, work, d_down.get(),
                        ctx.facts, ctx.stream.get());
    ctx.sync();

    const auto idx = d_idx.download();
    const auto x_fp8 = d_x_fp8.download();
    const auto x_sc = d_x_scales.download();
    const auto act_fp8 = d_act_fp8.download();
    const auto act_sc = d_act_scales.download();
    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);

    std::vector<int32_t> pdst(static_cast<std::size_t>(tokens) * k_topk);
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<int> pos_of(static_cast<std::size_t>(tokens) * k_topk);
    for (int pp = 0; pp < tokens * k_topk; ++pp) pos_of[pdst[pp]] = pp;

    bool ok = true;
    for (int t = 0; t < tokens; t += 17) {
        float amax = 0.0f;
        for (int c = 0; c < k_h; ++c) amax = std::max(amax, std::fabs(x[static_cast<std::size_t>(t) * k_h + c]));
        const float ref_s = amax * (1.0f / 448.0f);
        if (std::fabs(x_sc[t] - ref_s) > 1e-6f * ref_s + 1e-7f) ok = false;
    }

    const auto w13_codes = w13.codes->download();
    const auto w13_scales = w13.scales->download();
    const auto w13_factor = w13.factor ? w13.factor->download() : std::vector<float>{};
    const auto w2_codes = w2.codes->download();
    const auto w2_scales = w2.scales->download();
    const auto w2_factor = w2.factor ? w2.factor->download() : std::vector<float>{};

    constexpr float k_e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto row_exact = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales,
                         const std::vector<float>& factor, weights::ExpertFormat fmt, int rows,
                         int cols, int e, int r, std::vector<double>& out_raw,
                         std::vector<double>& out_fp8) {
        out_raw.resize(static_cast<std::size_t>(cols));
        out_fp8.resize(static_cast<std::size_t>(cols));
        const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
        if (fmt == weights::ExpertFormat::nvfp4) {
            std::vector<float> tmp(static_cast<std::size_t>(cols));
            model::dequant_nvfp4_native_row_f32(&codes[row_idx * (cols / 2)],
                                                &scales[row_idx * (cols / 16)], cols, tmp.data(),
                                                factor[e]);
            for (int c = 0; c < cols; ++c) out_raw[c] = tmp[c];
            const uint8_t* rc = &codes[row_idx * (cols / 2)];
            const uint8_t* rs = &scales[row_idx * (cols / 16)];
            for (int g0 = 0; g0 < cols; g0 += 32) {
                const uint8_t sb_max = std::max(rs[g0 / 16], rs[g0 / 16 + 1]);
                const float smax = fp8_e4m3_to_f32(sb_max);
                const float inv = smax > 0.0f ? (64.0f / smax) : 0.0f;
                const double gscale = static_cast<double>(smax) * (factor[e] / 64.0);
                for (int b = 0; b < 2; ++b) {
                    const float rsc = fp8_e4m3_to_f32(rs[g0 / 16 + b]) * inv;
                    for (int j = 0; j < 16; ++j) {
                        const int c = g0 + b * 16 + j;
                        const uint8_t byte = rc[c / 2];
                        const uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0xFu);
                        const float mag = fp8_e4m3_to_f32(f32_to_e4m3(k_e2m1[nib & 7u] * rsc));
                        out_fp8[c] = ((nib & 8u) ? -mag : mag) * gscale;
                    }
                }
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                const std::size_t i = row_idx * cols + c;
                const double v = static_cast<double>(fp8_e4m3_to_f32(codes[i])) *
                                 std::ldexp(1.0, static_cast<int>(scales[i / 32]) - 127);
                out_raw[c] = v;
                out_fp8[c] = v;
            }
        }
    };

    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d, raw_a, raw_d, grow, urow, drow, grow_f, urow_f, drow_f;
    for (int t = 0; t < tokens; t += 17) {
        const double xs = x_sc[t];
        for (int k = 0; k < k_topk; ++k) {
            const int dst = t * k_topk + k;
            const int e = idx[dst];
            const int pp = pos_of[dst];
            for (int i = 0; i < k_i; i += 19) {
                row_exact(w13_codes, w13_scales, w13_factor, w13.fmt, 2 * k_i, k_h, e, 2 * i, grow, grow_f);
                row_exact(w13_codes, w13_scales, w13_factor, w13.fmt, 2 * k_i, k_h, e, 2 * i + 1, urow, urow_f);
                double g = 0.0, u = 0.0, gf = 0.0, uf = 0.0;
                for (int c = 0; c < k_h; ++c) {
                    const double xv = static_cast<double>(fp8_e4m3_to_f32(x_fp8[static_cast<std::size_t>(t) * k_h + c])) * xs;
                    g += grow[c] * xv;
                    u += urow[c] * xv;
                    gf += grow_f[c] * xv;
                    uf += urow_f[c] * xv;
                }
                raw_a.push_back(swiglu_ref(g, u));
                ref_a.push_back(swiglu_ref(gf, uf));
                got_a.push_back(act_g[static_cast<std::size_t>(pp) * k_i + i]);
            }
            const double as = act_sc[pp];
            for (int n = 0; n < k_h; n += 31) {
                row_exact(w2_codes, w2_scales, w2_factor, w2.fmt, k_h, k_i, e, n, drow, drow_f);
                double acc = 0.0, acc_f = 0.0;
                for (int c = 0; c < k_i; ++c) {
                    const double av = static_cast<double>(fp8_e4m3_to_f32(act_fp8[static_cast<std::size_t>(pp) * k_i + c])) * as;
                    acc += drow[c] * av;
                    acc_f += drow_f[c] * av;
                }
                raw_d.push_back(acc);
                ref_d.push_back(acc_f);
                got_d.push_back(down_g[static_cast<std::size_t>(dst) * k_h + n]);
            }
        }
    }

    auto rms_of = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x0 : v) s += x0 * x0;
        return std::sqrt(s / std::max<std::size_t>(1, v.size()));
    };

    const double rms_a = rms_of(ref_a);
    const double rms_d = rms_of(ref_d);
    char what[96];
    std::snprintf(what, sizeof(what), "wgemm_gate_up_fp8 %.*s T=%d",
                  static_cast<int>(weights::name_of(w13.fmt).size()),
                  weights::name_of(w13.fmt).data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms_a, 1.0}(got_a, ref_a);
    std::snprintf(what, sizeof(what), "wgemm_down_fp8 %.*s T=%d",
                  static_cast<int>(weights::name_of(w2.fmt).size()),
                  weights::name_of(w2.fmt).data(), tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3 + 2e-3 * rms_d, 1.0}(got_d, ref_d);
    const double l2_a = calc_rel_l2(got_a, raw_a);
    const double l2_d = calc_rel_l2(got_d, raw_d);
    const double l2_bar = w13.fmt == weights::ExpertFormat::nvfp4 ? 0.03 : 0.005;
    if (l2_a > l2_bar || l2_d > l2_bar) ok = false;
    std::printf("  FP8 rel_l2 vs exact FP64 dequant(fp8(x))*dequant(w) (%.*s T=%d): up=%.5f down=%.5f\n",
                static_cast<int>(weights::name_of(w13.fmt).size()),
                weights::name_of(w13.fmt).data(), tokens, l2_a, l2_d);
    return ok;
}

bool test_prefill_moe_int8(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                           const ExpertMatrix& w2, int tokens) {
    if (!moe::wgemm_int8_supported(w13.fmt, weights::GateUpLayout::interleaved, true, ctx.facts) ||
        !moe::wgemm_int8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, ctx.facts)) {
        return true;
    }
    const weights::Expert ex = make_expert_desc(w13, w2, weights::GateUpLayout::interleaved);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * k_e_total);
    std::vector<float> bias(k_e_total);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int e = 0; e < k_e_total; ++e) {
        bias[e] = (e < k_e_alloc) ? static_cast<float>(rng.uniform(-0.1, 0.1)) : -1e30f;
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_h, 1.0);

    DeviceArray<float> d_logits(logits), d_bias(bias), d_wts(static_cast<std::size_t>(tokens) * k_topk);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * k_topk), d_counts(k_e_total);
    DeviceArray<uint16_t> d_x(to_bf16(x)), d_act(static_cast<std::size_t>(tokens) * k_topk * k_i),
        d_down(static_cast<std::size_t>(tokens) * k_topk * k_h);
    DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(tokens) * k_h),
        d_act_i8(static_cast<std::size_t>(tokens) * k_topk * k_i);
    DeviceArray<float> d_x_scales(static_cast<std::size_t>(tokens)),
        d_act_scales(static_cast<std::size_t>(tokens) * k_topk);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(wb.counter_bytes / sizeof(uint32_t));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens);

    moe::topk(d_logits.get(), d_bias.get(), tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get());
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    moe::quantize_int8(d_x.get(), tokens, k_h, d_x_i8.get(), d_x_scales.get(), ctx.stream.get());
    moe::wgemm_gate_up_int8(ex, d_x_i8.get(), d_x_scales.get(), tokens, work, d_act.get(),
                            ctx.facts, ctx.stream.get());
    moe::quantize_int8(d_act.get(), tokens * k_topk, k_i, d_act_i8.get(), d_act_scales.get(),
                       ctx.stream.get());
    moe::wgemm_down_int8(ex, d_act_i8.get(), d_act_scales.get(), tokens, work, d_down.get(),
                         ctx.facts, ctx.stream.get());
    ctx.sync();

    const auto idx = d_idx.download();
    const auto x_i8 = d_x_i8.download();
    const auto x_sc = d_x_scales.download();
    const auto act_i8 = d_act_i8.download();
    const auto act_sc = d_act_scales.download();
    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);

    std::vector<int32_t> pdst(static_cast<std::size_t>(tokens) * k_topk);
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<int> pos_of(static_cast<std::size_t>(tokens) * k_topk);
    for (int pp = 0; pp < tokens * k_topk; ++pp) pos_of[pdst[pp]] = pp;

    bool ok = true;
    for (int t = 0; t < tokens; t += 17) {
        float amax = 0.0f;
        for (int c = 0; c < k_h; ++c) amax = std::max(amax, std::fabs(x[static_cast<std::size_t>(t) * k_h + c]));
        const float ref_s = amax * (1.0f / 127.0f);
        if (std::fabs(x_sc[t] - ref_s) > 1e-6f * ref_s + 1e-7f) ok = false;
    }

    const auto w13_codes = w13.codes->download();
    const auto w13_scales = w13.scales->download();
    const auto w13_factor = w13.factor->download();
    const auto w2_codes = w2.codes->download();
    const auto w2_scales = w2.scales->download();
    const auto w2_factor = w2.factor->download();

    constexpr float k_e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto row_exact = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales,
                         const std::vector<float>& factor, int rows, int cols, int e, int r,
                         std::vector<double>& out_raw, std::vector<double>& out_i8) {
        out_raw.resize(static_cast<std::size_t>(cols));
        out_i8.resize(static_cast<std::size_t>(cols));
        const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
        std::vector<float> tmp(static_cast<std::size_t>(cols));
        model::dequant_nvfp4_native_row_f32(&codes[row_idx * (cols / 2)],
                                            &scales[row_idx * (cols / 16)], cols, tmp.data(),
                                            factor[e]);
        for (int c = 0; c < cols; ++c) out_raw[c] = tmp[c];
        const uint8_t* rc = &codes[row_idx * (cols / 2)];
        const uint8_t* rs = &scales[row_idx * (cols / 16)];
        for (int g0 = 0; g0 < cols; g0 += 128) {
            uint8_t sb_max = 0;
            for (int b = 0; b < 8; ++b) sb_max = std::max(sb_max, rs[g0 / 16 + b]);
            const float smax = fp8_e4m3_to_f32(sb_max);
            const float inv = smax > 0.0f ? (20.0f * (1.0f / smax)) : 0.0f;
            const double gscale = static_cast<double>(smax) * (factor[e] / 20.0);
            for (int b = 0; b < 8; ++b) {
                const float rsc = fp8_e4m3_to_f32(rs[g0 / 16 + b]) * inv;
                for (int j = 0; j < 16; ++j) {
                    const int c = g0 + b * 16 + j;
                    const uint8_t byte = rc[c / 2];
                    const uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0xFu);
                    const double mag = static_cast<double>(std::fmaf(k_e2m1[nib & 7u], rsc, 12582912.0f) - 12582912.0f);
                    out_i8[c] = ((nib & 8u) ? -mag : mag) * gscale;
                }
            }
        }
    };

    std::vector<float> got_a, got_d;
    std::vector<double> ref_a, ref_d, raw_a, raw_d, grow, urow, drow, grow_q, urow_q, drow_q;
    for (int t = 0; t < tokens; t += 17) {
        const double xs = x_sc[t];
        for (int k = 0; k < k_topk; ++k) {
            const int dst = t * k_topk + k;
            const int e = idx[dst];
            const int pp = pos_of[dst];
            for (int i = 0; i < k_i; i += 19) {
                row_exact(w13_codes, w13_scales, w13_factor, 2 * k_i, k_h, e, 2 * i, grow, grow_q);
                row_exact(w13_codes, w13_scales, w13_factor, 2 * k_i, k_h, e, 2 * i + 1, urow, urow_q);
                double g = 0.0, u = 0.0, gq = 0.0, uq = 0.0;
                for (int c = 0; c < k_h; ++c) {
                    const double xv = static_cast<double>(x_i8[static_cast<std::size_t>(t) * k_h + c]) * xs;
                    g += grow[c] * xv;
                    u += urow[c] * xv;
                    gq += grow_q[c] * xv;
                    uq += urow_q[c] * xv;
                }
                raw_a.push_back(swiglu_ref(g, u));
                ref_a.push_back(swiglu_ref(gq, uq));
                got_a.push_back(act_g[static_cast<std::size_t>(pp) * k_i + i]);
            }
            const double as = act_sc[pp];
            for (int n = 0; n < k_h; n += 31) {
                row_exact(w2_codes, w2_scales, w2_factor, k_h, k_i, e, n, drow, drow_q);
                double acc = 0.0, acc_q = 0.0;
                for (int c = 0; c < k_i; ++c) {
                    const double av = static_cast<double>(act_i8[static_cast<std::size_t>(pp) * k_i + c]) * as;
                    acc += drow[c] * av;
                    acc_q += drow_q[c] * av;
                }
                raw_d.push_back(acc);
                ref_d.push_back(acc_q);
                got_d.push_back(down_g[static_cast<std::size_t>(dst) * k_h + n]);
            }
        }
    }

    auto rms_of = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x0 : v) s += x0 * x0;
        return std::sqrt(s / std::max<std::size_t>(1, v.size()));
    };

    const double rms_a = rms_of(ref_a);
    const double rms_d = rms_of(ref_d);
    char what[96];
    std::snprintf(what, sizeof(what), "wgemm_gate_up_int8 nvfp4 T=%d", tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 2e-3 + 2e-3 * rms_a, 1.0}(got_a, ref_a);
    std::snprintf(what, sizeof(what), "wgemm_down_int8 nvfp4 T=%d", tokens);
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3 + 2e-3 * rms_d, 1.0}(got_d, ref_d);
    const double l2_a = calc_rel_l2(got_a, raw_a);
    const double l2_d = calc_rel_l2(got_d, raw_d);
    constexpr double k_l2_bar = 0.015;
    if (l2_a > k_l2_bar || l2_d > k_l2_bar) ok = false;
    const double l2_a_ref = calc_rel_l2(got_a, ref_a);
    const double l2_d_ref = calc_rel_l2(got_d, ref_d);
    std::printf("  INT8 rel_l2 (nvfp4 T=%d): vs_raw=(%.5f,%.5f) vs_ref=(%.5f,%.5f) rms=(%.2f,%.2f)\n",
                tokens, l2_a, l2_d, l2_a_ref, l2_d_ref, rms_a, rms_d);
    return ok;
}

bool test_prefill_moe_q8(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                         const ExpertMatrix& w2, weights::GateUpLayout layout, int tokens,
                         const moe::Shape& sh = moe::Shape::from(ModelConfig::qwen4_35b_a3b()),
                         const ExpertMatrix* raw_w13 = nullptr,
                         const ExpertMatrix* raw_w2 = nullptr) {
    if (!moe::wgemm_q8_supported(w13.fmt, layout, true, ctx.facts, sh) ||
        !moe::wgemm_q8_supported(w2.fmt, weights::GateUpLayout::interleaved, false, ctx.facts, sh)) {
        return true;
    }
    const bool split = (layout == weights::GateUpLayout::split);
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    std::vector<float> logits(static_cast<std::size_t>(tokens) * sh.experts);
    for (float& v : logits) v = static_cast<float>(rng.normal() * 2.0);
    for (int t = 0; t < tokens; ++t) {
        for (int e = k_e_alloc; e < sh.experts; ++e) {
            logits[static_cast<std::size_t>(t) * sh.experts + e] = -1e30f;
        }
    }
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * sh.hidden, 1.0);

    DeviceArray<float> d_logits(logits), d_wts(static_cast<std::size_t>(tokens) * sh.top_k);
    DeviceArray<int32_t> d_idx(static_cast<std::size_t>(tokens) * sh.top_k),
        d_counts(sh.experts);
    DeviceArray<uint16_t> d_x(to_bf16(x)),
        d_act(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter),
        d_down(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden);
    DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(tokens) * sh.hidden),
        d_act_i8(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
    DeviceArray<float> d_x_ds(static_cast<std::size_t>(tokens) * (sh.hidden / 32) * 2),
        d_act_ds(static_cast<std::size_t>(tokens) * sh.top_k * (sh.inter / 32) * 2);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens, sh);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens, sh);

    moe::topk(d_logits.get(), nullptr, tokens, d_idx.get(), d_wts.get(), d_counts.get(),
              ctx.stream.get(), sh, true);
    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    moe::quantize_q8(d_x.get(), tokens, sh.hidden, d_x_i8.get(), d_x_ds.get(), ctx.stream.get());
    moe::wgemm_gate_up_q8(ex, d_x_i8.get(), d_x_ds.get(), tokens, work, d_act.get(), ctx.facts,
                          ctx.stream.get());
    moe::quantize_q8(d_act.get(), tokens * sh.top_k, sh.inter, d_act_i8.get(), d_act_ds.get(),
                     ctx.stream.get());
    moe::wgemm_down_q8(ex, d_act_i8.get(), d_act_ds.get(), tokens, work, d_down.get(), ctx.facts,
                       ctx.stream.get());
    ctx.sync();

    const auto idx = d_idx.download();
    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);

    std::vector<int32_t> pdst(static_cast<std::size_t>(tokens) * sh.top_k);
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    std::vector<int> pos_of(static_cast<std::size_t>(tokens) * sh.top_k);
    for (int pp = 0; pp < tokens * sh.top_k; ++pp) pos_of[pdst[pp]] = pp;

    std::vector<double> act_ref, dn_ref, dn_step_ref;
    std::vector<float> act_got, dn_got;
    for (int t = 0; t < tokens; t += std::max(1, tokens / 16)) {
        for (int k = 0; k < sh.top_k; ++k) {
            const int dst = t * sh.top_k + k;
            const int pp = pos_of[dst];
            const int e = idx[dst];
            std::vector<double> act_row(static_cast<std::size_t>(sh.inter));
            for (int i = 0; i < sh.inter; ++i) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (sh.inter + i) : (2 * i + 1);
                const float* grow =
                    &w13.decoded[(static_cast<std::size_t>(e) * 2 * sh.inter + gr) * sh.hidden];
                const float* urow =
                    &w13.decoded[(static_cast<std::size_t>(e) * 2 * sh.inter + ur) * sh.hidden];
                double g = 0.0;
                double u = 0.0;
                for (int h = 0; h < sh.hidden; ++h) {
                    const double xv = x[static_cast<std::size_t>(t) * sh.hidden + h];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const double a = (g / (1.0 + std::exp(-g))) * u;
                act_row[static_cast<std::size_t>(i)] = a;
                act_ref.push_back(a);
                act_got.push_back(act_g[static_cast<std::size_t>(pp) * sh.inter + i]);
            }
            for (int c = 0; c < sh.hidden; c += 16) {
                const float* drow =
                    &w2.decoded[(static_cast<std::size_t>(e) * sh.hidden + c) * sh.inter];
                double y = 0.0;
                double y_step = 0.0;
                for (int i = 0; i < sh.inter; ++i) {
                    y += static_cast<double>(drow[i]) * act_row[static_cast<std::size_t>(i)];
                    y_step += static_cast<double>(drow[i]) *
                              static_cast<double>(act_g[static_cast<std::size_t>(pp) * sh.inter + i]);
                }
                dn_ref.push_back(y);
                dn_step_ref.push_back(y_step);
                dn_got.push_back(down_g[static_cast<std::size_t>(dst) * sh.hidden + c]);
            }
        }
    }

    const double bar_up = (w13.fmt == weights::ExpertFormat::q8_0) ? 0.01 : 0.015;
    const double bar_dn_step = (w2.fmt == weights::ExpertFormat::q8_0) ? 0.01 : 0.015;
    const double l2_a = calc_rel_l2(act_got, act_ref);
    const double l2_d_step = calc_rel_l2(dn_got, dn_step_ref);
    const double l2_d_chain = calc_rel_l2(dn_got, dn_ref);
    bool ok = std::isfinite(l2_a) && std::isfinite(l2_d_step) && std::isfinite(l2_d_chain) &&
              l2_a < bar_up && l2_d_step < bar_dn_step && l2_d_chain < 0.015;
    std::printf(
        "%s Q8 prefill (%.*s%s/%s -> %.*s i=%d T=%d): rel_l2 up=%.5f down=%.5f chain=%.5f\n",
        ok ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w13.fmt).size()),
        weights::name_of(w13.fmt).data(), w13.scales ? "-split" : "",
        split ? "split" : "interleaved", static_cast<int>(weights::name_of(w2.fmt).size()),
        weights::name_of(w2.fmt).data(), sh.inter, tokens, l2_a, l2_d_step, l2_d_chain);

    if (raw_w13 != nullptr && raw_w2 != nullptr) {
        const weights::Expert raw_ex = make_expert_desc(*raw_w13, *raw_w2, layout);
        DeviceArray<uint16_t> d_act_raw(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter),
            d_down_raw(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden),
            d_down_raw_q8(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden);
        moe::wgemm_gate_up(raw_ex, d_x.get(), tokens, work, d_act_raw.get(), ctx.facts,
                           ctx.stream.get());
        moe::wgemm_down(raw_ex, d_act.get(), tokens, work, d_down_raw.get(), ctx.facts,
                        ctx.stream.get());
        moe::wgemm_down_q8(raw_ex, d_act_i8.get(), d_act_ds.get(), tokens, work,
                           d_down_raw_q8.get(), ctx.facts, ctx.stream.get());
        ctx.sync();
        const auto act_r = bf16_download(d_act_raw);
        const auto down_r = bf16_download(d_down_raw);
        const auto down_rq8 = bf16_download(d_down_raw_q8);
        std::vector<double> act_rd(act_r.begin(), act_r.end());
        std::vector<double> dn_rd(down_r.begin(), down_r.end());
        std::vector<double> dn_rq8d(down_rq8.begin(), down_rq8.end());
        const double l2_a_raw = calc_rel_l2(act_g, act_rd);
        const double l2_d_raw = calc_rel_l2(down_g, dn_rd);
        const double l2_d_eq = calc_rel_l2(down_g, dn_rq8d);
        const bool ok_raw = std::isfinite(l2_a_raw) && std::isfinite(l2_d_raw) &&
                            std::isfinite(l2_d_eq) && l2_a_raw < 0.01 && l2_d_raw < 0.01 &&
                            l2_d_eq < 1e-6;
        std::printf(
            "%s Q8 prefill vs unsplit (i=%d T=%d): up=%.5f down=%.5f split_vs_raw_q8=%.6f\n",
            ok_raw ? "PASS" : "FAIL", sh.inter, tokens, l2_a_raw, l2_d_raw, l2_d_eq);
        ok &= ok_raw;
    }
    return ok;
}

std::vector<float> dequant_q8_0_exact(const ExpertMatrix& raw) {
    const auto raw_bytes = raw.codes->download();
    const std::size_t row_bytes =
        weights::storage_bytes(weights::Storage::q8_0, static_cast<std::size_t>(raw.cols)).value();
    std::vector<float> out(static_cast<std::size_t>(k_e_alloc) * raw.rows * raw.cols);
    for (int e = 0; e < k_e_alloc; ++e) {
        for (int r = 0; r < raw.rows; ++r) {
            const std::size_t row_idx = static_cast<std::size_t>(e) * raw.rows + r;
            model::dequant_row_f32(weights::Storage::q8_0, raw_bytes.data() + row_idx * row_bytes,
                                   raw.cols, &out[row_idx * raw.cols]);
        }
    }
    return out;
}

bool test_prefill_wgemm_q8_0_uneven(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13_sp,
                                    const ExpertMatrix& w2_sp, const ExpertMatrix& w13_raw,
                                    const ExpertMatrix& w2_raw,
                                    const std::vector<float>& w13_exact,
                                    const std::vector<float>& w2_exact,
                                    weights::GateUpLayout layout, int tokens,
                                    const moe::Shape& sh) {
    if (!moe::wgemm_q8_supported(w13_sp.fmt, layout, true, ctx.facts, sh) ||
        !moe::wgemm_q8_supported(w2_sp.fmt, weights::GateUpLayout::interleaved, false, ctx.facts,
                                 sh)) {
        return true;
    }
    constexpr int k_uneven[9] = {0, 1, 63, 64, 65, 127, 128, 129, 200};
    constexpr int k_uneven_sum = 0 + 1 + 63 + 64 + 65 + 127 + 128 + 129 + 200;
    const int total_pairs = tokens * sh.top_k;
    SEPPIA_TEST_CHECK(total_pairs >= k_uneven_sum);

    std::vector<int32_t> idx;
    idx.reserve(static_cast<std::size_t>(total_pairs));
    for (int e = 0; e < 9; ++e) {
        idx.insert(idx.end(), static_cast<std::size_t>(k_uneven[e]), e);
    }
    idx.insert(idx.end(), static_cast<std::size_t>(total_pairs - k_uneven_sum), 9);
    for (int i = total_pairs - 1; i > 0; --i) {
        const int j = static_cast<int>(rng.next() % static_cast<uint64_t>(i + 1));
        std::swap(idx[static_cast<std::size_t>(i)], idx[static_cast<std::size_t>(j)]);
    }

    const bool split = (layout == weights::GateUpLayout::split);
    const weights::Expert ex_sp = make_expert_desc(w13_sp, w2_sp, layout);
    const weights::Expert ex_raw = make_expert_desc(w13_raw, w2_raw, layout);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * sh.hidden, 0.15);

    DeviceArray<int32_t> d_idx(idx);
    DeviceArray<uint16_t> d_x(to_bf16(x)),
        d_act(static_cast<std::size_t>(total_pairs) * sh.inter),
        d_down(static_cast<std::size_t>(total_pairs) * sh.hidden),
        d_act_raw(static_cast<std::size_t>(total_pairs) * sh.inter),
        d_down_raw(static_cast<std::size_t>(total_pairs) * sh.hidden);
    DeviceArray<int8_t> d_x_i8(static_cast<std::size_t>(tokens) * sh.hidden),
        d_act_i8(static_cast<std::size_t>(total_pairs) * sh.inter);
    DeviceArray<float> d_x_ds(static_cast<std::size_t>(tokens) * (sh.hidden / 32) * 2),
        d_act_ds(static_cast<std::size_t>(total_pairs) * (sh.inter / 32) * 2);

    const moe::WorkspaceBytes wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens, sh);
    DeviceArray<uint8_t> scratch(wb.scratch_bytes);
    DeviceArray<uint32_t> counters(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
    moe::Workspace ws{scratch.get(), scratch.bytes(), counters.get(), counters.bytes()};
    const moe::RouteWork work = moe::bind_route_work(ws, tokens, sh);

    moe::route(d_idx.get(), tokens, work, ctx.stream.get());
    moe::quantize_q8(d_x.get(), tokens, sh.hidden, d_x_i8.get(), d_x_ds.get(), ctx.stream.get());
    moe::wgemm_gate_up_q8(ex_sp, d_x_i8.get(), d_x_ds.get(), tokens, work, d_act.get(), ctx.facts,
                          ctx.stream.get());
    moe::quantize_q8(d_act.get(), total_pairs, sh.inter, d_act_i8.get(), d_act_ds.get(),
                     ctx.stream.get());
    moe::wgemm_down_q8(ex_sp, d_act_i8.get(), d_act_ds.get(), tokens, work, d_down.get(), ctx.facts,
                       ctx.stream.get());
    moe::wgemm_gate_up_q8(ex_raw, d_x_i8.get(), d_x_ds.get(), tokens, work, d_act_raw.get(),
                          ctx.facts, ctx.stream.get());
    moe::wgemm_down_q8(ex_raw, d_act_i8.get(), d_act_ds.get(), tokens, work, d_down_raw.get(),
                       ctx.facts, ctx.stream.get());
    ctx.sync();

    int nt = 0;
    CUDA_CHECK(cudaMemcpy(&nt, work.tiles_n, sizeof(int32_t), cudaMemcpyDeviceToHost));
    std::vector<moe::TileDesc> tiles(static_cast<std::size_t>(nt));
    if (nt > 0) {
        CUDA_CHECK(cudaMemcpy(tiles.data(), work.tiles, tiles.size() * sizeof(moe::TileDesc),
                              cudaMemcpyDeviceToHost));
    }
    std::vector<int32_t> ptok(static_cast<std::size_t>(total_pairs)),
        pdst(static_cast<std::size_t>(total_pairs));
    CUDA_CHECK(cudaMemcpy(ptok.data(), work.pair_token, ptok.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(pdst.data(), work.pair_dst, pdst.size() * sizeof(int32_t),
                          cudaMemcpyDeviceToHost));

    std::vector<int> exp_begin(static_cast<std::size_t>(sh.experts), -1);
    std::vector<int> exp_count(static_cast<std::size_t>(sh.experts), 0);
    bool ok = true;
    for (const auto& tl : tiles) {
        if (tl.expert < 0 || tl.expert >= sh.experts || tl.pairs <= 0 || tl.pairs > work.tile_rows) {
            ok = false;
            continue;
        }
        const auto ei = static_cast<std::size_t>(tl.expert);
        if (exp_begin[ei] < 0) {
            exp_begin[ei] = tl.pair_begin;
        } else if (tl.pair_begin != exp_begin[ei] + exp_count[ei]) {
            ok = false;
        }
        exp_count[ei] += tl.pairs;
    }
    for (int e = 0; e < 9; ++e) {
        if (exp_count[static_cast<std::size_t>(e)] != k_uneven[e]) ok = false;
    }
    if (exp_count[9] != total_pairs - k_uneven_sum) ok = false;
    for (int e = 10; e < sh.experts; ++e) {
        if (exp_count[static_cast<std::size_t>(e)] != 0) ok = false;
    }

    const auto x_i8 = d_x_i8.download();
    const auto x_ds = d_x_ds.download();
    const auto act_i8 = d_act_i8.download();
    const auto act_ds = d_act_ds.download();
    const auto act_g = bf16_download(d_act);
    const auto down_g = bf16_download(d_down);
    const auto act_raw_g = bf16_download(d_act_raw);
    const auto down_raw_g = bf16_download(d_down_raw);

    auto pair_stats = [](const std::vector<float>& a, const std::vector<float>& b, double& rel_l2,
                         double& max_abs) {
        double num = 0.0;
        double den = 0.0;
        max_abs = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double av = static_cast<double>(a[i]);
            const double bv = static_cast<double>(b[i]);
            const double d = av - bv;
            num += d * d;
            den += bv * bv;
            max_abs = std::max(max_abs, std::fabs(d));
        }
        rel_l2 = std::sqrt(num / std::max(1e-30, den));
    };

    double l2_sp_up = 0.0;
    double max_sp_up = 0.0;
    double l2_sp_dn = 0.0;
    double max_sp_dn = 0.0;
    pair_stats(act_g, act_raw_g, l2_sp_up, max_sp_up);
    pair_stats(down_g, down_raw_g, l2_sp_dn, max_sp_dn);

    const int h_blk = sh.hidden / 32;
    const int i_blk = sh.inter / 32;
    std::vector<double> act_ref;
    std::vector<double> dn_ref;
    std::vector<float> act_got;
    std::vector<float> dn_got;
    double max_abs_up = 0.0;
    double max_abs_dn = 0.0;

    for (int e = 1; e < k_e_alloc; ++e) {
        const int cnt = exp_count[static_cast<std::size_t>(e)];
        if (cnt <= 0) continue;
        const int base_pp = exp_begin[static_cast<std::size_t>(e)];
        const int probes[11] = {0, 1, 62, 63, 64, 65, 126, 127, 128, 199, cnt - 1};
        std::vector<int> locals;
        for (int p : probes) {
            if (p >= 0 && p < cnt &&
                std::find(locals.begin(), locals.end(), p) == locals.end()) {
                locals.push_back(p);
            }
        }
        for (int loc : locals) {
            const int pp = base_pp + loc;
            const int tok = ptok[static_cast<std::size_t>(pp)];
            const int dst = pdst[static_cast<std::size_t>(pp)];
            for (int i = 0; i < sh.inter; i += 5) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (sh.inter + i) : (2 * i + 1);
                const float* grow =
                    &w13_exact[(static_cast<std::size_t>(e) * 2 * sh.inter + gr) * sh.hidden];
                const float* urow =
                    &w13_exact[(static_cast<std::size_t>(e) * 2 * sh.inter + ur) * sh.hidden];
                double g = 0.0;
                double u = 0.0;
                for (int b = 0; b < h_blk; ++b) {
                    const double dx =
                        static_cast<double>(x_ds[(static_cast<std::size_t>(tok) * h_blk + b) * 2]);
                    double gb = 0.0;
                    double ub = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        const int h = b * 32 + j;
                        const double qv =
                            static_cast<double>(x_i8[static_cast<std::size_t>(tok) * sh.hidden + h]);
                        gb += static_cast<double>(grow[h]) * qv;
                        ub += static_cast<double>(urow[h]) * qv;
                    }
                    g += gb * dx;
                    u += ub * dx;
                }
                const double gr_bf = rbf(g);
                const double ur_bf = rbf(u);
                const double ref_v = (gr_bf / (1.0 + std::exp(-gr_bf))) * ur_bf;
                const float got_v = act_g[static_cast<std::size_t>(pp) * sh.inter + i];
                act_ref.push_back(ref_v);
                act_got.push_back(got_v);
                max_abs_up = std::max(max_abs_up, std::fabs(static_cast<double>(got_v) - ref_v));
            }
            for (int c = 0; c < sh.hidden; c += 7) {
                const float* drow =
                    &w2_exact[(static_cast<std::size_t>(e) * sh.hidden + c) * sh.inter];
                double y = 0.0;
                for (int b = 0; b < i_blk; ++b) {
                    const double da = static_cast<double>(
                        act_ds[(static_cast<std::size_t>(pp) * i_blk + b) * 2]);
                    double yb = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        const int i = b * 32 + j;
                        const double qv = static_cast<double>(
                            act_i8[static_cast<std::size_t>(pp) * sh.inter + i]);
                        yb += static_cast<double>(drow[i]) * qv;
                    }
                    y += yb * da;
                }
                const float got_v = down_g[static_cast<std::size_t>(dst) * sh.hidden + c];
                dn_ref.push_back(y);
                dn_got.push_back(got_v);
                max_abs_dn = std::max(max_abs_dn, std::fabs(static_cast<double>(got_v) - y));
            }
        }
    }

    const double l2_up = calc_rel_l2(act_got, act_ref);
    const double l2_dn = calc_rel_l2(dn_got, dn_ref);
    const bool ok_up =
        std::isfinite(l2_up) && std::isfinite(max_abs_up) && l2_up < 5e-3 && max_abs_up < 1e-2;
    const bool ok_dn =
        std::isfinite(l2_dn) && std::isfinite(max_abs_dn) && l2_dn < 5e-3 && max_abs_dn < 1e-2;
    const bool ok_sp = std::isfinite(l2_sp_up) && std::isfinite(l2_sp_dn) && l2_sp_up < 1e-6 &&
                       max_sp_up < 1e-6 && l2_sp_dn < 1e-6 && max_sp_dn < 1e-6;
    ok &= ok_up && ok_dn && ok_sp;
    const int avg_pairs = (tokens * sh.top_k + sh.experts - 1) / sh.experts;
    std::printf(
        "%s wgemm_q8_0 uneven (%s i=%d T=%d avg=%d): up(l2=%.5f max=%.5f) down(l2=%.5f max=%.5f) "
        "sp_vs_raw(up=%.6f dn=%.6f)\n",
        ok ? "PASS" : "FAIL", split ? "split" : "interleaved", sh.inter, tokens, avg_pairs, l2_up,
        max_abs_up, l2_dn, max_abs_dn, l2_sp_up, l2_sp_dn);
    return ok;
}

bool test_qwen4_decode_up_down(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                               const ExpertMatrix& w2, weights::GateUpLayout layout, int m,
                               const moe::Shape& sh = moe::Shape::from(ModelConfig::qwen4_35b_a3b()),
                               const ExpertMatrix* raw_w13 = nullptr,
                               const ExpertMatrix* raw_w2 = nullptr) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * sh.hidden, 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    DeviceArray<uint16_t> dx(to_bf16(x)),
        dact(static_cast<std::size_t>(m) * sh.top_k * sh.inter);
    DeviceArray<int32_t> didx(idx);

    moe::up(dx.get(), m, didx.get(), ex, dact.get(), ctx.facts, ctx.paths, ctx.stream.get(), sh);
    ctx.sync();

    const bool split = (layout == weights::GateUpLayout::split);
    const auto got_act = bf16_download(dact);
    std::vector<double> ref_act(got_act.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int k = 0; k < sh.top_k; ++k) {
            const int e = idx[static_cast<std::size_t>(mi) * sh.top_k + k];
            for (int i = 0; i < sh.inter; ++i) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (sh.inter + i) : (2 * i + 1);
                const float* grow =
                    &w13.decoded[(static_cast<std::size_t>(e) * 2 * sh.inter + gr) * sh.hidden];
                const float* urow =
                    &w13.decoded[(static_cast<std::size_t>(e) * 2 * sh.inter + ur) * sh.hidden];
                double g = 0.0, u = 0.0;
                for (int h = 0; h < sh.hidden; ++h) {
                    const double xv = x[static_cast<std::size_t>(mi) * sh.hidden + h];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                const double gr_bf = rbf(g);
                const double ur_bf = rbf(u);
                const std::size_t o =
                    (static_cast<std::size_t>(mi) * sh.top_k + k) * sh.inter + i;
                ref_act[o] = (gr_bf / (1.0 + std::exp(-gr_bf))) * ur_bf;
            }
        }
    }

    const double bar = (w13.fmt == weights::ExpertFormat::q8_0) ? 0.012 : 0.015;
    const double l2_up = calc_rel_l2(got_act, ref_act);
    bool ok = std::isfinite(l2_up) && l2_up < bar;
    std::printf("%s qwen4 moe::up %.*s%s/%s i=%d M=%d: rel_l2=%.5f (bar=%.3f)\n",
                ok ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w13.fmt).size()),
                weights::name_of(w13.fmt).data(), w13.scales ? "-split" : "",
                split ? "split" : "interleaved", sh.inter, m, l2_up, bar);

    const std::vector<float> act2 =
        randn_bf16(rng, static_cast<std::size_t>(m) * sh.top_k * sh.inter, 0.5);
    std::vector<float> wts(static_cast<std::size_t>(m) * sh.top_k);
    for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));
    DeviceArray<uint16_t> dact2(to_bf16(act2));
    DeviceArray<float> dwts(wts), dout(static_cast<std::size_t>(m) * sh.hidden);

    const auto wb = moe::workspace_bytes(ctx.facts, ctx.paths, m, 0, sh);
    DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
    DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
    moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};
    moe::down(dact2.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout.get(), nullptr,
              mws, ctx.facts, ctx.paths, ctx.stream.get(), sh);
    ctx.sync();

    const auto got_out = dout.download();
    std::vector<double> ref_out(got_out.size());
    for (int mi = 0; mi < m; ++mi) {
        for (int c = 0; c < sh.hidden; ++c) {
            double sum = 0.0;
            for (int k = 0; k < sh.top_k; ++k) {
                const int e = idx[static_cast<std::size_t>(mi) * sh.top_k + k];
                const float* row =
                    &w2.decoded[(static_cast<std::size_t>(e) * sh.hidden + c) * sh.inter];
                double y = 0.0;
                for (int i = 0; i < sh.inter; ++i) {
                    y += static_cast<double>(row[i]) *
                         act2[(static_cast<std::size_t>(mi) * sh.top_k + k) * sh.inter + i];
                }
                sum += static_cast<double>(wts[static_cast<std::size_t>(mi) * sh.top_k + k]) *
                       rbf(y);
            }
            ref_out[static_cast<std::size_t>(mi) * sh.hidden + c] = rbf(sum);
        }
    }

    const double bar_dn = (w2.fmt == weights::ExpertFormat::q8_0) ? 0.01 : 0.015;
    const double l2_dn = calc_rel_l2(got_out, ref_out);
    const bool cnt_zero = all_zeros_u32(dcnt.download());
    const bool ok_dn = std::isfinite(l2_dn) && l2_dn < bar_dn && cnt_zero;
    std::printf("%s qwen4 moe::down %.*s%s i=%d M=%d: rel_l2=%.5f (bar=%.3f) cnt_zero=%d\n",
                ok_dn ? "PASS" : "FAIL", static_cast<int>(weights::name_of(w2.fmt).size()),
                weights::name_of(w2.fmt).data(), w2.scales ? "-split" : "", sh.inter, m, l2_dn,
                bar_dn, cnt_zero ? 1 : 0);
    ok &= ok_dn;

    if (raw_w13 != nullptr && raw_w2 != nullptr) {
        const weights::Expert raw_ex = make_expert_desc(*raw_w13, *raw_w2, layout);
        DeviceArray<uint16_t> dact_raw(static_cast<std::size_t>(m) * sh.top_k * sh.inter);
        DeviceArray<float> dout_raw(static_cast<std::size_t>(m) * sh.hidden);
        moe::up(dx.get(), m, didx.get(), raw_ex, dact_raw.get(), ctx.facts, ctx.paths,
                ctx.stream.get(), sh);
        moe::down(dact2.get(), m, didx.get(), dwts.get(), raw_ex, nullptr, nullptr, dout_raw.get(),
                  nullptr, mws, ctx.facts, ctx.paths, ctx.stream.get(), sh);
        ctx.sync();
        const auto act_r = bf16_download(dact_raw);
        const auto out_r = dout_raw.download();
        std::vector<double> act_rd(act_r.begin(), act_r.end());
        std::vector<double> out_rd(out_r.begin(), out_r.end());
        const double l2_u_raw = calc_rel_l2(got_act, act_rd);
        const double l2_d_raw = calc_rel_l2(got_out, out_rd);
        const bool ok_raw = std::isfinite(l2_u_raw) && std::isfinite(l2_d_raw) &&
                            l2_u_raw < 0.012 && l2_d_raw < 0.01;
        std::printf("%s qwen4 split vs unsplit (i=%d M=%d): up=%.5f down=%.5f (bar=0.012/0.010)\n",
                    ok_raw ? "PASS" : "FAIL", sh.inter, m, l2_u_raw, l2_d_raw);
        ok &= ok_raw;
    }
    return ok;
}

bool test_qwen4_fused_q8_up_down(const GpuContext& ctx, Rng& rng, const ExpertMatrix& w13,
                                 const ExpertMatrix& w2, weights::GateUpLayout layout, int m,
                                 const moe::Shape& sh) {
    const weights::Expert ex = make_expert_desc(w13, w2, layout);
    if (!moe::supports_q8_fused_up_down(ex, sh)) return false;

    const std::size_t pairs = static_cast<std::size_t>(m) * sh.top_k;
    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(m) * sh.hidden, 1.0);
    const std::vector<int32_t> idx = make_routing(rng, m);
    std::vector<float> wts(pairs);
    for (float& v : wts) v = static_cast<float>(rng.uniform(0.2, 2.0));

    DeviceArray<uint16_t> dx(to_bf16(x));
    DeviceArray<int32_t> didx(idx);
    DeviceArray<float> dwts(wts);

    DeviceArray<int8_t> dx_i8(static_cast<std::size_t>(m) * sh.hidden);
    DeviceArray<float> dx_ds(static_cast<std::size_t>(m) * (sh.hidden / 32) * 2);
    moe::quantize_q8(dx.get(), m, sh.hidden, dx_i8.get(), dx_ds.get(), ctx.stream.get());
    const auto* x_q8_qs = reinterpret_cast<const int32_t*>(dx_i8.get());
    const float* x_q8_ds = dx_ds.get();

    const auto wb = moe::workspace_bytes(ctx.facts, ctx.paths, m, 0, sh);
    DeviceArray<uint8_t> dscr_fused(std::max<std::size_t>(wb.scratch_bytes, 256));
    DeviceArray<uint8_t> dscr_unfused(std::max<std::size_t>(wb.scratch_bytes, 256));
    DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
    moe::Workspace ws_fused{dscr_fused.get(), dscr_fused.bytes(), dcnt.get(), dcnt.bytes()};
    moe::Workspace ws_unfused{dscr_unfused.get(), dscr_unfused.bytes(), dcnt.get(), dcnt.bytes()};

    std::vector<uint16_t> nan_act(pairs * sh.inter, 0x7FC0u);
    DeviceArray<uint16_t> dact_sentinel(nan_act);
    DeviceArray<uint16_t> dact_preq(pairs * sh.inter);
    DeviceArray<uint16_t> dact_bf16(pairs * sh.inter);
    DeviceArray<float> dout_fused(static_cast<std::size_t>(m) * sh.hidden);
    DeviceArray<float> dout_preq(static_cast<std::size_t>(m) * sh.hidden);
    DeviceArray<float> dout_bf16(static_cast<std::size_t>(m) * sh.hidden);

    if (m == 1) {
        moe::up(dx.get(), m, didx.get(), ex, dact_sentinel.get(), ctx.facts, ctx.paths,
                ctx.stream.get(), sh, x_q8_qs, x_q8_ds, ws_fused.scratch);
        moe::down(dact_sentinel.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                  dout_fused.get(), nullptr, ws_fused, ctx.facts, ctx.paths, ctx.stream.get(), sh,
                  true);

        moe::up(dx.get(), m, didx.get(), ex, dact_preq.get(), ctx.facts, ctx.paths,
                ctx.stream.get(), sh, x_q8_qs, x_q8_ds, nullptr);
        moe::down(dact_preq.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                  dout_preq.get(), nullptr, ws_unfused, ctx.facts, ctx.paths, ctx.stream.get(), sh,
                  false);

        moe::up(dx.get(), m, didx.get(), ex, dact_bf16.get(), ctx.facts, ctx.paths,
                ctx.stream.get(), sh);
        moe::down(dact_bf16.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
                  dout_bf16.get(), nullptr, ws_unfused, ctx.facts, ctx.paths, ctx.stream.get(), sh,
                  false);
        ctx.sync();

        const auto got_fused = dout_fused.download();
        const auto got_preq = dout_preq.download();
        const auto got_bf16 = dout_bf16.download();
        std::vector<double> ref_preq(got_preq.begin(), got_preq.end());
        std::vector<double> ref_bf16(got_bf16.begin(), got_bf16.end());

        double max_abs_preq = 0.0;
        bool all_finite = true;
        for (std::size_t i = 0; i < got_fused.size(); ++i) {
            if (!std::isfinite(got_fused[i])) all_finite = false;
            max_abs_preq =
                std::max(max_abs_preq, std::fabs(static_cast<double>(got_fused[i]) - ref_preq[i]));
        }
        const double l2_preq = calc_rel_l2(got_fused, ref_preq);
        const double l2_bf16 = calc_rel_l2(got_fused, ref_bf16);
        const bool ok = all_finite && std::isfinite(l2_preq) && std::isfinite(l2_bf16) &&
                        l2_preq < 1e-4 && max_abs_preq < 1e-3 && l2_bf16 < 0.01;
        std::printf(
            "%s qwen4 fused Q8 up->down (%s i=%d M=%d): vs_preq_l2=%.6f max_abs=%.6f vs_bf16_l2=%.5f\n",
            ok ? "PASS" : "FAIL", layout == weights::GateUpLayout::split ? "split" : "interleaved",
            sh.inter, m, l2_preq, max_abs_preq, l2_bf16);
        return ok;
    }

    DeviceArray<moe::MoeRoutePlan> dplan(1);
    moe::build_route_plan(didx.get(), m, dplan.get(), ctx.stream.get(), sh);
    ctx.sync();
    const moe::MoeRoutePlan got_plan = dplan.download()[0];
    const moe::MoeRoutePlan ref_plan = make_cpu_route_plan(idx, m);
    const bool plan_ok = check_route_plan_equal(got_plan, ref_plan);

    DeviceArray<float> dout_fused2(static_cast<std::size_t>(m) * sh.hidden);
    DeviceArray<float> dout_fused_noplan(static_cast<std::size_t>(m) * sh.hidden);

    moe::up(dx.get(), m, didx.get(), ex, dact_sentinel.get(), ctx.facts, ctx.paths,
            ctx.stream.get(), sh, x_q8_qs, x_q8_ds, ws_fused.scratch, dplan.get());
    moe::down(dact_sentinel.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
              dout_fused.get(), nullptr, ws_fused, ctx.facts, ctx.paths, ctx.stream.get(), sh,
              true, dplan.get());

    moe::up(nullptr, m, didx.get(), ex, nullptr, ctx.facts, ctx.paths, ctx.stream.get(), sh,
            x_q8_qs, x_q8_ds, ws_fused.scratch, dplan.get());
    moe::down(nullptr, m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout_fused2.get(), nullptr,
              ws_fused, ctx.facts, ctx.paths, ctx.stream.get(), sh, true, dplan.get());

    moe::up(dx.get(), m, didx.get(), ex, dact_sentinel.get(), ctx.facts, ctx.paths,
            ctx.stream.get(), sh, x_q8_qs, x_q8_ds, ws_fused.scratch, nullptr);
    moe::down(dact_sentinel.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr,
              dout_fused_noplan.get(), nullptr, ws_fused, ctx.facts, ctx.paths, ctx.stream.get(),
              sh, true, nullptr);

    moe::up(dx.get(), m, didx.get(), ex, dact_preq.get(), ctx.facts, ctx.paths, ctx.stream.get(),
            sh, x_q8_qs, x_q8_ds, nullptr, dplan.get());
    moe::down(dact_preq.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout_preq.get(),
              nullptr, ws_unfused, ctx.facts, ctx.paths, ctx.stream.get(), sh, false, dplan.get());

    moe::up(dx.get(), m, didx.get(), ex, dact_bf16.get(), ctx.facts, ctx.paths, ctx.stream.get(),
            sh);
    moe::down(dact_bf16.get(), m, didx.get(), dwts.get(), ex, nullptr, nullptr, dout_bf16.get(),
              nullptr, ws_unfused, ctx.facts, ctx.paths, ctx.stream.get(), sh, false, nullptr);
    ctx.sync();

    const auto got_fused = dout_fused.download();
    const auto got_fused2 = dout_fused2.download();
    const auto got_noplan = dout_fused_noplan.download();
    const auto got_preq = dout_preq.download();
    const auto got_bf16 = dout_bf16.download();
    const bool cnt_zero = all_zeros_u32(dcnt.download());

    const bool split = (layout == weights::GateUpLayout::split);
    std::vector<double> ref_fp64(got_fused.size(), 0.0);
    std::vector<double> act_ref(pairs * sh.inter, 0.0);
    for (int mi = 0; mi < m; ++mi) {
        for (int k = 0; k < sh.top_k; ++k) {
            const std::size_t sl = static_cast<std::size_t>(mi) * sh.top_k + k;
            const int e = idx[sl];
            for (int i = 0; i < sh.inter; ++i) {
                const int gr = split ? i : (2 * i);
                const int ur = split ? (sh.inter + i) : (2 * i + 1);
                const float* grow =
                    &w13.decoded[(static_cast<std::size_t>(e) * 2 * sh.inter + gr) * sh.hidden];
                const float* urow =
                    &w13.decoded[(static_cast<std::size_t>(e) * 2 * sh.inter + ur) * sh.hidden];
                double g = 0.0, u = 0.0;
                for (int h = 0; h < sh.hidden; ++h) {
                    const double xv = x[static_cast<std::size_t>(mi) * sh.hidden + h];
                    g += static_cast<double>(grow[h]) * xv;
                    u += static_cast<double>(urow[h]) * xv;
                }
                act_ref[sl * sh.inter + i] = rbf((g / (1.0 + std::exp(-g))) * u);
            }
        }
        for (int c = 0; c < sh.hidden; ++c) {
            double sum = 0.0;
            for (int k = 0; k < sh.top_k; ++k) {
                const std::size_t sl = static_cast<std::size_t>(mi) * sh.top_k + k;
                const int e = idx[sl];
                const float* row =
                    &w2.decoded[(static_cast<std::size_t>(e) * sh.hidden + c) * sh.inter];
                double y = 0.0;
                for (int i = 0; i < sh.inter; ++i) {
                    y += static_cast<double>(row[i]) * act_ref[sl * sh.inter + i];
                }
                sum += static_cast<double>(wts[sl]) * y;
            }
            ref_fp64[static_cast<std::size_t>(mi) * sh.hidden + c] = rbf(sum);
        }
    }

    std::vector<double> ref_preq(got_preq.begin(), got_preq.end());
    std::vector<double> ref_bf16(got_bf16.begin(), got_bf16.end());

    double max_abs_preq = 0.0;
    bool all_finite = true;
    for (std::size_t i = 0; i < got_fused.size(); ++i) {
        if (!std::isfinite(got_fused[i]) || !std::isfinite(got_preq[i]) ||
            !std::isfinite(got_bf16[i])) {
            all_finite = false;
        }
        max_abs_preq =
            std::max(max_abs_preq, std::fabs(static_cast<double>(got_fused[i]) - ref_preq[i]));
    }
    const std::size_t det_diffs = count_bit_diffs(got_fused, got_fused2);
    const std::size_t noplan_diffs = count_bit_diffs(got_fused, got_noplan);
    const double l2_preq = calc_rel_l2(got_fused, ref_preq);
    const double l2_bf16 = calc_rel_l2(got_fused, ref_bf16);
    const double l2_fp64 = calc_rel_l2(got_fused, ref_fp64);
    const bool ok = plan_ok && cnt_zero && all_finite && det_diffs == 0 && noplan_diffs == 0 &&
                    std::isfinite(l2_preq) && std::isfinite(l2_bf16) && std::isfinite(l2_fp64) &&
                    l2_preq < 1e-4 && max_abs_preq < 1e-3 && l2_bf16 < 0.01 && l2_fp64 < 0.015;
    std::printf(
        "%s qwen4 fused Q8 MMA up->down (%s i=%d M=%d): plan=%d det_diff=%zu noplan_diff=%zu "
        "cnt0=%d vs_preq=%.6f max_abs=%.6f vs_bf16=%.5f vs_fp64=%.5f\n",
        ok ? "PASS" : "FAIL", split ? "split" : "interleaved", sh.inter, m, plan_ok ? 1 : 0,
        det_diffs, noplan_diffs, cnt_zero ? 1 : 0, l2_preq, max_abs_preq, l2_bf16, l2_fp64);
    return ok;
}

std::vector<int32_t> make_routed_idx(int m, int topk, int experts, int target_unique, int base_offset) {
    std::vector<int32_t> pool;
    pool.reserve(static_cast<std::size_t>(target_unique));
    for (int i = 0; i < target_unique; ++i) {
        pool.push_back((base_offset + i) % experts);
    }
    std::vector<int32_t> idx(static_cast<std::size_t>(m) * topk, -1);
    int cur = 0;
    for (int k = 0; k < topk; ++k) {
        for (int t = 0; t < m; ++t) {
            if (cur < target_unique) {
                idx[static_cast<std::size_t>(t) * topk + k] = pool[static_cast<std::size_t>(cur++)];
            } else {
                for (int j = 0; j < target_unique; ++j) {
                    const int cand = pool[static_cast<std::size_t>((j + t * 3) % target_unique)];
                    bool dup = false;
                    for (int kk = 0; kk < k; ++kk) {
                        if (idx[static_cast<std::size_t>(t) * topk + kk] == cand) dup = true;
                    }
                    if (!dup) {
                        idx[static_cast<std::size_t>(t) * topk + k] = cand;
                        break;
                    }
                }
            }
        }
    }
    return idx;
}

template <class Fn>
double bench_stream_avg_us(Stream stream, int warmup, int iters, Fn&& fn, bool use_graph = false) {
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) fn(i);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (use_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < iters; ++i) fn(warmup + i);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    } else {
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < iters; ++i) fn(warmup + i);
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
    }
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
}

void run_moe_bench(const GpuContext& ctx) {
    constexpr std::size_t k_copy_bytes = 256ull * 1024ull * 1024ull;
    constexpr double k_spec_gbps = 1008.0;

    DeviceArray<uint8_t> copy_a(k_copy_bytes);
    DeviceArray<uint8_t> copy_b(k_copy_bytes);
    CUDA_CHECK(cudaMemsetAsync(copy_a.get(), 0x3c, k_copy_bytes, ctx.stream.get()));
    CUDA_CHECK(cudaMemsetAsync(copy_b.get(), 0x3c, k_copy_bytes, ctx.stream.get()));
    const double d2d_us = bench_stream_avg_us(ctx.stream.get(), 20, 30, [&](int) {
        CUDA_CHECK(cudaMemcpyAsync(copy_b.get(), copy_a.get(), k_copy_bytes,
                                   cudaMemcpyDeviceToDevice, ctx.stream.get()));
    });
    const double d2d_gbps = (2.0 * static_cast<double>(k_copy_bytes)) / (d2d_us * 1e3);
    std::printf("HBM D2D peak (256MiB R+W): %.2f us -> %.1f GB/s (%.1f%% of %.0f GB/s spec)\n",
                d2d_us, d2d_gbps, 100.0 * d2d_gbps / k_spec_gbps, k_spec_gbps);
    std::printf("GPU facts: sms=%d sm=%d.%d\n\n", ctx.facts.sms, ctx.facts.cc_major,
                ctx.facts.cc_minor);

    std::printf("%-36s | %8s | %7s | %9s | %7s | %9s\n",
                "Kernel (clean cold-L2 pool)", "Graph us", "40L ms", "GraphGB/s", "%D2D", "Strm GB/s");
    std::printf("-------------------------------------+----------+---------+-----------+---------+----------\n");

    auto report = [&](const char* name, std::size_t uniq_bytes, int n_slots, auto&& fn) {
        const double graph_us = bench_stream_avg_us(ctx.stream.get(), n_slots, n_slots * 4,
                                                    [&](int it) { fn(it % n_slots); }, true);
        const double strm_us = bench_stream_avg_us(ctx.stream.get(), n_slots, n_slots * 4,
                                                   [&](int it) { fn(it % n_slots); }, false);
        const double graph_gbps = static_cast<double>(uniq_bytes) / (graph_us * 1e3);
        const double strm_gbps = static_cast<double>(uniq_bytes) / (strm_us * 1e3);
        std::printf("%-36s | %8.2f | %7.3f | %9.1f | %6.1f%% | %9.1f\n",
                    name, graph_us, graph_us * 40.0 / 1000.0, graph_gbps,
                    100.0 * graph_gbps / d2d_gbps, strm_gbps);
    };

    auto bench_pair = [&](const char* tag, const moe::Shape& sh, weights::ExpertFormat f_up,
                          weights::ExpertFormat f_dn, weights::GateUpLayout layout, int u8,
                          bool split_q8 = false) {
        auto row_bytes = [split_q8](weights::ExpertFormat fmt, int cols) -> std::size_t {
            if (fmt == weights::ExpertFormat::nvfp4) return static_cast<std::size_t>(cols) / 2;
            if (fmt == weights::ExpertFormat::mxfp8) return static_cast<std::size_t>(cols);
            if (fmt == weights::ExpertFormat::iq4_xs) return static_cast<std::size_t>(cols / 256) * 136;
            if (fmt == weights::ExpertFormat::q4_k) return static_cast<std::size_t>(cols / 256) * 144;
            if (fmt == weights::ExpertFormat::q8_0) {
                return split_q8 ? static_cast<std::size_t>(cols)
                                : static_cast<std::size_t>(cols / 32) * 34;
            }
            return static_cast<std::size_t>(cols) * 2;
        };
        auto scale_row_bytes = [split_q8](weights::ExpertFormat fmt, int cols) -> std::size_t {
            if (fmt == weights::ExpertFormat::nvfp4) return static_cast<std::size_t>(cols) / 16;
            if (fmt == weights::ExpertFormat::mxfp8) return static_cast<std::size_t>(cols) / 32;
            if (fmt == weights::ExpertFormat::q8_0 && split_q8) {
                return static_cast<std::size_t>(cols / 32) * sizeof(uint16_t);
            }
            return 0;
        };
        const std::size_t e_up_code = static_cast<std::size_t>(2 * sh.inter) * row_bytes(f_up, sh.hidden);
        const std::size_t e_up_sc = static_cast<std::size_t>(2 * sh.inter) * scale_row_bytes(f_up, sh.hidden);
        const std::size_t e_dn_code = static_cast<std::size_t>(sh.hidden) * row_bytes(f_dn, sh.inter);
        const std::size_t e_dn_sc = static_cast<std::size_t>(sh.hidden) * scale_row_bytes(f_dn, sh.inter);

        const int copies = (static_cast<std::size_t>(sh.experts) * (e_dn_code + e_dn_sc) < 160ull * 1024ull * 1024ull) ? 2 : 1;
        std::vector<DeviceArray<uint8_t>> w13_pool, w2_pool;
        std::vector<std::optional<DeviceArray<uint8_t>>> w13_sc_pool, w2_sc_pool;
        std::vector<std::optional<DeviceArray<float>>> w13_f_pool, w2_f_pool;
        std::vector<weights::Expert> ex_pool;
        w13_pool.reserve(static_cast<std::size_t>(copies));
        w2_pool.reserve(static_cast<std::size_t>(copies));
        w13_sc_pool.resize(static_cast<std::size_t>(copies));
        w2_sc_pool.resize(static_cast<std::size_t>(copies));
        w13_f_pool.resize(static_cast<std::size_t>(copies));
        w2_f_pool.resize(static_cast<std::size_t>(copies));
        for (int c = 0; c < copies; ++c) {
            w13_pool.emplace_back(static_cast<std::size_t>(sh.experts) * e_up_code);
            w2_pool.emplace_back(static_cast<std::size_t>(sh.experts) * e_dn_code);
            CUDA_CHECK(cudaMemsetAsync(w13_pool.back().get(), 0x3c, w13_pool.back().bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(w2_pool.back().get(), 0x3c, w2_pool.back().bytes(), ctx.stream.get()));
            if (e_up_sc > 0) {
                w13_sc_pool[static_cast<std::size_t>(c)].emplace(static_cast<std::size_t>(sh.experts) * e_up_sc);
                CUDA_CHECK(cudaMemsetAsync(w13_sc_pool[static_cast<std::size_t>(c)]->get(), 0x3c,
                                           w13_sc_pool[static_cast<std::size_t>(c)]->bytes(), ctx.stream.get()));
            }
            if (e_dn_sc > 0) {
                w2_sc_pool[static_cast<std::size_t>(c)].emplace(static_cast<std::size_t>(sh.experts) * e_dn_sc);
                CUDA_CHECK(cudaMemsetAsync(w2_sc_pool[static_cast<std::size_t>(c)]->get(), 0x3c,
                                           w2_sc_pool[static_cast<std::size_t>(c)]->bytes(), ctx.stream.get()));
            }
            if (f_up == weights::ExpertFormat::nvfp4) {
                w13_f_pool[static_cast<std::size_t>(c)].emplace(std::vector<float>(static_cast<std::size_t>(sh.experts), 0.01f));
            }
            if (f_dn == weights::ExpertFormat::nvfp4) {
                w2_f_pool[static_cast<std::size_t>(c)].emplace(std::vector<float>(static_cast<std::size_t>(sh.experts), 0.01f));
            }
            weights::Expert ex{};
            ex.w13 = w13_pool.back().get();
            ex.w13_scale = w13_sc_pool[static_cast<std::size_t>(c)] ? w13_sc_pool[static_cast<std::size_t>(c)]->get() : nullptr;
            ex.w13_factor = w13_f_pool[static_cast<std::size_t>(c)] ? w13_f_pool[static_cast<std::size_t>(c)]->get() : nullptr;
            ex.w2 = w2_pool.back().get();
            ex.w2_scale = w2_sc_pool[static_cast<std::size_t>(c)] ? w2_sc_pool[static_cast<std::size_t>(c)]->get() : nullptr;
            ex.w2_factor = w2_f_pool[static_cast<std::size_t>(c)] ? w2_f_pool[static_cast<std::size_t>(c)]->get() : nullptr;
            ex.w13_format = f_up;
            ex.w2_format = f_dn;
            ex.gate_up = layout;
            ex_pool.push_back(ex);
        }

        for (int m : {1, 8}) {
            const int u = m == 1 ? sh.top_k : u8;
            const int sets_per_copy = std::max(1, sh.experts / u);
            const int total_slots = sets_per_copy * copies;
            std::vector<DeviceArray<int32_t>> didx_pool;
            didx_pool.reserve(static_cast<std::size_t>(sets_per_copy));
            for (int s = 0; s < sets_per_copy; ++s) {
                didx_pool.emplace_back(make_routed_idx(m, sh.top_k, sh.experts, u, s * u));
            }
            DeviceArray<uint16_t> dx(static_cast<std::size_t>(m) * sh.hidden);
            DeviceArray<uint16_t> dact(static_cast<std::size_t>(m) * sh.top_k * sh.inter);
            DeviceArray<float> dwts(std::vector<float>(static_cast<std::size_t>(m) * sh.top_k, 0.125f));
            DeviceArray<float> dout(static_cast<std::size_t>(m) * sh.hidden);
            CUDA_CHECK(cudaMemsetAsync(dx.get(), 0x3c, dx.bytes(), ctx.stream.get()));
            CUDA_CHECK(cudaMemsetAsync(dact.get(), 0x3c, dact.bytes(), ctx.stream.get()));

            const auto wb = moe::workspace_bytes(ctx.facts, ctx.paths, m, 0, sh);
            DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
            DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / sizeof(uint32_t), 64));
            moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};

            char label[64];
            std::snprintf(label, sizeof(label), "%s up M=%d (u=%d)", tag, m, u);
            report(label, static_cast<std::size_t>(u) * (e_up_code + e_up_sc), total_slots,
                   [&](int slot) {
                       const int c = slot / sets_per_copy;
                       const int s = slot % sets_per_copy;
                       moe::up(dx.get(), m, didx_pool[static_cast<std::size_t>(s)].get(),
                               ex_pool[static_cast<std::size_t>(c)], dact.get(), ctx.facts,
                               ctx.paths, ctx.stream.get(), sh);
                   });

            std::snprintf(label, sizeof(label), "%s down M=%d (u=%d)", tag, m, u);
            report(label, static_cast<std::size_t>(u) * (e_dn_code + e_dn_sc), total_slots,
                   [&](int slot) {
                       const int c = slot / sets_per_copy;
                       const int s = slot % sets_per_copy;
                       moe::down(dact.get(), m, didx_pool[static_cast<std::size_t>(s)].get(),
                                 dwts.get(), ex_pool[static_cast<std::size_t>(c)], nullptr, nullptr,
                                 dout.get(), nullptr, mws, ctx.facts, ctx.paths, ctx.stream.get(),
                                 sh);
                   });
        }
    };

    constexpr moe::Shape k_q4_512 = moe::Shape::from(ModelConfig::qwen4_35b_a3b());
    constexpr moe::Shape k_q4_256{.hidden = 2048, .inter = 256, .experts = 256, .top_k = 8,
                                  .softcap_act = false};
    bench_pair("Q8_0 generic i=512", k_q4_512, weights::ExpertFormat::q8_0,
               weights::ExpertFormat::q8_0, weights::GateUpLayout::split, 54, false);
    bench_pair("Q8_0 split   i=512", k_q4_512, weights::ExpertFormat::q8_0,
               weights::ExpertFormat::q8_0, weights::GateUpLayout::split, 54, true);
    bench_pair("Q8_0 generic i=256", k_q4_256, weights::ExpertFormat::q8_0,
               weights::ExpertFormat::q8_0, weights::GateUpLayout::split, 54, false);
    bench_pair("Q8_0 split   i=256", k_q4_256, weights::ExpertFormat::q8_0,
               weights::ExpertFormat::q8_0, weights::GateUpLayout::split, 54, true);

    auto bench_prefill_q8 = [&](const char* tag, const moe::Shape& sh, int tokens) {
        const std::size_t e_up_raw = static_cast<std::size_t>(2 * sh.inter) * (sh.hidden / 32) * 34;
        const std::size_t e_dn_raw = static_cast<std::size_t>(sh.hidden) * (sh.inter / 32) * 34;
        const std::size_t e_up_qs = static_cast<std::size_t>(2 * sh.inter) * sh.hidden;
        const std::size_t e_up_ds = static_cast<std::size_t>(2 * sh.inter) * (sh.hidden / 32) * 2;
        const std::size_t e_dn_qs = static_cast<std::size_t>(sh.hidden) * sh.inter;
        const std::size_t e_dn_ds = static_cast<std::size_t>(sh.hidden) * (sh.inter / 32) * 2;
        DeviceArray<uint8_t> w13_raw(static_cast<std::size_t>(sh.experts) * e_up_raw);
        DeviceArray<uint8_t> w2_raw(static_cast<std::size_t>(sh.experts) * e_dn_raw);
        DeviceArray<uint8_t> w13_qs(static_cast<std::size_t>(sh.experts) * e_up_qs);
        DeviceArray<uint8_t> w13_ds(static_cast<std::size_t>(sh.experts) * e_up_ds);
        DeviceArray<uint8_t> w2_qs(static_cast<std::size_t>(sh.experts) * e_dn_qs);
        DeviceArray<uint8_t> w2_ds(static_cast<std::size_t>(sh.experts) * e_dn_ds);
        CUDA_CHECK(cudaMemsetAsync(w13_raw.get(), 0x3c, w13_raw.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w2_raw.get(), 0x3c, w2_raw.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w13_qs.get(), 0x11, w13_qs.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w13_ds.get(), 0x3c, w13_ds.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w2_qs.get(), 0x11, w2_qs.bytes(), ctx.stream.get()));
        CUDA_CHECK(cudaMemsetAsync(w2_ds.get(), 0x3c, w2_ds.bytes(), ctx.stream.get()));

        weights::Expert ex_raw{};
        ex_raw.w13 = w13_raw.get();
        ex_raw.w2 = w2_raw.get();
        ex_raw.w13_format = weights::ExpertFormat::q8_0;
        ex_raw.w2_format = weights::ExpertFormat::q8_0;
        ex_raw.gate_up = weights::GateUpLayout::split;

        weights::Expert ex_sp = ex_raw;
        ex_sp.w13 = w13_qs.get();
        ex_sp.w13_scale = w13_ds.get();
        ex_sp.w2 = w2_qs.get();
        ex_sp.w2_scale = w2_ds.get();

        std::vector<int32_t> idx(static_cast<std::size_t>(tokens) * sh.top_k);
        for (int t = 0; t < tokens; ++t) {
            for (int k = 0; k < sh.top_k; ++k) {
                idx[static_cast<std::size_t>(t) * sh.top_k + k] = (t * sh.top_k + k) % sh.experts;
            }
        }
        DeviceArray<int32_t> d_idx(idx);
        DeviceArray<uint16_t> d_x(static_cast<std::size_t>(tokens) * sh.hidden);
        DeviceArray<uint16_t> d_act(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
        DeviceArray<uint16_t> d_dn(static_cast<std::size_t>(tokens) * sh.top_k * sh.hidden);
        DeviceArray<int8_t> d_xi8(static_cast<std::size_t>(tokens) * sh.hidden);
        DeviceArray<int8_t> d_ai8(static_cast<std::size_t>(tokens) * sh.top_k * sh.inter);
        DeviceArray<float> d_xds(static_cast<std::size_t>(tokens) * (sh.hidden / 32) * 2);
        DeviceArray<float> d_ads(static_cast<std::size_t>(tokens) * sh.top_k * (sh.inter / 32) * 2);
        CUDA_CHECK(cudaMemsetAsync(d_x.get(), 0x3c, d_x.bytes(), ctx.stream.get()));

        const auto wb = moe::workspace_bytes(ctx.facts, ctx.paths, 8, tokens, sh);
        DeviceArray<uint8_t> scr(wb.scratch_bytes);
        DeviceArray<uint32_t> cnt(std::max<std::size_t>(wb.counter_bytes / 4, 64));
        moe::Workspace ws{scr.get(), scr.bytes(), cnt.get(), cnt.bytes()};
        const moe::RouteWork work = moe::bind_route_work(ws, tokens, sh);
        moe::route(d_idx.get(), tokens, work, ctx.stream.get());
        ctx.sync();

        const std::size_t bytes_tot =
            static_cast<std::size_t>(sh.experts) * (e_up_raw + e_dn_raw);
        const double us_gen = bench_stream_avg_us(ctx.stream.get(), 2, 10, [&](int) {
            moe::wgemm_gate_up(ex_raw, d_x.get(), tokens, work, d_act.get(), ctx.facts,
                               ctx.stream.get());
            moe::wgemm_down(ex_raw, d_act.get(), tokens, work, d_dn.get(), ctx.facts,
                            ctx.stream.get());
        });
        const double us_q8 = bench_stream_avg_us(ctx.stream.get(), 2, 10, [&](int) {
            moe::quantize_q8(d_x.get(), tokens, sh.hidden, d_xi8.get(), d_xds.get(),
                             ctx.stream.get());
            moe::wgemm_gate_up_q8(ex_sp, d_xi8.get(), d_xds.get(), tokens, work, d_act.get(),
                                  ctx.facts, ctx.stream.get());
            moe::quantize_q8(d_act.get(), tokens * sh.top_k, sh.inter, d_ai8.get(), d_ads.get(),
                             ctx.stream.get());
            moe::wgemm_down_q8(ex_sp, d_ai8.get(), d_ads.get(), tokens, work, d_dn.get(), ctx.facts,
                               ctx.stream.get());
        });
        char l1[64], l2[64];
        std::snprintf(l1, sizeof(l1), "%s prefill gen BF16 T=%d", tag, tokens);
        std::snprintf(l2, sizeof(l2), "%s prefill split Q8 T=%d", tag, tokens);
        std::printf("%-36s | %8.2f | %7.3f | %9.1f | %6.1f%% | %9s\n", l1, us_gen,
                    us_gen * 40.0 / 1000.0, static_cast<double>(bytes_tot) / (us_gen * 1e3),
                    100.0 * (static_cast<double>(bytes_tot) / (us_gen * 1e3)) / d2d_gbps, "-");
        std::printf("%-36s | %8.2f | %7.3f | %9.1f | %6.1f%% | %9s\n", l2, us_q8,
                    us_q8 * 40.0 / 1000.0, static_cast<double>(bytes_tot) / (us_q8 * 1e3),
                    100.0 * (static_cast<double>(bytes_tot) / (us_q8 * 1e3)) / d2d_gbps, "-");
    };
    bench_prefill_q8("Q8_0 i=512", k_q4_512, 128);
    bench_prefill_q8("Q8_0 i=512", k_q4_512, 512);
    bench_prefill_q8("Q8_0 i=256", k_q4_256, 512);

    bench_pair("Qwen4 IQ4_XS/Q4_K", k_q4_512, weights::ExpertFormat::iq4_xs,
               weights::ExpertFormat::q4_k, weights::GateUpLayout::split, 54);
    bench_pair("Inkling NVFP4", moe::Shape{}, weights::ExpertFormat::nvfp4,
               weights::ExpertFormat::nvfp4, weights::GateUpLayout::interleaved, 35);
    bench_pair("Inkling MXFP8", moe::Shape{}, weights::ExpertFormat::mxfp8,
               weights::ExpertFormat::mxfp8, weights::GateUpLayout::interleaved, 35);
}
}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_moe_experts", [] {
        GpuContext ctx;
        if (const char* env = std::getenv("SEPPIA_MOE_BENCH");
            env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0) {
            run_moe_bench(ctx);
            return;
        }
        Rng rng(1152);
        bool ok = true;

        const ExpertMatrix w13_nv = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w2_nv = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::nvfp4, 0.03);
        const ExpertMatrix w13_mx = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::mxfp8, 0.03);
        const ExpertMatrix w2_mx = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::mxfp8, 0.03);
        const ExpertMatrix w13_bf = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::bf16, 0.03);
        const ExpertMatrix w2_bf = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::bf16, 0.03);
        const ExpertMatrix w13_q4k = make_expert_matrix(rng, 2 * k_i, k_h, weights::ExpertFormat::q4_k, 0.03);
        const ExpertMatrix w2_q80 = make_expert_matrix(rng, k_h, k_i, weights::ExpertFormat::q8_0, 0.03);

        ok &= test_dequant(ctx, w13_nv);
        ok &= test_dequant(ctx, w2_nv);
        ok &= test_dequant(ctx, w13_mx);
        ok &= test_dequant(ctx, w2_mx);

        for (int m : {1, 3, 4, 8}) {
            ok &= test_decode_up_down(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, m,
                                      gpu::MoeDownPath::split_k);
            ok &= test_decode_up_down(ctx, rng, w13_mx, w2_mx, weights::GateUpLayout::interleaved, m,
                                      gpu::MoeDownPath::fused_persistent);
        }
        {
            constexpr moe::Shape k_q4 = moe::Shape::from(ModelConfig::qwen4_35b_a3b());
            const ExpertMatrix q4_w13_iq4xs =
                make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::iq4_xs, 0.03);
            const ExpertMatrix q4_w2_q4k =
                make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q4_k, 0.03);
            const ExpertMatrix q4_w13_q4k =
                make_expert_matrix(rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q4_k, 0.03);
            const ExpertMatrix q4_w2_iq4xs =
                make_expert_matrix(rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::iq4_xs, 0.03);
            for (int m : {1, 8}) {
                ok &= test_qwen4_decode_up_down(ctx, rng, q4_w13_iq4xs, q4_w2_q4k,
                                                weights::GateUpLayout::split, m);
                ok &= test_qwen4_decode_up_down(ctx, rng, q4_w13_q4k, q4_w2_iq4xs,
                                                weights::GateUpLayout::interleaved, m);
            }
        }
        ok &= test_decode_up_down(ctx, rng, w13_bf, w2_bf, weights::GateUpLayout::interleaved, 3,
                                  gpu::MoeDownPath::fused_persistent);
        ok &= test_decode_up_down(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::interleaved, 3,
                                  gpu::MoeDownPath::split_k);
        ok &= test_decode_up_down(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::split, 3,
                                  gpu::MoeDownPath::fused_persistent);

        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 9);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 200);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 600);
        ok &= test_prefill_moe(ctx, rng, w13_mx, w2_mx, weights::GateUpLayout::interleaved, 200);
        ok &= test_prefill_moe(ctx, rng, w13_bf, w2_bf, weights::GateUpLayout::interleaved, 64);
        ok &= test_prefill_moe(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::interleaved, 64);
        ok &= test_prefill_moe(ctx, rng, w13_q4k, w2_q80, weights::GateUpLayout::split, 64);
        ok &= test_prefill_moe(ctx, rng, w13_nv, w2_nv, weights::GateUpLayout::interleaved, 400);
        ok &= test_prefill_moe(ctx, rng, w13_mx, w2_mx, weights::GateUpLayout::interleaved, 400);

        ok &= test_prefill_moe_fp8(ctx, rng, w13_nv, w2_nv, 9);
        ok &= test_prefill_moe_fp8(ctx, rng, w13_nv, w2_nv, 200);
        ok &= test_prefill_moe_fp8(ctx, rng, w13_nv, w2_nv, 600);
        ok &= test_prefill_moe_fp8(ctx, rng, w13_mx, w2_mx, 200);
        ok &= test_prefill_moe_fp8(ctx, rng, w13_mx, w2_mx, 600);

        ok &= test_prefill_moe_int8(ctx, rng, w13_nv, w2_nv, 9);
        ok &= test_prefill_moe_int8(ctx, rng, w13_nv, w2_nv, 200);
        ok &= test_prefill_moe_int8(ctx, rng, w13_nv, w2_nv, 600);

        {
            Rng q8_rng(20261204);
            constexpr moe::Shape k_q4 = moe::Shape::from(ModelConfig::qwen4_35b_a3b());
            const ExpertMatrix q4_w13_iq4xs =
                make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::iq4_xs, 0.03);
            const ExpertMatrix q4_w2_q4k =
                make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q4_k, 0.03);
            const ExpertMatrix q4_w13_q4k =
                make_expert_matrix(q8_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q4_k, 0.03);
            const ExpertMatrix q4_w2_iq4xs =
                make_expert_matrix(q8_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::iq4_xs, 0.03);
            for (int tokens : {9, 200, 600}) {
                ok &= test_prefill_moe_q8(ctx, q8_rng, q4_w13_iq4xs, q4_w2_q4k,
                                          weights::GateUpLayout::split, tokens);
            }
            for (int tokens : {64, 200}) {
                ok &= test_prefill_moe_q8(ctx, q8_rng, q4_w13_q4k, q4_w2_iq4xs,
                                          weights::GateUpLayout::interleaved, tokens);
            }
        }
        {
            Rng q8_sp_rng(20261205);
            constexpr moe::Shape k_q4 = moe::Shape::from(ModelConfig::qwen4_35b_a3b());
            constexpr moe::Shape k_q4_256{.hidden = 2048, .inter = 256, .experts = 256, .top_k = 8,
                                          .softcap_act = false};
            const ExpertMatrix q4_w13_q8_raw = make_expert_matrix(
                q8_sp_rng, 2 * k_q4.inter, k_q4.hidden, weights::ExpertFormat::q8_0, 0.03);
            const ExpertMatrix q4_w2_q8_raw = make_expert_matrix(
                q8_sp_rng, k_q4.hidden, k_q4.inter, weights::ExpertFormat::q8_0, 0.03);
            const ExpertMatrix q4_w13_q8_sp = split_q8_0_matrix(ctx, q4_w13_q8_raw);
            const ExpertMatrix q4_w2_q8_sp = split_q8_0_matrix(ctx, q4_w2_q8_raw);
            ok &= test_dequant(ctx, q4_w13_q8_sp);
            ok &= test_dequant(ctx, q4_w2_q8_sp);
            for (const auto layout :
                 {weights::GateUpLayout::split, weights::GateUpLayout::interleaved}) {
                for (int m : {1, 2, 4, 7, 8}) {
                    ok &= test_qwen4_decode_up_down(ctx, q8_sp_rng, q4_w13_q8_sp, q4_w2_q8_sp,
                                                    layout, m, k_q4, &q4_w13_q8_raw, &q4_w2_q8_raw);
                    ok &= test_qwen4_fused_q8_up_down(ctx, q8_sp_rng, q4_w13_q8_sp, q4_w2_q8_sp,
                                                      layout, m, k_q4);
                }
            }
            const ExpertMatrix q4_w13_q8_256_raw = make_expert_matrix(
                q8_sp_rng, 2 * k_q4_256.inter, k_q4_256.hidden, weights::ExpertFormat::q8_0, 0.03);
            const ExpertMatrix q4_w2_q8_256_raw = make_expert_matrix(
                q8_sp_rng, k_q4_256.hidden, k_q4_256.inter, weights::ExpertFormat::q8_0, 0.03);
            const ExpertMatrix q4_w13_q8_256_sp = split_q8_0_matrix(ctx, q4_w13_q8_256_raw);
            const ExpertMatrix q4_w2_q8_256_sp = split_q8_0_matrix(ctx, q4_w2_q8_256_raw);
            for (const auto layout :
                 {weights::GateUpLayout::split, weights::GateUpLayout::interleaved}) {
                for (int m : {1, 2, 4, 7, 8}) {
                    ok &= test_qwen4_decode_up_down(ctx, q8_sp_rng, q4_w13_q8_256_sp,
                                                    q4_w2_q8_256_sp, layout, m, k_q4_256,
                                                    &q4_w13_q8_256_raw, &q4_w2_q8_256_raw);
                    ok &= test_qwen4_fused_q8_up_down(ctx, q8_sp_rng, q4_w13_q8_256_sp,
                                                      q4_w2_q8_256_sp, layout, m, k_q4_256);
                }
            }
            for (int tokens : {16, 130, 700}) {
                ok &= test_prefill_moe_q8(ctx, q8_sp_rng, q4_w13_q8_sp, q4_w2_q8_sp,
                                          weights::GateUpLayout::split, tokens, k_q4,
                                          &q4_w13_q8_raw, &q4_w2_q8_raw);
                ok &= test_prefill_moe_q8(ctx, q8_sp_rng, q4_w13_q8_sp, q4_w2_q8_sp,
                                          weights::GateUpLayout::interleaved, tokens, k_q4,
                                          &q4_w13_q8_raw, &q4_w2_q8_raw);
                ok &= test_prefill_moe_q8(ctx, q8_sp_rng, q4_w13_q8_256_sp, q4_w2_q8_256_sp,
                                          weights::GateUpLayout::split, tokens, k_q4_256,
                                          &q4_w13_q8_256_raw, &q4_w2_q8_256_raw);
                ok &= test_prefill_moe_q8(ctx, q8_sp_rng, q4_w13_q8_256_sp, q4_w2_q8_256_sp,
                                          weights::GateUpLayout::interleaved, tokens, k_q4_256,
                                          &q4_w13_q8_256_raw, &q4_w2_q8_256_raw);
            }
            {
                const std::vector<float> q4_w13_q8_exact = dequant_q8_0_exact(q4_w13_q8_raw);
                const std::vector<float> q4_w2_q8_exact = dequant_q8_0_exact(q4_w2_q8_raw);
                const std::vector<float> q4_w13_q8_256_exact =
                    dequant_q8_0_exact(q4_w13_q8_256_raw);
                const std::vector<float> q4_w2_q8_256_exact = dequant_q8_0_exact(q4_w2_q8_256_raw);
                for (int tokens : {768, 2048}) {
                    for (const auto layout :
                         {weights::GateUpLayout::split, weights::GateUpLayout::interleaved}) {
                        ok &= test_prefill_wgemm_q8_0_uneven(
                            ctx, q8_sp_rng, q4_w13_q8_sp, q4_w2_q8_sp, q4_w13_q8_raw, q4_w2_q8_raw,
                            q4_w13_q8_exact, q4_w2_q8_exact, layout, tokens, k_q4);
                    }
                }
                for (const auto layout :
                     {weights::GateUpLayout::split, weights::GateUpLayout::interleaved}) {
                    ok &= test_prefill_wgemm_q8_0_uneven(
                        ctx, q8_sp_rng, q4_w13_q8_256_sp, q4_w2_q8_256_sp, q4_w13_q8_256_raw,
                        q4_w2_q8_256_raw, q4_w13_q8_256_exact, q4_w2_q8_256_exact, layout, 2048,
                        k_q4_256);
                }
            }
            {
                const int m = 4;
                const std::vector<float> act =
                    randn_bf16(q8_sp_rng, static_cast<std::size_t>(m) * k_q4.top_k * k_q4.inter, 0.5);
                std::vector<float> wts(static_cast<std::size_t>(m) * k_q4.top_k);
                for (float& v : wts) v = static_cast<float>(q8_sp_rng.uniform(0.2, 1.5));
                const std::vector<int32_t> idx = make_routing(q8_sp_rng, m);
                const std::vector<float> cw = randn(q8_sp_rng, static_cast<std::size_t>(k_q4.hidden) * 4, 0.5);
                const std::vector<float> st0 = randn_bf16(q8_sp_rng, static_cast<std::size_t>(3) * k_q4.hidden, 0.3);
                const std::vector<uint8_t> tree_mask = {0x00u, 0x01u, 0x03u, 0x05u};
                DeviceArray<uint16_t> dact(to_bf16(act));
                DeviceArray<int32_t> didx(idx);
                DeviceArray<float> dwts(wts), dcw(cw), dst_sp(st0), dst_raw(st0),
                    dout_sp(static_cast<std::size_t>(m) * k_q4.hidden),
                    dout_raw(static_cast<std::size_t>(m) * k_q4.hidden),
                    dhist_sp(static_cast<std::size_t>(m) * k_q4.hidden),
                    dhist_raw(static_cast<std::size_t>(m) * k_q4.hidden);
                DeviceArray<uint8_t> dtree(tree_mask);
                const auto wb = moe::workspace_bytes(ctx.facts, ctx.paths, m, 0, k_q4);
                DeviceArray<uint8_t> dscr(std::max<std::size_t>(wb.scratch_bytes, 256));
                DeviceArray<uint32_t> dcnt(std::max<std::size_t>(wb.counter_bytes / 4, 64));
                moe::Workspace mws{dscr.get(), dscr.bytes(), dcnt.get(), dcnt.bytes()};
                const weights::Expert ex_sp =
                    make_expert_desc(q4_w13_q8_sp, q4_w2_q8_sp, weights::GateUpLayout::split);
                const weights::Expert ex_raw =
                    make_expert_desc(q4_w13_q8_raw, q4_w2_q8_raw, weights::GateUpLayout::split);
                moe::down_tree(dact.get(), m, didx.get(), dwts.get(), ex_sp, dcw.get(), dst_sp.get(),
                               dout_sp.get(), dhist_sp.get(), dtree.get(), mws, ctx.facts,
                               ctx.paths, ctx.stream.get(), k_q4);
                moe::down_tree(dact.get(), m, didx.get(), dwts.get(), ex_raw, dcw.get(),
                               dst_raw.get(), dout_raw.get(), dhist_raw.get(), dtree.get(), mws,
                               ctx.facts, ctx.paths, ctx.stream.get(), k_q4);
                ctx.sync();
                const auto out_s = dout_sp.download();
                const auto out_r = dout_raw.download();
                const bool cnt_zero = all_zeros_u32(dcnt.download());
                std::vector<double> out_rd(out_r.begin(), out_r.end());
                const double l2_tree = calc_rel_l2(out_s, out_rd);
                const bool ok_tree = std::isfinite(l2_tree) && l2_tree < 0.01 && cnt_zero;
                std::printf(
                    "%s qwen4 moe::down_tree q8_0-split vs unsplit M=4: rel_l2=%.5f (bar=0.010) "
                    "cnt0=%d\n",
                    ok_tree ? "PASS" : "FAIL", l2_tree, cnt_zero ? 1 : 0);
                ok &= ok_tree;

                const int m_conv = 7;
                const std::vector<float> act_c = randn_bf16(
                    q8_sp_rng, static_cast<std::size_t>(m_conv) * k_q4.top_k * k_q4.inter, 0.5);
                std::vector<float> wts_c(static_cast<std::size_t>(m_conv) * k_q4.top_k);
                for (float& v : wts_c) v = static_cast<float>(q8_sp_rng.uniform(0.2, 1.5));
                const std::vector<int32_t> idx_c = make_routing(q8_sp_rng, m_conv);
                DeviceArray<uint16_t> dact_c(to_bf16(act_c));
                DeviceArray<int32_t> didx_c(idx_c);
                DeviceArray<float> dwts_c(wts_c), dst_c1(st0), dst_c2(st0), dst_cr(st0),
                    dout_c1(static_cast<std::size_t>(m_conv) * k_q4.hidden),
                    dout_c2(static_cast<std::size_t>(m_conv) * k_q4.hidden),
                    dout_cr(static_cast<std::size_t>(m_conv) * k_q4.hidden),
                    dhist_c1(static_cast<std::size_t>(m_conv) * k_q4.hidden),
                    dhist_c2(static_cast<std::size_t>(m_conv) * k_q4.hidden),
                    dhist_cr(static_cast<std::size_t>(m_conv) * k_q4.hidden);
                DeviceArray<moe::MoeRoutePlan> dplan_c(1);
                moe::build_route_plan(didx_c.get(), m_conv, dplan_c.get(), ctx.stream.get(), k_q4);
                const auto wb_c = moe::workspace_bytes(ctx.facts, ctx.paths, m_conv, 0, k_q4);
                DeviceArray<uint8_t> dscr_c(std::max<std::size_t>(wb_c.scratch_bytes, 256));
                DeviceArray<uint32_t> dcnt_c(std::max<std::size_t>(wb_c.counter_bytes / 4, 64));
                moe::Workspace mws_c{dscr_c.get(), dscr_c.bytes(), dcnt_c.get(), dcnt_c.bytes()};
                moe::down(dact_c.get(), m_conv, didx_c.get(), dwts_c.get(), ex_sp, dcw.get(),
                          dst_c1.get(), dout_c1.get(), dhist_c1.get(), mws_c, ctx.facts, ctx.paths,
                          ctx.stream.get(), k_q4, false, dplan_c.get());
                moe::down(dact_c.get(), m_conv, didx_c.get(), dwts_c.get(), ex_sp, dcw.get(),
                          dst_c2.get(), dout_c2.get(), dhist_c2.get(), mws_c, ctx.facts, ctx.paths,
                          ctx.stream.get(), k_q4, false, dplan_c.get());
                moe::down(dact_c.get(), m_conv, didx_c.get(), dwts_c.get(), ex_raw, dcw.get(),
                          dst_cr.get(), dout_cr.get(), dhist_cr.get(), mws_c, ctx.facts, ctx.paths,
                          ctx.stream.get(), k_q4, false, nullptr);
                ctx.sync();
                const auto oc1 = dout_c1.download();
                const auto oc2 = dout_c2.download();
                const auto ocr = dout_cr.download();
                const auto sc1 = dst_c1.download();
                const auto sc2 = dst_c2.download();
                const auto hc1 = dhist_c1.download();
                const auto hc2 = dhist_c2.download();
                const bool cnt_c_zero = all_zeros_u32(dcnt_c.download());
                std::vector<double> ocrd(ocr.begin(), ocr.end());
                const double l2_conv = calc_rel_l2(oc1, ocrd);
                const std::size_t c_diffs = count_bit_diffs(oc1, oc2) + count_bit_diffs(sc1, sc2) +
                                            count_bit_diffs(hc1, hc2);
                const bool ok_conv =
                    std::isfinite(l2_conv) && l2_conv < 0.01 && c_diffs == 0 && cnt_c_zero;
                std::printf(
                    "%s qwen4 moe::down conv q8_0-split M=7: rel_l2=%.5f det_diff=%zu cnt0=%d\n",
                    ok_conv ? "PASS" : "FAIL", l2_conv, c_diffs, cnt_c_zero ? 1 : 0);
                ok &= ok_conv;
            }
        }

        SEPPIA_TEST_CHECK(ok);
    });
}
