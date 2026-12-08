#include "models/common/suffix.h"

#include "core/host/check.h"
#include "core/host/math.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace seppia::draft {
namespace {

constexpr int k_max_ties = 16;

constexpr uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
    uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b185ebca87ull;
    x ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xc2b2ae3d27d4eb4full;
    x ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667b19e3779f9ull;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

SuffixMatch pick_continuation(const int32_t* toks, std::size_t limit_n,
                              const std::array<std::size_t, k_max_ties>& ties, int n_ties,
                              int best_ml, int max_tokens, bool from_corpus) noexcept {
    SuffixMatch out{};
    if (n_ties <= 0 || max_tokens <= 0) return out;
    const int cap = std::min(max_tokens, k_suffix_max_tokens);
    out.match_len = best_ml;
    out.from_corpus = from_corpus;
    out.total_ties = n_ties;

    std::array<std::size_t, k_max_ties> active = ties;
    int n_active = n_ties;
    for (int k = 0; k < cap && n_active > 0; ++k) {
        std::array<int32_t, k_max_ties> vals{};
        std::array<int, k_max_ties> freqs{};
        int uniq = 0;
        for (int i = 0; i < n_active; ++i) {
            const std::size_t at = active[static_cast<std::size_t>(i)] + 1 + static_cast<std::size_t>(k);
            if (at >= limit_n) continue;
            const int32_t tok = toks[at];
            if (tok < 0) continue;
            int found = -1;
            for (int u = 0; u < uniq; ++u) {
                if (vals[static_cast<std::size_t>(u)] == tok) {
                    found = u;
                    break;
                }
            }
            if (found >= 0) {
                ++freqs[static_cast<std::size_t>(found)];
            } else {
                vals[static_cast<std::size_t>(uniq)] = tok;
                freqs[static_cast<std::size_t>(uniq)] = 1;
                ++uniq;
            }
        }
        if (uniq == 0) break;
        int best_u = 0;
        for (int u = 1; u < uniq; ++u) {
            if (freqs[static_cast<std::size_t>(u)] > freqs[static_cast<std::size_t>(best_u)]) {
                best_u = u;
            }
        }
        if (k == 0) out.support = freqs[static_cast<std::size_t>(best_u)];
        const int32_t pick = vals[static_cast<std::size_t>(best_u)];
        out.tokens[k] = pick;
        out.count = k + 1;

        int next_active = 0;
        for (int i = 0; i < n_active; ++i) {
            const std::size_t p = active[static_cast<std::size_t>(i)];
            const std::size_t at = p + 1 + static_cast<std::size_t>(k);
            if (at < limit_n && toks[at] == pick) {
                active[static_cast<std::size_t>(next_active++)] = p;
            }
        }
        n_active = next_active;
    }
    return out;
}

int compare_rev_pos(const int32_t* toks, uint32_t a, uint32_t b, int max_depth) noexcept {
    for (int d = 0; d < max_depth; ++d) {
        const bool a_ok = static_cast<uint32_t>(d) <= a;
        const bool b_ok = static_cast<uint32_t>(d) <= b;
        const int32_t va = a_ok ? toks[a - static_cast<uint32_t>(d)] : -1;
        const int32_t vb = b_ok ? toks[b - static_cast<uint32_t>(d)] : -1;
        if (va != vb) return va < vb ? -1 : 1;
        if (va < 0) return 0;
    }
    return a < b ? -1 : (a > b ? 1 : 0);
}

int compare_rev_query(const int32_t* toks, uint32_t pos, std::span<const int32_t> ctx,
                      int max_depth) noexcept {
    const std::size_t qlen = ctx.size();
    const int lim = std::min<int>(max_depth, static_cast<int>(qlen));
    for (int d = 0; d < lim; ++d) {
        const bool p_ok = static_cast<uint32_t>(d) <= pos;
        const int32_t vp = p_ok ? toks[pos - static_cast<uint32_t>(d)] : -1;
        const int32_t vq = sanitize_token_id(ctx[qlen - 1 - static_cast<std::size_t>(d)]);
        if (vp != vq) return vp < vq ? -1 : 1;
        if (vp < 0) return 0;
    }
    return 0;
}

int rev_match_len(const int32_t* toks, uint32_t pos, std::span<const int32_t> ctx,
                  int max_depth) noexcept {
    const std::size_t qlen = ctx.size();
    const int lim = std::min<int>(max_depth, static_cast<int>(qlen));
    int ml = 0;
    while (ml < lim && static_cast<uint32_t>(ml) <= pos) {
        const int32_t vp = toks[pos - static_cast<uint32_t>(ml)];
        if (vp < 0) break;
        if (vp != sanitize_token_id(ctx[qlen - 1 - static_cast<std::size_t>(ml)])) break;
        ++ml;
    }
    return ml;
}

}

SuffixIndex::SuffixIndex(int cap_tokens)
    : cap_tokens_(std::max(cap_tokens, 64)),
      head_(static_cast<std::size_t>(k_suffix_buckets), -1),
      head_gen_(static_cast<std::size_t>(k_suffix_buckets), 0) {}

void SuffixIndex::load_corpus(const std::filesystem::path& path) {
    auto mf = std::make_shared<os::MappedFile>(path);
    if (mf->size() < sizeof(SuffixCorpusHeader)) {
        throw std::runtime_error(path.string() + ": suffix corpus too small");
    }
    SuffixCorpusHeader hdr{};
    std::memcpy(&hdr, mf->data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "SEPSUF01", 8) != 0) {
        throw std::runtime_error(path.string() + ": invalid suffix corpus magic");
    }
    if (hdr.endian_tag != k_suffix_endian_tag) {
        throw std::runtime_error(path.string() + ": suffix corpus endianness mismatch");
    }
    if (hdr.version != k_suffix_corpus_version) {
        throw std::runtime_error(path.string() + ": unsupported suffix corpus version " +
                                 std::to_string(hdr.version));
    }
    if (hdr.num_entries > hdr.num_tokens || hdr.tokens_offset < sizeof(SuffixCorpusHeader) ||
        hdr.sa_offset < sizeof(SuffixCorpusHeader) ||
        (hdr.tokens_offset % sizeof(int32_t)) != 0 || (hdr.sa_offset % sizeof(uint32_t)) != 0 ||
        hdr.max_depth < 3 || hdr.max_depth > static_cast<uint32_t>(k_suffix_max_match) ||
        hdr.num_tokens > (std::size_t{1} << 31)) {
        throw std::runtime_error(path.string() + ": corrupt suffix corpus header");
    }
    const uint64_t tok_bytes = hdr.num_tokens * sizeof(int32_t);
    const uint64_t sa_bytes = hdr.num_entries * sizeof(uint32_t);
    if (hdr.tokens_offset > mf->size() || tok_bytes > mf->size() - hdr.tokens_offset ||
        hdr.sa_offset > mf->size() || sa_bytes > mf->size() - hdr.sa_offset) {
        throw std::runtime_error(path.string() + ": truncated suffix corpus payload");
    }
    const uint64_t tokens_end = hdr.tokens_offset + tok_bytes;
    const uint64_t sa_end = hdr.sa_offset + sa_bytes;
    if (!(tokens_end <= hdr.sa_offset || sa_end <= hdr.tokens_offset)) {
        throw std::runtime_error(path.string() + ": overlapping suffix corpus payload");
    }
    const auto* toks = reinterpret_cast<const int32_t*>(mf->data() + hdr.tokens_offset);
    const auto* sa = reinterpret_cast<const uint32_t*>(mf->data() + hdr.sa_offset);
    if (hdr.num_entries > 0 &&
        (sa[0] >= hdr.num_tokens || sa[hdr.num_entries - 1] >= hdr.num_tokens)) {
        throw std::runtime_error(path.string() + ": corrupt suffix corpus SA bounds");
    }

    corpus_file_ = std::move(mf);
    corpus_tokens_ = toks;
    corpus_sa_ = sa;
    corpus_tokens_n_ = hdr.num_tokens;
    corpus_entries_ = hdr.num_entries;
    uint64_t fp = math::fnv1a64("seppia.draft.suffix.corpus.v1");
    fp = math::hash_combine(fp, hdr.num_tokens);
    fp = math::hash_combine(fp, hdr.num_entries);
    fp = math::hash_combine(fp, static_cast<uint64_t>(corpus_file_->size()));
    corpus_fp_ = fp;
}

void SuffixIndex::bump_gen() noexcept {
    ++gen_;
    if (gen_ == 0) {
        std::fill(head_gen_.begin(), head_gen_.end(), 0u);
        gen_ = 1;
    }
}

void SuffixIndex::reset() noexcept {
    hist_.clear();
    prev_.clear();
    origin_pos_ = 0;
    bump_gen();
}

void SuffixIndex::index_pos(int idx) noexcept {
    if (idx < 2) return;
    const uint32_t h =
        hash3(hist_[static_cast<std::size_t>(idx - 2)], hist_[static_cast<std::size_t>(idx - 1)],
              hist_[static_cast<std::size_t>(idx)]) &
        static_cast<uint32_t>(k_suffix_buckets - 1);
    prev_[static_cast<std::size_t>(idx)] = (head_gen_[h] == gen_) ? head_[h] : -1;
    head_[h] = idx;
    head_gen_[h] = gen_;
}

void SuffixIndex::rebuild_index() noexcept {
    bump_gen();
    prev_.assign(hist_.size(), -1);
    const int n = static_cast<int>(hist_.size());
    for (int i = 2; i < n; ++i) index_pos(i);
}

void SuffixIndex::append(int start_pos, std::span<const int32_t> tokens) {
    if (tokens.empty()) return;
    SEPPIA_CHECK(start_pos >= 0, "draft::suffix::append: negative start_pos");

    if (hist_.empty()) {
        origin_pos_ = start_pos;
    }
    const int rel = start_pos - origin_pos_;
    if (rel < 0 || rel > static_cast<int>(hist_.size())) {
        hist_.clear();
        prev_.clear();
        origin_pos_ = start_pos;
        bump_gen();
    } else if (rel < static_cast<int>(hist_.size())) {
        hist_.resize(static_cast<std::size_t>(rel));
        rebuild_index();
    }

    const std::size_t old_n = hist_.size();
    hist_.reserve(old_n + tokens.size());
    prev_.reserve(old_n + tokens.size());
    for (int32_t id : tokens) {
        const int idx = static_cast<int>(hist_.size());
        hist_.push_back(sanitize_token_id(id));
        prev_.push_back(-1);
        index_pos(idx);
    }

    if (static_cast<int>(hist_.size()) > cap_tokens_) {
        const int keep = cap_tokens_ / 2;
        const int drop = static_cast<int>(hist_.size()) - keep;
        hist_.erase(hist_.begin(), hist_.begin() + drop);
        origin_pos_ += drop;
        rebuild_index();
    }
}

void SuffixIndex::save_checkpoint() {
    ckpt_hist_ = hist_;
    ckpt_origin_pos_ = origin_pos_;
}

void SuffixIndex::restore_checkpoint() {
    hist_ = ckpt_hist_;
    origin_pos_ = ckpt_origin_pos_;
    rebuild_index();
}

SuffixMatch SuffixIndex::lookup_tier1(std::span<const int32_t> ctx, int max_tokens) const noexcept {
    SuffixMatch empty{};
    if (ctx.size() < 3 || hist_.size() < 4) return empty;

    const std::size_t qlen = ctx.size();
    const int32_t t0 = sanitize_token_id(ctx[qlen - 1]);
    const int32_t t1 = sanitize_token_id(ctx[qlen - 2]);
    const int32_t t2 = sanitize_token_id(ctx[qlen - 3]);
    const uint32_t h = hash3(t2, t1, t0) & static_cast<uint32_t>(k_suffix_buckets - 1);
    if (head_gen_[h] != gen_) return empty;

    const int max_p = static_cast<int>(hist_.size()) - 2;
    if (max_p < 2) return empty;

    std::array<std::size_t, k_max_ties> ties{};
    int n_ties = 0;
    int best_ml = 0;
    int probed = 0;

    for (int p = head_[h]; p >= 2 && probed < k_suffix_max_probe;
         p = prev_[static_cast<std::size_t>(p)], ++probed) {
        if (p > max_p) continue;
        if (hist_[static_cast<std::size_t>(p)] != t0 ||
            hist_[static_cast<std::size_t>(p - 1)] != t1 ||
            hist_[static_cast<std::size_t>(p - 2)] != t2) {
            continue;
        }
        const int max_back = std::min({k_suffix_max_match, p + 1, static_cast<int>(qlen)});
        int ml = 3;
        while (ml < max_back &&
               hist_[static_cast<std::size_t>(p - ml)] ==
                   sanitize_token_id(ctx[qlen - 1 - static_cast<std::size_t>(ml)])) {
            ++ml;
        }
        if (ml > best_ml) {
            best_ml = ml;
            ties[0] = static_cast<std::size_t>(p);
            n_ties = 1;
        } else if (ml == best_ml && n_ties < k_max_ties) {
            ties[static_cast<std::size_t>(n_ties++)] = static_cast<std::size_t>(p);
        }
    }
    if (best_ml < 3 || n_ties == 0) return empty;
    return pick_continuation(hist_.data(), hist_.size(), ties, n_ties, best_ml, max_tokens, false);
}

SuffixMatch SuffixIndex::lookup_tier2(std::span<const int32_t> ctx, int max_tokens) const noexcept {
    SuffixMatch empty{};
    if (corpus_entries_ == 0 || ctx.size() < 3) return empty;

    uint64_t lo = 0;
    uint64_t hi = corpus_entries_;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo) / 2;
        const uint32_t p = corpus_sa_[mid];
        if (p < corpus_tokens_n_ &&
            compare_rev_query(corpus_tokens_, p, ctx, k_suffix_max_match) < 0) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    int best_ml = 0;
    if (lo < corpus_entries_ && corpus_sa_[lo] < corpus_tokens_n_) {
        best_ml = std::max(best_ml,
                           rev_match_len(corpus_tokens_, corpus_sa_[lo], ctx, k_suffix_max_match));
    }
    if (lo > 0 && corpus_sa_[lo - 1] < corpus_tokens_n_) {
        best_ml = std::max(
            best_ml, rev_match_len(corpus_tokens_, corpus_sa_[lo - 1], ctx, k_suffix_max_match));
    }
    if (best_ml < 3) return empty;

    std::array<std::size_t, k_max_ties> ties{};
    int n_ties = 0;
    auto try_add = [&](uint64_t idx) noexcept -> bool {
        const uint32_t p = corpus_sa_[idx];
        if (static_cast<uint64_t>(p) + 1 >= corpus_tokens_n_ || corpus_tokens_[p + 1] < 0) {
            return true;
        }
        if (rev_match_len(corpus_tokens_, p, ctx, k_suffix_max_match) < best_ml) return false;
        if (n_ties < k_max_ties) ties[static_cast<std::size_t>(n_ties++)] = p;
        return n_ties < k_max_ties;
    };

    for (uint64_t r = lo; r < corpus_entries_ && n_ties < k_max_ties; ++r) {
        if (!try_add(r)) break;
    }
    for (uint64_t l = lo; l > 0 && n_ties < k_max_ties; --l) {
        if (!try_add(l - 1)) break;
    }
    if (n_ties == 0) return empty;
    return pick_continuation(corpus_tokens_, static_cast<std::size_t>(corpus_tokens_n_), ties,
                             n_ties, best_ml, max_tokens, true);
}

SuffixMatch SuffixIndex::lookup(int max_tokens) const noexcept {
    return lookup(std::span<const int32_t>(hist_.data(), hist_.size()), max_tokens);
}

SuffixMatch SuffixIndex::lookup(std::span<const int32_t> context, int max_tokens) const noexcept {
    const SuffixMatch m1 = lookup_tier1(context, max_tokens);
    if (corpus_entries_ == 0) return m1;
    const SuffixMatch m2 = lookup_tier2(context, max_tokens);
    if (m2.count > 0 && (m1.count == 0 || m2.match_len >= m1.match_len + 2)) return m2;
    return m1;
}

void SuffixIndex::build_corpus_file(const std::filesystem::path& out_path,
                                    std::span<const int32_t> tokens) {
    SEPPIA_CHECK(tokens.size() <= (std::size_t{1} << 31),
                 "draft::suffix::build_corpus_file: corpus exceeds 2^31 tokens");
    std::vector<uint32_t> sa;
    sa.reserve(tokens.size());
    for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
        if (tokens[i] >= 0 && tokens[i + 1] >= 0) {
            sa.push_back(static_cast<uint32_t>(i));
        }
    }
    std::sort(sa.begin(), sa.end(), [&](uint32_t a, uint32_t b) noexcept {
        return compare_rev_pos(tokens.data(), a, b, k_suffix_max_match) < 0;
    });

    SuffixCorpusHeader hdr{};
    hdr.num_tokens = tokens.size();
    hdr.num_entries = sa.size();
    hdr.tokens_offset = sizeof(SuffixCorpusHeader);
    hdr.sa_offset = hdr.tokens_offset + hdr.num_tokens * sizeof(int32_t);

    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    const std::filesystem::path tmp = os::unique_temp_path(out_path);
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error(tmp.string() + ": failed to open for writing");
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!tokens.empty()) {
            f.write(reinterpret_cast<const char*>(tokens.data()),
                    static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
        }
        if (!sa.empty()) {
            f.write(reinterpret_cast<const char*>(sa.data()),
                    static_cast<std::streamsize>(sa.size() * sizeof(uint32_t)));
        }
        if (!f.good()) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw std::runtime_error(out_path.string() + ": write failed");
        }
    }
    os::atomic_replace(tmp, out_path);
}

}
