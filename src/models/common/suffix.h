#pragma once

#include "core/host/os.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace seppia::draft {

inline constexpr int k_suffix_max_tokens = 7;
inline constexpr int k_suffix_max_match = 64;
inline constexpr int k_suffix_buckets = 65536;
inline constexpr int k_suffix_max_probe = 64;
inline constexpr int k_suffix_hist_cap = 524288;
inline constexpr uint32_t k_suffix_corpus_version = 1;
inline constexpr uint32_t k_suffix_endian_tag = 0x01020304u;

struct SuffixMatch {
    int32_t tokens[k_suffix_max_tokens] = {};
    int count = 0;
    int match_len = 0;
    bool from_corpus = false;
    int support = 0;
    int total_ties = 0;

    constexpr bool is_strong() const noexcept {
        return count > 0 && (from_corpus ? (match_len >= 8) : (match_len >= 7));
    }

    constexpr bool is_d1_candidate(int min_tokens = 2) const noexcept {
        if (count < min_tokens) return false;
        const int min_len = from_corpus ? 5 : 3;
        if (match_len < min_len) return false;
        return total_ties <= 1 || support * 2 >= total_ties;
    }
};

struct SuffixCorpusHeader {
    char magic[8] = {'S', 'E', 'P', 'S', 'U', 'F', '0', '1'};
    uint32_t version = k_suffix_corpus_version;
    uint32_t endian_tag = k_suffix_endian_tag;
    uint32_t flags = 0;
    uint32_t max_depth = k_suffix_max_match;
    uint64_t num_tokens = 0;
    uint64_t num_entries = 0;
    uint64_t tokens_offset = 64;
    uint64_t sa_offset = 64;
    uint64_t reserved = 0;
};

static_assert(sizeof(SuffixCorpusHeader) == 64);

class SuffixIndex {
  public:
    explicit SuffixIndex(int cap_tokens = k_suffix_hist_cap);

    void load_corpus(const std::filesystem::path& path);
    bool has_corpus() const noexcept { return corpus_entries_ > 0; }
    uint64_t corpus_fingerprint() const noexcept { return corpus_fp_; }

    void reset() noexcept;
    void append(int start_pos, std::span<const int32_t> tokens);
    void save_checkpoint();
    void restore_checkpoint();

    std::size_t size() const noexcept { return hist_.size(); }
    int origin_pos() const noexcept { return origin_pos_; }

    SuffixMatch lookup(int max_tokens = k_suffix_max_tokens) const noexcept;
    SuffixMatch lookup(std::span<const int32_t> context,
                       int max_tokens = k_suffix_max_tokens) const noexcept;

    static void build_corpus_file(const std::filesystem::path& out_path,
                                  std::span<const int32_t> tokens);

  private:
    void bump_gen() noexcept;
    void index_pos(int idx) noexcept;
    void rebuild_index() noexcept;
    SuffixMatch lookup_tier1(std::span<const int32_t> ctx, int max_tokens) const noexcept;
    SuffixMatch lookup_tier2(std::span<const int32_t> ctx, int max_tokens) const noexcept;

    int cap_tokens_ = k_suffix_hist_cap;
    int origin_pos_ = 0;
    uint32_t gen_ = 1;
    std::vector<int32_t> hist_;
    std::vector<int32_t> prev_;
    std::vector<int32_t> head_;
    std::vector<uint32_t> head_gen_;
    std::vector<int32_t> ckpt_hist_;
    int ckpt_origin_pos_ = 0;

    std::shared_ptr<const os::MappedFile> corpus_file_;
    const int32_t* corpus_tokens_ = nullptr;
    const uint32_t* corpus_sa_ = nullptr;
    uint64_t corpus_tokens_n_ = 0;
    uint64_t corpus_entries_ = 0;
    uint64_t corpus_fp_ = 0;
};

inline constexpr int32_t k_default_image_placeholder_token_id = 200054;

constexpr int32_t sanitize_token_id(
    int32_t token_id, int32_t placeholder_id = k_default_image_placeholder_token_id) noexcept {
    return token_id < 0 ? placeholder_id : token_id;
}

inline bool has_negative_tokens(std::span<const int32_t> tokens) noexcept {
    for (int32_t id : tokens) {
        if (id < 0) return true;
    }
    return false;
}

inline void sanitize_tokens(
    std::span<const int32_t> src, std::vector<int32_t>& dst,
    int32_t placeholder_id = k_default_image_placeholder_token_id) {
    dst.resize(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = sanitize_token_id(src[i], placeholder_id);
    }
}

}
