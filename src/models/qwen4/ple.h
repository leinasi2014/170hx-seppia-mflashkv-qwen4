#pragma once

#include "core/host/checkpoint.h"
#include "core/host/os.h"
#include "models/qwen4/arch.h"
#include "seppia/model_config.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace seppia::models::qwen4 {

struct PleParams {
    int layer_idx = k_ple_layer;
    int ngram_size = k_ple_ngram_size;
    int heads_per_ngram = k_ple_heads_per_ngram;
    int n_heads = k_ple_n_heads;
    int head_dim = k_ple_head_dim;
    int embed_dim = k_ple_embed_dim;
    int conv_k = k_ple_conv_k;
    int eos_token_id = 248044;
    int image_token_id = 248056;
    std::array<uint64_t, k_max_ple_ngram> multipliers{};
    std::array<uint32_t, k_max_ple_heads> head_vocab_sizes{};
    std::array<uint32_t, k_max_ple_heads> head_offsets{};
    uint64_t total_rows = 0;

    static PleParams from_config(const ModelConfig& cfg, uint64_t seed = 42, int ple_index = 0);
    static PleParams from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle);
};

uint64_t splitmix64(uint64_t value) noexcept;

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows);

std::size_t storage_row_bytes(weights::Storage storage, int cols);

class PleHostTable {
  public:
    PleHostTable() noexcept = default;
    PleHostTable(const PleHostTable&) = delete;
    PleHostTable& operator=(const PleHostTable&) = delete;
    PleHostTable(PleHostTable&&) noexcept = default;
    PleHostTable& operator=(PleHostTable&&) noexcept = default;

    bool load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle);

    bool loaded() const noexcept { return !shards_.empty(); }
    const PleParams& params() const noexcept { return params_; }
    weights::Storage storage() const noexcept { return storage_; }
    float fp8_scale() const noexcept { return fp8_scale_; }
    std::size_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t total_rows() const noexcept { return total_rows_; }

    void gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const;

  private:
    struct Shard {
        const std::byte* data = nullptr;
        uint64_t row_begin = 0;
        uint64_t row_count = 0;
    };

    PleParams params_{};
    weights::Storage storage_ = weights::Storage::bf16;
    float fp8_scale_ = 1.0f;
    std::size_t row_bytes_ = 0;
    uint64_t total_rows_ = 0;
    std::vector<os::MappedFile> owned_files_;
    std::vector<Shard> shards_;
};

}  // namespace seppia::models::qwen4
