#include "models/qwen4/ple.h"

#include "core/host/check.h"
#include "core/host/gguf.h"
#include "core/host/math.h"

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

namespace seppia::models::qwen4 {
namespace {

constexpr uint64_t k_splitmix_gamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t k_splitmix_m1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t k_splitmix_m2 = 0x94D049BB133111EBULL;
constexpr uint64_t k_prime_stride = 10007ULL;
constexpr std::size_t k_table_ram_headroom_bytes = std::size_t{4} << 30;

bool is_prime_u64(uint64_t v) noexcept {
    if (v < 2) return false;
    if ((v & 1ULL) == 0) return v == 2;
    const uint64_t lim = static_cast<uint64_t>(std::sqrt(static_cast<double>(v)));
    for (uint64_t d = 3; d <= lim; d += 2) {
        if (v % d == 0) return false;
    }
    return true;
}

uint64_t next_prime_after(uint64_t v) noexcept {
    uint64_t p = v + 1;
    while (!is_prime_u64(p)) ++p;
    return p;
}

std::vector<uint64_t> read_u64_tensor(const checkpoint::Bundle& bundle, std::string_view name) {
    const checkpoint::TensorInfo& t = bundle.require(name);
    const std::vector<std::byte> raw = bundle.read_bytes(name);
    std::vector<uint64_t> out;
    if (t.storage == weights::Storage::i64) {
        const std::size_t n = raw.size() / sizeof(int64_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int64_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int64_t), sizeof(int64_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else if (t.storage == weights::Storage::i32) {
        const std::size_t n = raw.size() / sizeof(int32_t);
        out.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            int32_t v = 0;
            std::memcpy(&v, raw.data() + i * sizeof(int32_t), sizeof(int32_t));
            out[i] = static_cast<uint64_t>(v);
        }
    } else {
        throw std::runtime_error("ple: unsupported integer tensor storage for " + std::string(name));
    }
    return out;
}

std::vector<uint64_t> gguf_u64_array(const gguf::File& file, std::string_view key) {
    std::vector<uint64_t> out;
    const gguf::Array* arr = file.kv_array(key);
    if (arr == nullptr) return out;
    if (const auto* v = std::get_if<std::vector<uint64_t>>(&arr->data)) {
        out = *v;
    } else if (const auto* v = std::get_if<std::vector<int64_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int64_t x : *v) out.push_back(static_cast<uint64_t>(x));
    } else if (const auto* v = std::get_if<std::vector<uint32_t>>(&arr->data)) {
        out.assign(v->begin(), v->end());
    } else if (const auto* v = std::get_if<std::vector<int32_t>>(&arr->data)) {
        out.reserve(v->size());
        for (int32_t x : *v) out.push_back(static_cast<uint64_t>(x));
    }
    return out;
}

void advise_random_range(const std::byte* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#if !defined(_WIN32) && defined(MADV_RANDOM)
    const std::size_t page = os::page_size_bytes();
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t begin = addr & ~(static_cast<std::uintptr_t>(page) - 1);
    const std::size_t len = math::align_up(static_cast<std::size_t>(addr - begin) + bytes, page);
    ::madvise(reinterpret_cast<void*>(begin), len, MADV_RANDOM);
#else
    (void)ptr;
    (void)bytes;
#endif
}

void advise_table_range(const std::byte* ptr, std::size_t bytes) noexcept {
    advise_random_range(ptr, bytes);
    if (os::has_ram_headroom(bytes, k_table_ram_headroom_bytes)) {
        os::advise_willneed_range(ptr, bytes);
    }
}

inline void touch_row(const std::byte* src, std::size_t rb) noexcept {
    const auto* p = reinterpret_cast<const volatile std::byte*>(src);
    (void)p[0];
    if (rb > 1) (void)p[rb - 1];
}

}  // namespace

uint64_t splitmix64(uint64_t value) noexcept {
    value += k_splitmix_gamma;
    value = (value ^ (value >> 30)) * k_splitmix_m1;
    value = (value ^ (value >> 27)) * k_splitmix_m2;
    return value ^ (value >> 31);
}

PleParams PleParams::from_config(const ModelConfig& cfg, uint64_t seed, int ple_index) {
    PleParams p{};
    p.layer_idx = cfg.ple_layer_idx;
    p.ngram_size = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : k_ple_ngram_size;
    p.heads_per_ngram =
        cfg.ple_heads_per_ngram > 0 ? cfg.ple_heads_per_ngram : k_ple_heads_per_ngram;
    p.n_heads = (p.ngram_size - 1) * p.heads_per_ngram;
    p.embed_dim = cfg.ple_embed_dim > 0 ? cfg.ple_embed_dim : k_ple_embed_dim;
    p.head_dim = p.n_heads > 0 ? (p.embed_dim / p.n_heads) : k_ple_head_dim;
    p.conv_k = cfg.ple_conv_k > 0 ? cfg.ple_conv_k : k_ple_conv_k;
    p.eos_token_id = cfg.ple_eos_token_id > 0 ? cfg.ple_eos_token_id : 248044;
    p.image_token_id = cfg.ple_image_token_id > 0 ? cfg.ple_image_token_id : p.eos_token_id;

    SEPPIA_CHECK(p.ngram_size >= 2 && p.ngram_size <= k_max_ple_ngram, "ple: invalid ngram_size");
    SEPPIA_CHECK(p.n_heads > 0 && p.n_heads <= k_max_ple_heads, "ple: invalid n_heads");

    const uint64_t vocab =
        cfg.vocab_size > 0 ? static_cast<uint64_t>(cfg.vocab_size) : uint64_t{248320};
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t half_bound = std::max<uint64_t>(1, (max_i64 / vocab) / 2);
    const uint64_t base_seed = seed + k_prime_stride * static_cast<uint64_t>(ple_index);
    for (int i = 0; i < p.ngram_size; ++i) {
        const uint64_t v = base_seed + k_splitmix_gamma * static_cast<uint64_t>(i + 1);
        p.multipliers[static_cast<std::size_t>(i)] = 2 * (splitmix64(v) % half_bound) + 1;
    }

    const uint64_t base_vocab =
        cfg.ple_vocab_base > 0 ? static_cast<uint64_t>(cfg.ple_vocab_base) : uint64_t{10000000};
    uint64_t prime = base_vocab - 1;
    for (int skip = 0; skip < ple_index * p.n_heads; ++skip) prime = next_prime_after(prime);

    uint64_t offset = 0;
    for (int h = 0; h < p.n_heads; ++h) {
        prime = next_prime_after(prime);
        p.head_vocab_sizes[static_cast<std::size_t>(h)] = static_cast<uint32_t>(prime);
        p.head_offsets[static_cast<std::size_t>(h)] = static_cast<uint32_t>(offset);
        offset += prime;
    }
    const uint64_t div =
        cfg.ple_vocab_divisor > 0 ? static_cast<uint64_t>(cfg.ple_vocab_divisor) : uint64_t{512};
    p.total_rows = ((offset + div - 1) / div) * div;
    return p;
}

PleParams PleParams::from_bundle(const ModelConfig& cfg, const checkpoint::Bundle& bundle) {
    PleParams p = from_config(cfg);
    if (bundle.container() == weights::Container::gguf && bundle.gguf() != nullptr) {
        const gguf::File& f = *bundle.gguf();
        const std::string arch(f.kv_string("general.architecture").value_or("qwen4exp"));
        const std::string pfx = arch + ".";
        const auto mults = gguf_u64_array(f, pfx + "ple.layer_multipliers");
        const auto offs = gguf_u64_array(f, pfx + "ple.head_offsets");
        const auto vocs = gguf_u64_array(f, pfx + "ple.head_vocab_sizes");
        if (mults.size() >= static_cast<std::size_t>(p.ngram_size)) {
            for (int i = 0; i < p.ngram_size; ++i) {
                p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
            }
        }
        if (offs.size() >= static_cast<std::size_t>(p.n_heads) &&
            vocs.size() >= static_cast<std::size_t>(p.n_heads)) {
            uint64_t max_end = 0;
            for (int h = 0; h < p.n_heads; ++h) {
                p.head_offsets[static_cast<std::size_t>(h)] =
                    static_cast<uint32_t>(offs[static_cast<std::size_t>(h)]);
                p.head_vocab_sizes[static_cast<std::size_t>(h)] =
                    static_cast<uint32_t>(vocs[static_cast<std::size_t>(h)]);
                max_end = std::max(max_end,
                                   offs[static_cast<std::size_t>(h)] + vocs[static_cast<std::size_t>(h)]);
            }
            p.total_rows = std::max(p.total_rows, max_end);
        }
        return p;
    }

    const int lyr = p.layer_idx >= 0 ? p.layer_idx : k_ple_layer;
    const std::string bases[2] = {
        "model.language_model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.",
    };
    for (const std::string& base : bases) {
        if (!bundle.contains(base + "layer_multipliers")) continue;
        const auto mults = read_u64_tensor(bundle, base + "layer_multipliers");
        const auto offs = read_u64_tensor(bundle, base + "ngram_heads_offsets");
        const auto vocs = read_u64_tensor(bundle, base + "ngram_heads_vocab_sizes");
        for (int i = 0; i < p.ngram_size && i < static_cast<int>(mults.size()); ++i) {
            p.multipliers[static_cast<std::size_t>(i)] = mults[static_cast<std::size_t>(i)];
        }
        uint64_t max_end = 0;
        for (int h = 0; h < p.n_heads && h < static_cast<int>(offs.size()) &&
                        h < static_cast<int>(vocs.size());
             ++h) {
            p.head_offsets[static_cast<std::size_t>(h)] =
                static_cast<uint32_t>(offs[static_cast<std::size_t>(h)]);
            p.head_vocab_sizes[static_cast<std::size_t>(h)] =
                static_cast<uint32_t>(vocs[static_cast<std::size_t>(h)]);
            max_end = std::max(max_end,
                               offs[static_cast<std::size_t>(h)] + vocs[static_cast<std::size_t>(h)]);
        }
        if (max_end > 0) p.total_rows = std::max(p.total_rows, max_end);
        break;
    }
    return p;
}

void hash_tokens(const PleParams& params, std::span<const int32_t> tokens,
                 std::span<const int32_t> prev_tokens, std::span<int32_t> out_rows) noexcept {
    const int n_tokens = static_cast<int>(tokens.size());
    const int n_gram = params.ngram_size;
    const int n_heads = params.n_heads;
    const int per_gram = params.heads_per_ngram;
    const int32_t eos = params.eos_token_id;
    const int32_t fallback_tok = params.image_token_id != 0 ? params.image_token_id : eos;
    const int n_prev = static_cast<int>(prev_tokens.size());

    for (int i = 0; i < n_tokens; ++i) {
        std::array<int64_t, k_max_ple_ngram> ctx{};
        const int32_t cur = tokens[static_cast<std::size_t>(i)];
        ctx[0] = cur >= 0 ? static_cast<int64_t>(cur) : static_cast<int64_t>(fallback_tok);

        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int32_t t = -1;
            if (!cut) {
                if (i >= s) {
                    t = tokens[static_cast<std::size_t>(i - s)];
                } else {
                    const int prev_idx = n_prev - (s - i);
                    if (prev_idx >= 0 && prev_idx < n_prev) {
                        t = prev_tokens[static_cast<std::size_t>(prev_idx)];
                    }
                }
            }
            if (cut || t < 0 || t == eos) {
                cut = true;
                ctx[static_cast<std::size_t>(s)] = eos;
            } else {
                ctx[static_cast<std::size_t>(s)] = t;
            }
        }

        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * params.multipliers[0];
        for (int n = 2; n <= n_gram; ++n) {
            mixed ^= static_cast<uint64_t>(ctx[static_cast<std::size_t>(n - 1)]) *
                     params.multipliers[static_cast<std::size_t>(n - 1)];
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h = base + g;
                const uint64_t row =
                    (mixed % params.head_vocab_sizes[static_cast<std::size_t>(h)]) +
                    params.head_offsets[static_cast<std::size_t>(h)];
                out_rows[static_cast<std::size_t>(i * n_heads + h)] = static_cast<int32_t>(row);
            }
        }
    }
}

std::size_t storage_row_bytes(weights::Storage storage, int cols) {
    SEPPIA_CHECK(cols > 0, "ple: invalid row cols");
    const auto c = static_cast<std::size_t>(cols);
    switch (storage) {
        case weights::Storage::f32:      return c * 4;
        case weights::Storage::f16:
        case weights::Storage::bf16:     return c * 2;
        case weights::Storage::fp8_e4m3:
        case weights::Storage::u8:
        case weights::Storage::i8:       return c;
        case weights::Storage::q4_0:     return (c / 32) * 18;
        case weights::Storage::q5_0:     return (c / 32) * 22;
        case weights::Storage::q8_0:     return (c / 32) * 34;
        case weights::Storage::iq4_nl:   return (c / 32) * 18;
        case weights::Storage::mxfp4:    return (c / 32) * 17;
        case weights::Storage::q4_k:     return (c / 256) * 144;
        case weights::Storage::q5_k:     return (c / 256) * 176;
        case weights::Storage::q6_k:     return (c / 256) * 210;
        case weights::Storage::iq4_xs:   return (c / 256) * 136;
        default:
            throw std::runtime_error("ple: unsupported PLE table storage");
    }
}

bool PleHostTable::load_from_bundle(const PleParams& params, const checkpoint::Bundle& bundle) {
    owned_files_.clear();
    shards_.clear();
    params_ = params;
    fp8_scale_ = 1.0f;
    total_rows_ = 0;

    std::unordered_map<std::string, std::size_t> file_idx;
    auto map_file = [&](const std::filesystem::path& path) -> const os::MappedFile& {
        const std::string key = path.string();
        if (auto it = file_idx.find(key); it != file_idx.end()) {
            return owned_files_[it->second];
        }
        owned_files_.emplace_back(path, false);
        const std::size_t idx = owned_files_.size() - 1;
        file_idx.emplace(key, idx);
        return owned_files_[idx];
    };

    if (const checkpoint::TensorInfo* gg = bundle.find("per_layer_token_embd.weight");
        gg != nullptr) {
        storage_ = gg->storage;
        row_bytes_ = storage_row_bytes(storage_, params.head_dim);
        SEPPIA_CHECK(row_bytes_ > 0 && (gg->bytes % row_bytes_) == 0,
                     "ple: GGUF table byte size mismatch");
        total_rows_ = gg->bytes / row_bytes_;
        const os::MappedFile& mf = map_file(gg->file_path);
        SEPPIA_CHECK(gg->file_offset + gg->bytes <= mf.size(), "ple: GGUF table out of bounds");
        advise_table_range(mf.data() + gg->file_offset, gg->bytes);
        shards_.push_back(Shard{mf.data() + gg->file_offset, 0, total_rows_});
        if (bundle.contains("per_layer_token_embd.scale")) {
            const std::vector<float> sc = bundle.read_f32("per_layer_token_embd.scale");
            if (!sc.empty()) fp8_scale_ = sc[0];
        }
        return true;
    }

    const int lyr = params.layer_idx >= 0 ? params.layer_idx : k_ple_layer;
    const std::string prefixes[2] = {
        "model.language_model.layers." + std::to_string(lyr) +
            ".ple.ple_embedding.ngram_embedding.",
        "model.layers." + std::to_string(lyr) + ".ple.ple_embedding.ngram_embedding.",
    };

    for (const std::string& pfx : prefixes) {
        if (const checkpoint::TensorInfo* single = bundle.find(pfx + "weight"); single != nullptr) {
            storage_ = single->storage;
            row_bytes_ = storage_row_bytes(storage_, params.head_dim);
            total_rows_ = single->bytes / row_bytes_;
            const os::MappedFile& mf = map_file(single->file_path);
            SEPPIA_CHECK(single->file_offset + single->bytes <= mf.size(),
                         "ple: safetensors table out of bounds");
            advise_table_range(mf.data() + single->file_offset, single->bytes);
            shards_.push_back(Shard{mf.data() + single->file_offset, 0, total_rows_});
            return true;
        }
        if (!bundle.contains(pfx + "shard_0.weight")) continue;

        uint64_t row_cursor = 0;
        for (int s = 0;; ++s) {
            const checkpoint::TensorInfo* ti =
                bundle.find(pfx + "shard_" + std::to_string(s) + ".weight");
            if (ti == nullptr) break;
            if (s == 0) {
                storage_ = ti->storage;
                row_bytes_ = storage_row_bytes(storage_, params.head_dim);
            } else {
                SEPPIA_CHECK(ti->storage == storage_, "ple: mixed shard storage");
            }
            SEPPIA_CHECK(row_bytes_ > 0 && (ti->bytes % row_bytes_) == 0,
                         "ple: shard byte size mismatch");
            const uint64_t rows = ti->bytes / row_bytes_;
            const os::MappedFile& mf = map_file(ti->file_path);
            SEPPIA_CHECK(ti->file_offset + ti->bytes <= mf.size(), "ple: shard out of bounds");
            advise_table_range(mf.data() + ti->file_offset, ti->bytes);
            shards_.push_back(Shard{mf.data() + ti->file_offset, row_cursor, rows});
            row_cursor += rows;
        }
        total_rows_ = row_cursor;
        return !shards_.empty();
    }

    return false;
}

void PleHostTable::gather_rows_raw(std::span<const int32_t> row_ids, std::byte* dst) const {
    if (row_ids.empty() || shards_.empty()) return;
    const std::size_t rb = row_bytes_;
    const std::size_t n = row_ids.size();
    constexpr std::size_t k_prefetch_dist = 8;

    auto find_shard_row = [&](uint64_t r) -> const std::byte* {
        auto it = std::upper_bound(
            shards_.begin(), shards_.end(), r,
            [](uint64_t row, const Shard& sh) { return row < sh.row_begin + sh.row_count; });
        if (it == shards_.end() || r < it->row_begin || r >= it->row_begin + it->row_count) {
            return nullptr;
        }
        return it->data + (r - it->row_begin) * rb;
    };

    auto gather_range = [&](std::size_t begin, std::size_t end) {
        if (shards_.size() == 1) {
            const Shard& sh = shards_[0];
            for (std::size_t i = begin; i < end; ++i) {
                if (i + k_prefetch_dist < end) {
                    const uint64_t pr = static_cast<uint64_t>(row_ids[i + k_prefetch_dist]);
                    if (pr < sh.row_count) os::prefetch_read(sh.data + pr * rb);
                }
                const uint64_t r = static_cast<uint64_t>(row_ids[i]);
                SEPPIA_CHECK(r < sh.row_count, "ple: row index out of range");
                const std::byte* src = sh.data + r * rb;
                if (dst != nullptr) {
                    std::memcpy(dst + i * rb, src, rb);
                } else {
                    touch_row(src, rb);
                }
            }
            return;
        }
        for (std::size_t i = begin; i < end; ++i) {
            if (i + k_prefetch_dist < end) {
                const uint64_t pr = static_cast<uint64_t>(row_ids[i + k_prefetch_dist]);
                if (pr < total_rows_) {
                    if (const std::byte* psrc = find_shard_row(pr); psrc != nullptr) {
                        os::prefetch_read(psrc);
                    }
                }
            }
            const uint64_t r = static_cast<uint64_t>(row_ids[i]);
            SEPPIA_CHECK(r < total_rows_, "ple: sharded row index out of range");
            const std::byte* src = find_shard_row(r);
            SEPPIA_CHECK(src != nullptr, "ple: shard lookup failed");
            if (dst != nullptr) {
                std::memcpy(dst + i * rb, src, rb);
            } else {
                touch_row(src, rb);
            }
        }
    };

    if (n < 1024) {
        gather_range(0, n);
        return;
    }

    const std::size_t threads = std::min<std::size_t>(
        4, std::max<std::size_t>(1, std::thread::hardware_concurrency()));
    if (threads <= 1) {
        gather_range(0, n);
        return;
    }
    const std::size_t chunk = (n + threads - 1) / threads;
    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    for (std::size_t t = 1; t < threads; ++t) {
        const std::size_t b = t * chunk;
        const std::size_t e = std::min(n, b + chunk);
        if (b < e) workers.emplace_back([&, b, e] { gather_range(b, e); });
    }
    gather_range(0, std::min(n, chunk));
    for (auto& w : workers) w.join();
}

}  // namespace seppia::models::qwen4
