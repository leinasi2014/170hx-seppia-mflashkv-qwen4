#include "models/common/dflash2.h"

#include "core/host/check.h"
#include "core/host/os.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace seppia::dflash2 {
namespace {

bool is_dflash2_arch_name(std::string_view arch) noexcept {
    return arch == "DFlash2DraftModel" || arch == "DFlash2BeamDraftModel" ||
           arch == "MiniMaxDFlash2DraftModel";
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    SEPPIA_CHECK(in.good(), "dflash2: failed to open " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

template <class T>
T json_opt(const nlohmann::json& obj, const char* key, T fallback) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null()) return fallback;
    return it->get<T>();
}

}

int Config::effective_ring_slots(int max_ctx_tokens) const noexcept {
    const int base = std::max(max_ctx_tokens, block_size);
    if (use_sliding_window && sliding_window > 0) return sliding_window;
    return base;
}

int Config::effective_ring_slots(int max_ctx_tokens, int num_slots) const noexcept {
    const int single = effective_ring_slots(max_ctx_tokens);
    if (num_slots <= 1) return single;
    const int cap =
        (sliding_window > 0) ? std::min(sliding_window, k_multi_slot_max_ring) : k_multi_slot_max_ring;
    const int base = std::min(std::max(max_ctx_tokens, block_size), single);
    return std::max(block_size, std::min(base, cap));
}

std::size_t per_slot_kv_ring_bytes(const Config& cfg, int max_ctx_tokens, int num_slots) noexcept {
    const int ring_slots = cfg.effective_ring_slots(max_ctx_tokens, num_slots);
    const std::size_t layer_kv_bytes = static_cast<std::size_t>(ring_slots) *
                                       static_cast<std::size_t>(cfg.kv_dim()) * sizeof(uint16_t);
    return static_cast<std::size_t>(cfg.num_layers) * 2u * layer_kv_bytes;
}

std::size_t per_slot_state_bytes(const Config& cfg, int max_ctx_tokens, int num_slots,
                                 bool embed_on_host) noexcept {
    const std::size_t kv_bytes = per_slot_kv_ring_bytes(cfg, max_ctx_tokens, num_slots);
    const std::size_t kv_aligned = align_slot_bytes(kv_bytes);
    const std::size_t ckpt_aligned = align_slot_bytes(kv_bytes);
    const std::size_t params_aligned = align_slot_bytes(sizeof(DeviceParams));
    const std::size_t commit_taps_bytes = static_cast<std::size_t>(cfg.block_size) *
                                          static_cast<std::size_t>(cfg.num_taps()) *
                                          static_cast<std::size_t>(cfg.hidden_size) *
                                          sizeof(uint16_t);
    const std::size_t commit_taps_aligned = align_slot_bytes(commit_taps_bytes);
    const std::size_t embed_bytes =
        embed_on_host ? (static_cast<std::size_t>(cfg.block_size) *
                         static_cast<std::size_t>(cfg.hidden_size) * sizeof(uint16_t))
                      : 0u;
    const std::size_t embed_aligned = align_slot_bytes(embed_bytes);
    return kv_aligned + ckpt_aligned + params_aligned + commit_taps_aligned + embed_aligned;
}

void Config::validate() const {
    SEPPIA_CHECK(hidden_size > 0 && (hidden_size % 8) == 0,
                 "dflash2: hidden_size must be positive and divisible by 8");
    SEPPIA_CHECK(intermediate_size > 0, "dflash2: intermediate_size must be positive");
    SEPPIA_CHECK(num_layers > 0, "dflash2: num_layers must be positive");
    SEPPIA_CHECK(num_attention_heads > 0 && num_kv_heads > 0 &&
                     (num_attention_heads % num_kv_heads) == 0,
                 "dflash2: invalid attention head counts");
    SEPPIA_CHECK(head_dim == 64 || head_dim == 128,
                 "dflash2: head_dim must be 64 or 128");
    SEPPIA_CHECK(vocab_size > 0, "dflash2: vocab_size must be positive");
    SEPPIA_CHECK(block_size >= 2 && block_size <= k_max_block_size,
                 "dflash2: block_size out of supported range [2, 16]");
    SEPPIA_CHECK(mask_token_id >= 0 && mask_token_id < vocab_size,
                 "dflash2: mask_token_id out of vocab range");
    SEPPIA_CHECK(rms_norm_eps > 0.0f, "dflash2: rms_norm_eps must be positive");
    SEPPIA_CHECK(rope_theta > 1.0f, "dflash2: rope_theta must be > 1");
    SEPPIA_CHECK(!target_layer_ids.empty(), "dflash2: target_layer_ids must not be empty");
    if (conv_kernel_size > 0) {
        SEPPIA_CHECK(conv_kernel_size <= k_max_conv_taps,
                     "dflash2: conv_kernel_size exceeds max supported taps");
        SEPPIA_CHECK(conv_group_size > 0 && (hidden_size % conv_group_size) == 0,
                     "dflash2: conv_group_size must divide hidden_size");
    }
    SEPPIA_CHECK(selector_rank > 0 && selector_rank <= k_max_selector_rank,
                 "dflash2: selector_rank out of supported range");
    SEPPIA_CHECK(selector_top_k >= 1 && selector_top_k <= k_max_top_k,
                 "dflash2: selector_top_k out of supported range");
}

Config parse_config_json(std::string_view json_text) {
    const nlohmann::json j = nlohmann::json::parse(json_text.begin(), json_text.end());
    Config cfg{};
    cfg.hidden_size = j.at("hidden_size").get<int>();
    cfg.intermediate_size = j.at("intermediate_size").get<int>();
    cfg.num_layers = j.at("num_hidden_layers").get<int>();
    cfg.num_attention_heads = j.at("num_attention_heads").get<int>();
    cfg.num_kv_heads = json_opt<int>(j, "num_key_value_heads", cfg.num_attention_heads);
    cfg.head_dim =
        json_opt<int>(j, "head_dim", cfg.hidden_size / std::max(cfg.num_attention_heads, 1));
    cfg.vocab_size = j.at("vocab_size").get<int>();
    cfg.num_target_layers = json_opt<int>(j, "num_target_layers", 0);
    cfg.sliding_window = json_opt<int>(j, "sliding_window", 0);
    cfg.use_sliding_window = json_opt<bool>(j, "use_sliding_window", cfg.sliding_window > 0);
    cfg.is_causal = json_opt<bool>(j, "is_causal", false);
    cfg.rms_norm_eps = json_opt<float>(j, "rms_norm_eps", 1e-6f);

    if (j.contains("rope_parameters") && j["rope_parameters"].is_object() &&
        j["rope_parameters"].contains("rope_theta") &&
        !j["rope_parameters"]["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_parameters"]["rope_theta"].get<float>();
    } else if (j.contains("rope_theta") && !j["rope_theta"].is_null()) {
        cfg.rope_theta = j["rope_theta"].get<float>();
    }

    const nlohmann::json& dc = j.at("dflash_config");
    cfg.block_size = json_opt<int>(dc, "block_size", json_opt<int>(j, "block_size", 8));
    cfg.mask_token_id = dc.at("mask_token_id").get<int32_t>();
    cfg.conv_kernel_size = json_opt<int>(dc, "conv_kernel_size", 0);
    cfg.conv_group_size = json_opt<int>(dc, "conv_group_size", 0);
    cfg.selector_rank = json_opt<int>(dc, "selector_rank", 0);
    cfg.selector_top_k = json_opt<int>(dc, "selector_top_k", 16);
    cfg.final_logit_softcapping = json_opt<float>(dc, "final_logit_softcapping", 0.0f);
    cfg.output_multiplier = json_opt<float>(dc, "output_multiplier", 1.0f);
    cfg.shift_label = json_opt<bool>(dc, "shift_label", false);
    cfg.valid_vocab_size = json_opt<int>(dc, "valid_vocab_size", 0);
    if (cfg.num_target_layers == 0) {
        cfg.num_target_layers = json_opt<int>(dc, "num_target_layers", 0);
    }
    const std::string mode =
        json_opt<std::string>(dc, "selector_softcap_mode", std::string("before_correction"));
    if (mode == "after_correction") {
        cfg.softcap_mode = SoftcapMode::after_correction;
    } else if (mode == "before_correction") {
        cfg.softcap_mode = SoftcapMode::before_correction;
    } else {
        throw std::invalid_argument("dflash2: unknown selector_softcap_mode '" + mode + "'");
    }
    if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
        cfg.target_layer_ids = dc["target_layer_ids"].get<std::vector<int>>();
    }
    cfg.validate();
    return cfg;
}

Config load_config(const std::filesystem::path& checkpoint_dir) {
    return parse_config_json(read_text_file(checkpoint_dir / "config.json"));
}

std::optional<std::filesystem::path> resolve_checkpoint_dir(const std::filesystem::path& path) {
    std::error_code ec;
    if (path.empty() || !std::filesystem::exists(path, ec)) return std::nullopt;
    std::filesystem::path dir = path;
    if (std::filesystem::is_regular_file(path, ec)) {
        dir = path.parent_path();
    }
    if (!std::filesystem::is_directory(dir, ec)) return std::nullopt;
    if (!std::filesystem::is_regular_file(dir / "config.json", ec)) return std::nullopt;
    return dir;
}

bool is_dflash2_checkpoint(const std::filesystem::path& path) {
    const auto dir = resolve_checkpoint_dir(path);
    if (!dir.has_value()) return false;
    try {
        const nlohmann::json j = nlohmann::json::parse(read_text_file(*dir / "config.json"));
        if (j.contains("architectures") && j["architectures"].is_array()) {
            for (const auto& a : j["architectures"]) {
                if (a.is_string() && is_dflash2_arch_name(a.get<std::string>())) return true;
            }
        }
        if (j.contains("dflash_config") && j["dflash_config"].is_object()) {
            const auto& dc = j["dflash_config"];
            if (json_opt<int>(dc, "selector_rank", 0) > 0) return true;
        }
    } catch (...) {
        return false;
    }
    return false;
}

}
