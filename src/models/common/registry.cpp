#include "models/common/registry.h"

#include "core/host/gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace seppia::models {
namespace {

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

bool has_extension_ci(const std::filesystem::path& p, std::string_view ext) {
    return to_lower_ascii(p.extension().string()) == ext;
}

std::optional<std::filesystem::path> find_single_gguf(const std::filesystem::path& dir) {
    if (!std::filesystem::is_directory(dir)) return std::nullopt;
    std::optional<std::filesystem::path> found;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        if (!has_extension_ci(entry.path(), ".gguf")) continue;
        if (!found || entry.path().filename().string() < found->filename().string()) {
            found = entry.path();
        }
    }
    return found;
}

int json_int(const nlohmann::json& j, const char* key, int fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) return fallback;
    return it->get<int>();
}

float json_float(const nlohmann::json& j, const char* key, float fallback) noexcept {
    const auto it = j.find(key);
    if (it == j.end() || !it->is_number()) return fallback;
    return it->get<float>();
}

void parse_json_config(const nlohmann::json& root, DetectedModel& out) {
    const nlohmann::json& text =
        (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"]
                                                                          : root;

    std::string arch_str;
    if (auto it = root.find("model_type"); it != root.end() && it->is_string()) {
        arch_str = it->get<std::string>();
    }
    if (classify_arch(arch_str) == ArchFamily::unknown) {
        if (auto it = text.find("model_type"); it != text.end() && it->is_string()) {
            const std::string sub = it->get<std::string>();
            if (classify_arch(sub) != ArchFamily::unknown) arch_str = sub;
        }
    }
    if (classify_arch(arch_str) == ArchFamily::unknown) {
        if (auto it = root.find("architectures");
            it != root.end() && it->is_array() && !it->empty() && (*it)[0].is_string()) {
            arch_str = (*it)[0].get<std::string>();
        }
    }

    out.arch_name = arch_str;
    out.family = classify_arch(arch_str);

    ModelConfig cfg = (out.family == ArchFamily::inkling2)
                          ? ModelConfig::inkling2_mini()
                          : (out.family == ArchFamily::qwen4 ? ModelConfig::qwen4_35b_a3b()
                                                             : ModelConfig{});
    cfg.hidden = json_int(text, "hidden_size", cfg.hidden);
    cfg.num_layers = json_int(text, "num_hidden_layers", cfg.num_layers);
    cfg.q_heads = json_int(text, "num_attention_heads", cfg.q_heads);
    cfg.kv_heads = json_int(text, "num_key_value_heads", cfg.kv_heads > 0 ? cfg.kv_heads : cfg.q_heads);
    const int derived_hd = (cfg.q_heads > 0 && cfg.hidden > 0) ? (cfg.hidden / cfg.q_heads) : 0;
    cfg.head_dim = json_int(text, "head_dim", cfg.head_dim > 0 ? cfg.head_dim : derived_hd);
    cfg.inter_size = json_int(text, "moe_intermediate_size",
                              json_int(text, "intermediate_size", cfg.inter_size));
    cfg.experts = json_int(text, "num_experts",
                           json_int(text, "num_local_experts",
                                    json_int(text, "n_routed_experts", cfg.experts)));
    cfg.top_k = json_int(text, "num_experts_per_tok", cfg.top_k);
    cfg.vocab_size = json_int(text, "vocab_size", cfg.vocab_size);
    if (out.family != ArchFamily::inkling2 && cfg.vocab_padded == 0) {
        cfg.vocab_padded = cfg.vocab_size;
    }
    cfg.sliding_window = json_int(text, "sliding_window", cfg.sliding_window);
    cfg.rope_theta = json_float(text, "rope_theta", cfg.rope_theta);
    float partial_rotary = json_float(text, "partial_rotary_factor", 0.0f);
    if (auto it = text.find("rope_parameters"); it != text.end() && it->is_object()) {
        cfg.rope_theta = json_float(*it, "rope_theta", cfg.rope_theta);
        partial_rotary = json_float(*it, "partial_rotary_factor", partial_rotary);
    }
    if (partial_rotary > 0.0f && cfg.head_dim > 0) {
        cfg.rotary_dim = static_cast<int>(partial_rotary * static_cast<float>(cfg.head_dim) + 0.5f);
    }
    cfg.rms_norm_eps = json_float(text, "rms_norm_eps", cfg.rms_norm_eps);
    cfg.loop_start = json_int(text, "loop_start", cfg.loop_start);
    cfg.loop_end = json_int(text, "loop_end", cfg.loop_end);
    cfg.loop_passes = json_int(text, "loop_passes", cfg.loop_passes);
    cfg.shared_inter_size = json_int(text, "shared_expert_intermediate_size", cfg.shared_inter_size);
    cfg.hc_count = json_int(text, "hc_count", cfg.hc_count);
    cfg.hc_lowrank = json_int(text, "hc_lowrank", cfg.hc_lowrank);
    cfg.full_attn_interval = json_int(text, "full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = json_int(text, "linear_num_key_heads", cfg.gdn_k_heads);
    cfg.gdn_v_heads = json_int(text, "linear_num_value_heads", cfg.gdn_v_heads);
    cfg.gdn_head_dim = json_int(text, "linear_key_head_dim", cfg.gdn_head_dim);
    cfg.gdn_conv_k = json_int(text, "linear_conv_kernel_dim", cfg.gdn_conv_k);
    cfg.indexer_q_heads = json_int(text, "indexer_n_heads", cfg.indexer_q_heads);
    cfg.indexer_kv_heads = json_int(text, "indexer_kv_heads", cfg.indexer_kv_heads);
    cfg.indexer_head_dim = json_int(text, "indexer_head_dim", cfg.indexer_head_dim);
    cfg.indexer_budget = json_int(text, "indexer_budget", cfg.indexer_budget);
    cfg.indexer_compress_ratio = json_int(text, "indexer_compress_ratio", cfg.indexer_compress_ratio);
    cfg.ple_embed_dim = json_int(text, "ple_embed_dim", cfg.ple_embed_dim);
    cfg.ple_ngram_size = json_int(text, "ngram_size", cfg.ple_ngram_size);
    cfg.ple_heads_per_ngram = json_int(text, "heads_per_ngram", cfg.ple_heads_per_ngram);
    cfg.ple_conv_k = json_int(text, "ple_conv_kernel_size", cfg.ple_conv_k);
    cfg.ple_vocab_base = json_int(text, "ngram_vocab_size_base", cfg.ple_vocab_base);
    cfg.ple_vocab_divisor = json_int(text, "make_ngram_vocab_size_divisible_by", cfg.ple_vocab_divisor);
    if (auto it = text.find("ple_layer_ids"); it != text.end() && it->is_array()) {
        cfg.ple_layer_idx =
            (!it->empty() && (*it)[0].is_number_integer()) ? ((*it)[0].get<int>() - 1) : -1;
    }
    if (auto it = text.find("eos_token_id"); it != text.end()) {
        if (it->is_number_integer()) {
            cfg.ple_eos_token_id = it->get<int>();
        } else if (it->is_array() && !it->empty() && (*it)[0].is_number_integer()) {
            cfg.ple_eos_token_id = (*it)[0].get<int>();
        }
    }
    cfg.ple_image_token_id = json_int(root, "image_token_id",
                                      json_int(text, "image_token_id", cfg.ple_image_token_id));
    if (text.contains("mtp") && text["mtp"].is_object()) cfg.has_mtp = true;
    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        cfg.has_vision = true;
    }
    if (out.family != ArchFamily::inkling2) {
        cfg.num_visits = cfg.num_layers;
        int full_cnt = cfg.num_layers;
        if (auto it = text.find("layer_types"); it != text.end() && it->is_array() && !it->empty()) {
            full_cnt = 0;
            for (const auto& lt : *it) {
                if (lt.is_string() && lt.get<std::string>() == "full_attention") ++full_cnt;
            }
        } else if (cfg.full_attn_interval > 0) {
            full_cnt = cfg.num_layers / cfg.full_attn_interval;
        }
        cfg.full_visits = full_cnt;
        cfg.sliding_visits = 0;
        cfg.rope_kind = RopeKind::neox;
    }
    out.config = cfg;
}

void parse_gguf_config(const std::filesystem::path& gguf_path, DetectedModel& out) {
    const gguf::File file(gguf_path);
    const std::string arch(file.kv_string("general.architecture").value_or(""));
    out.arch_name = arch;
    out.family = classify_arch(arch);

    ModelConfig cfg = (out.family == ArchFamily::inkling2)
                          ? ModelConfig::inkling2_mini()
                          : (out.family == ArchFamily::qwen4 ? ModelConfig::qwen4_35b_a3b()
                                                             : ModelConfig{});
    const std::string pfx = arch.empty() ? std::string() : arch + ".";
    auto kv_i = [&](std::string_view suffix, int fallback) -> int {
        if (pfx.empty()) return fallback;
        if (auto v = file.kv_u64(pfx + std::string(suffix))) return static_cast<int>(*v);
        if (auto v = file.kv_i64(pfx + std::string(suffix))) return static_cast<int>(*v);
        return fallback;
    };
    auto kv_f = [&](std::string_view suffix, float fallback) -> float {
        if (pfx.empty()) return fallback;
        if (auto v = file.kv_f64(pfx + std::string(suffix))) return static_cast<float>(*v);
        return fallback;
    };

    cfg.hidden = kv_i("embedding_length", cfg.hidden);
    cfg.num_layers = kv_i("block_count", cfg.num_layers);
    if (out.family == ArchFamily::qwen4) {
        const int nextn = kv_i("nextn_predict_layers", 0);
        if (nextn > 0 && cfg.num_layers > nextn) cfg.num_layers -= nextn;
    }
    cfg.q_heads = kv_i("attention.head_count", cfg.q_heads);
    cfg.kv_heads = kv_i("attention.head_count_kv", cfg.kv_heads > 0 ? cfg.kv_heads : cfg.q_heads);
    const int derived_hd = (cfg.q_heads > 0 && cfg.hidden > 0) ? (cfg.hidden / cfg.q_heads) : 0;
    cfg.head_dim = kv_i("attention.key_length", cfg.head_dim > 0 ? cfg.head_dim : derived_hd);
    cfg.inter_size = kv_i("expert_feed_forward_length",
                          kv_i("feed_forward_length", cfg.inter_size));
    cfg.experts = kv_i("expert_count", cfg.experts);
    cfg.top_k = kv_i("expert_used_count", cfg.top_k);
    cfg.rope_theta = kv_f("rope.freq_base", cfg.rope_theta);
    cfg.rms_norm_eps = kv_f("attention.layer_norm_rms_epsilon", cfg.rms_norm_eps);
    cfg.sliding_window = kv_i("attention.sliding_window", cfg.sliding_window);
    if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens");
        toks != nullptr && !toks->empty() && cfg.vocab_size == 0) {
        cfg.vocab_size = static_cast<int>(toks->size());
    }
    if (auto v = kv_i("vocab_size", 0); v > 0) cfg.vocab_size = v;
    auto kv_u64_arr = [&](std::string_view suffix) -> std::vector<uint64_t> {
        std::vector<uint64_t> res;
        if (pfx.empty()) return res;
        const gguf::Array* arr = file.kv_array(pfx + std::string(suffix));
        if (arr == nullptr) return res;
        if (const auto* v = std::get_if<std::vector<uint32_t>>(&arr->data)) {
            res.assign(v->begin(), v->end());
        } else if (const auto* v = std::get_if<std::vector<int32_t>>(&arr->data)) {
            res.reserve(v->size());
            for (int32_t x : *v) res.push_back(static_cast<uint64_t>(x));
        } else if (const auto* v = std::get_if<std::vector<uint64_t>>(&arr->data)) {
            res = *v;
        } else if (const auto* v = std::get_if<std::vector<int64_t>>(&arr->data)) {
            res.reserve(v->size());
            for (int64_t x : *v) res.push_back(static_cast<uint64_t>(x));
        }
        return res;
    };

    cfg.rotary_dim = kv_i("rope.dimension_count", cfg.rotary_dim);
    cfg.shared_inter_size = kv_i("expert_shared_feed_forward_length", cfg.shared_inter_size);
    cfg.hc_count = kv_i("hyper_connection.count", cfg.hc_count);
    cfg.hc_lowrank = kv_i("hyper_connection.low_rank", cfg.hc_lowrank);
    cfg.full_attn_interval = kv_i("full_attention_interval", cfg.full_attn_interval);
    cfg.gdn_k_heads = kv_i("ssm.group_count", cfg.gdn_k_heads);
    cfg.gdn_v_heads = kv_i("ssm.time_step_rank", cfg.gdn_v_heads);
    cfg.gdn_head_dim = kv_i("ssm.state_size", cfg.gdn_head_dim);
    cfg.gdn_conv_k = kv_i("ssm.conv_kernel", cfg.gdn_conv_k);
    cfg.indexer_q_heads = kv_i("attention.indexer.head_count", cfg.indexer_q_heads);
    cfg.indexer_head_dim = kv_i("attention.indexer.key_length", cfg.indexer_head_dim);
    cfg.indexer_budget = kv_i("attention.indexer.top_k", cfg.indexer_budget);
    for (uint64_t r : kv_u64_arr("attention.compress_ratios")) {
        if (r > 0) {
            cfg.indexer_compress_ratio = static_cast<int>(r);
            break;
        }
    }
    const auto ple_layers = kv_u64_arr("ple.layers");
    if (!ple_layers.empty()) {
        cfg.ple_layer_idx = static_cast<int>(ple_layers[0]);
        cfg.ple_ngram_size = kv_i("ple.ngram_size", cfg.ple_ngram_size);
        cfg.ple_heads_per_ngram = kv_i("ple.heads_per_ngram", cfg.ple_heads_per_ngram);
        cfg.ple_conv_k = kv_i("ple.conv_kernel", cfg.ple_conv_k);
        cfg.ple_eos_token_id = kv_i("ple.eos_token_id", cfg.ple_eos_token_id);
        cfg.ple_image_token_id = kv_i("ple.image_token_id", cfg.ple_image_token_id);
        const int head_dim_ple = kv_i("embedding_length_per_layer_input", 0);
        if (head_dim_ple > 0 && cfg.ple_ngram_size >= 2 && cfg.ple_heads_per_ngram > 0) {
            const int64_t n_heads_ple =
                static_cast<int64_t>(cfg.ple_ngram_size - 1) *
                static_cast<int64_t>(cfg.ple_heads_per_ngram);
            constexpr int64_t k_int_max = std::numeric_limits<int>::max();
            if (n_heads_ple > 0 && n_heads_ple <= k_int_max &&
                head_dim_ple <= k_int_max / n_heads_ple) {
                cfg.ple_embed_dim = static_cast<int>(n_heads_ple * head_dim_ple);
            }
        }
    } else if (out.family == ArchFamily::qwen4) {
        cfg.ple_layer_idx = -1;
    }
    if (out.family != ArchFamily::inkling2) {
        if (cfg.vocab_padded == 0) cfg.vocab_padded = cfg.vocab_size;
        cfg.num_visits = cfg.num_layers;
        cfg.full_visits = (cfg.full_attn_interval > 0) ? (cfg.num_layers / cfg.full_attn_interval)
                                                       : cfg.num_layers;
        cfg.sliding_visits = 0;
        cfg.rope_kind = RopeKind::neox;
    }
    out.config = cfg;
}

struct RegistryState {
    std::mutex mu;
    std::array<RuntimeFactory, 8> factories{};
};

RegistryState& registry_state() {
    static RegistryState state;
    return state;
}

}

ArchFamily classify_arch(std::string_view name) noexcept {
    if (name.empty()) return ArchFamily::unknown;
    const std::string low = to_lower_ascii(name);
    if (low.find("inkling") != std::string::npos) return ArchFamily::inkling2;
    if (low.find("qwen4") != std::string::npos) return ArchFamily::qwen4;
    if (low.find("qwen3") != std::string::npos) return ArchFamily::qwen3;
    if (low.find("llama") != std::string::npos) return ArchFamily::llama;
    if (low.find("gemma") != std::string::npos) return ArchFamily::gemma;
    if (low.find("deepseek") != std::string::npos) return ArchFamily::deepseek;
    return ArchFamily::unknown;
}

DetectedModel detect_model(const std::filesystem::path& model_path) {
    DetectedModel out{};
    if (model_path.empty()) {
        throw std::invalid_argument("models::detect_model: empty model_path");
    }

    if (std::filesystem::is_regular_file(model_path) && has_extension_ci(model_path, ".gguf")) {
        parse_gguf_config(model_path, out);
        return out;
    }

    const std::filesystem::path dir =
        std::filesystem::is_directory(model_path) ? model_path : model_path.parent_path();
    const std::filesystem::path cfg_path = dir / "config.json";
    if (std::filesystem::is_regular_file(cfg_path)) {
        std::ifstream f(cfg_path);
        if (!f) throw std::runtime_error("models::detect_model: cannot open " + cfg_path.string());
        nlohmann::json j = nlohmann::json::parse(f);
        parse_json_config(j, out);
        return out;
    }

    if (auto gguf = find_single_gguf(dir)) {
        parse_gguf_config(*gguf, out);
        return out;
    }

    out.family = ArchFamily::inkling2;
    out.arch_name = "inkling2";
    out.config = ModelConfig::inkling2_mini();
    return out;
}

void register_factory(ArchFamily family, RuntimeFactory factory) {
    const auto idx = static_cast<std::size_t>(family);
    auto& st = registry_state();
    std::lock_guard lock(st.mu);
    if (idx < st.factories.size()) st.factories[idx] = factory;
}

bool has_factory(ArchFamily family) noexcept {
    const auto idx = static_cast<std::size_t>(family);
    auto& st = registry_state();
    std::lock_guard lock(st.mu);
    return idx < st.factories.size() && st.factories[idx] != nullptr;
}

std::unique_ptr<ModelRuntime> open_model(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    const DetectedModel detected = detect_model(cfg.model_path);
    RuntimeFactory fn = nullptr;
    {
        const auto idx = static_cast<std::size_t>(detected.family);
        auto& st = registry_state();
        std::lock_guard lock(st.mu);
        if (idx < st.factories.size()) fn = st.factories[idx];
    }
    if (fn == nullptr) {
        const std::string label =
            detected.arch_name.empty() ? std::string(name_of(detected.family)) : detected.arch_name;
        throw std::runtime_error("models::open_model: unsupported model architecture '" + label + "'");
    }
    RuntimeConfig effective = cfg;
    if (effective.model.hidden == 0) effective.model = detected.config;
    return fn(effective, std::move(edit_plan));
}

}
