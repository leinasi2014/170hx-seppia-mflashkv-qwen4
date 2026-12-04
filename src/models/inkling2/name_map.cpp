#include "models/inkling2/name_map.h"

#include "seppia/array.h"

#include <array>
#include <charconv>
#include <stdexcept>
#include <utility>

namespace seppia::model {
namespace {

struct GlobalEntry {
    TensorRole role;
    std::string_view canonical;
    std::string_view safetensors;
    std::string_view gguf;
};

struct LayerEntry {
    TensorRole role;
    std::string_view canonical_suffix;
    std::string_view safetensors_suffix;
    std::string_view gguf_suffix;
};

inline constexpr auto k_global_entries = seppia::to_array<GlobalEntry>({
    {TensorRole::embed, "embed", "model.llm.embed.weight", "token_embd.weight"},
    {TensorRole::embed_norm, "embed_norm", "model.llm.embed_norm.weight", "token_embd_norm.weight"},
    {TensorRole::final_query, "final_query", "model.llm.attn_res.output_query", "output_res_q.weight"},
    {TensorRole::final_norm, "final_norm", "model.llm.norm.weight", "output_norm.weight"},
    {TensorRole::unembed, "unembed", "model.llm.unembed.weight", "output.weight"},
    {TensorRole::loop_cross_pass_queries, "loop.cross_pass_queries",
     "model.llm.middle_cycle_cross_pass_queries", "loop_cross_pass_q.weight"},
    {TensorRole::loop_cross_pass_kv_queries, "loop.cross_pass_kv_queries",
     "model.llm.middle_cycle_cross_pass_kv_queries", "loop_cross_pass_kv_q.weight"},
});

inline constexpr auto k_layer_entries = seppia::to_array<LayerEntry>({
    {TensorRole::attn_norm, "attn_norm", "attn_norm.weight", "attn_norm.weight"},
    {TensorRole::q_input_norm, "q_input_norm", "q_input_norm.weight", "attn_q_norm.weight"},
    {TensorRole::k_input_norm, "k_input_norm", "k_input_norm.weight", "attn_k_norm.weight"},
    {TensorRole::v_input_norm, "v_input_norm", "v_input_norm.weight", "attn_v_norm.weight"},
    {TensorRole::mlp_norm, "mlp_norm", "mlp_norm.weight", "ffn_norm.weight"},

    {TensorRole::attn_wproj, "attn.wproj", {}, "attn_qkv.weight"},
    {TensorRole::attn_wq, "attn.wq", "attn.wq_du.weight", "attn_q.weight"},
    {TensorRole::attn_wgate, "attn.wgate", "attn.gate_attn.weight", "attn_gate.weight"},
    {TensorRole::attn_wr, "attn.wr", "attn.wr_du.weight", "attn_rel.weight"},
    {TensorRole::attn_wsink, "attn.wsink", "attn.attn_sink_proj.weight", "attn_sink.weight"},
    {TensorRole::attn_wk, "attn.wk", "attn.wk_dv.weight", "attn_k.weight"},
    {TensorRole::attn_wv, "attn.wv", "attn.wv_dv.weight", "attn_v.weight"},
    {TensorRole::attn_wk_dyn, "attn.wk_dyn", "attn.k_sconv.weight_proj", "attn_k_sconv_proj.weight"},
    {TensorRole::attn_wv_dyn, "attn.wv_dyn", "attn.v_sconv.weight_proj", "attn_v_sconv_proj.weight"},
    {TensorRole::attn_wo, "attn.wo", "attn.wo_ud.weight", "attn_output.weight"},

    {TensorRole::attn_q_scale, "attn.q_scale", "attn.q_l2_clip.scale", "attn_q_l2_clip.scale"},
    {TensorRole::attn_r_scale, "attn.r_scale", "attn.rel_l2_clip.scale", "attn_rel_l2_clip.scale"},
    {TensorRole::attn_rel_proj, "attn.rel_proj", "attn.rel_logits_proj.proj", "attn_rel_logits_proj.weight"},
    {TensorRole::attn_k_sconv_static, "attn.k_sconv_static", "attn.k_sconv.static_w", "attn_k_sconv.static_w"},
    {TensorRole::attn_v_sconv_static, "attn.v_sconv_static", "attn.v_sconv.static_w", "attn_v_sconv.static_w"},
    {TensorRole::attn_k_sconv_weight, "attn.k_sconv_weight", "attn.k_sconv.weight", "attn_k_sconv.weight"},
    {TensorRole::attn_v_sconv_weight, "attn.v_sconv_weight", "attn.v_sconv.weight", "attn_v_sconv.weight"},
    {TensorRole::attn_sconv_weight, "attn_sconv", "attn_sconv.weight", "attn_sconv.weight"},
    {TensorRole::mlp_sconv_weight, "mlp_sconv", "mlp_sconv.weight", "ffn_sconv.weight"},

    {TensorRole::router_weight, "mlp.router.weight", "mlp.gate.weight", "ffn_gate_inp.weight"},
    {TensorRole::router_bias, "mlp.router.bias", "mlp.gate.bias", "ffn_gate_inp.bias"},
    {TensorRole::attn_res_query, "attn_res_query", {}, "attn_res_attn_q.weight"},
    {TensorRole::mlp_res_query, "mlp_res_query", {}, "attn_res_ffn_q.weight"},

    {TensorRole::loop_attn_down, "loop.attn.down", "controllers.attn.down_weight", "loop_attn_down.weight"},
    {TensorRole::loop_attn_forget, "loop.attn.forget", "controllers.attn.forget_weight", "loop_attn_forget.weight"},
    {TensorRole::loop_attn_gain, "loop.attn.gain", "controllers.attn.gain_weight", "loop_attn_gain.weight"},
    {TensorRole::loop_k_down, "loop.k.down", "controllers.k.down_weight", "loop_k_down.weight"},
    {TensorRole::loop_k_forget, "loop.k.forget", "controllers.k.forget_weight", "loop_k_forget.weight"},
    {TensorRole::loop_k_gain, "loop.k.gain", "controllers.k.gain_weight", "loop_k_gain.weight"},
    {TensorRole::loop_v_down, "loop.v.down", "controllers.v.down_weight", "loop_v_down.weight"},
    {TensorRole::loop_v_forget, "loop.v.forget", "controllers.v.forget_weight", "loop_v_forget.weight"},
    {TensorRole::loop_v_gain, "loop.v.gain", "controllers.v.gain_weight", "loop_v_gain.weight"},
    {TensorRole::loop_mlp_down, "loop.mlp.down", "controllers.mlp.down_weight", "loop_ffn_down.weight"},
    {TensorRole::loop_mlp_forget, "loop.mlp.forget", "controllers.mlp.forget_weight", "loop_ffn_forget.weight"},
    {TensorRole::loop_mlp_gain, "loop.mlp.gain", "controllers.mlp.gain_weight", "loop_ffn_gain.weight"},

    {TensorRole::experts_w13, "mlp.experts.w13", "mlp.experts.w13_weight", "ffn_gate_up_exps.weight"},
    {TensorRole::experts_w13_scale, "mlp.experts.w13_scale", "mlp.experts.w13_weight_scale", {}},
    {TensorRole::experts_w13_amax, "mlp.experts.w13_amax", "mlp.experts.w13_weight_amax", {}},
    {TensorRole::experts_w13_outer_scale_denom, "mlp.experts.w13_outer_scale_denom",
     "mlp.experts.w13_weight_outer_scale_denominator", {}},
    {TensorRole::experts_w13_factor, "mlp.experts.w13_factor", {}, "ffn_gate_up_exps.weight.scale"},
    {TensorRole::experts_w2, "mlp.experts.w2", "mlp.experts.w2_weight", "ffn_down_exps.weight"},
    {TensorRole::experts_w2_scale, "mlp.experts.w2_scale", "mlp.experts.w2_weight_scale", {}},
    {TensorRole::experts_w2_amax, "mlp.experts.w2_amax", "mlp.experts.w2_weight_amax", {}},
    {TensorRole::experts_w2_outer_scale_denom, "mlp.experts.w2_outer_scale_denom",
     "mlp.experts.w2_weight_outer_scale_denominator", {}},
    {TensorRole::experts_w2_factor, "mlp.experts.w2_factor", {}, "ffn_down_exps.weight.scale"},
});

bool is_loop_controller_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::loop_attn_down:
        case TensorRole::loop_attn_forget:
        case TensorRole::loop_attn_gain:
        case TensorRole::loop_k_down:
        case TensorRole::loop_k_forget:
        case TensorRole::loop_k_gain:
        case TensorRole::loop_v_down:
        case TensorRole::loop_v_forget:
        case TensorRole::loop_v_gain:
        case TensorRole::loop_mlp_down:
        case TensorRole::loop_mlp_forget:
        case TensorRole::loop_mlp_gain:
            return true;
        default:
            return false;
    }
}

bool is_full_only_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::q_input_norm:
        case TensorRole::k_input_norm:
        case TensorRole::v_input_norm:
        case TensorRole::attn_wk_dyn:
        case TensorRole::attn_wv_dyn:
        case TensorRole::attn_k_sconv_static:
        case TensorRole::attn_v_sconv_static:
            return true;
        default:
            return false;
    }
}

bool is_sliding_only_role(TensorRole role) noexcept {
    switch (role) {
        case TensorRole::attn_norm:
        case TensorRole::attn_k_sconv_weight:
        case TensorRole::attn_v_sconv_weight:
            return true;
        default:
            return false;
    }
}

bool is_valid_key(TensorRole role, int layer) noexcept {
    if (!is_layer_role(role)) return layer == -1;
    if (layer < 0 || layer >= seppia::models::inkling2::k_layers) return false;
    if (role == TensorRole::attn_res_query && layer == 0) return false;
    if (is_loop_controller_role(role) && !is_loop_layer(layer)) return false;
    if (is_full_only_role(role) && !is_full_layer(layer)) return false;
    if (is_sliding_only_role(role) && is_full_layer(layer)) return false;
    return true;
}

void require_valid_key(TensorRole role, int layer) {
    if (!is_valid_key(role, layer)) {
        throw std::invalid_argument("name_map: invalid layer " + std::to_string(layer) + " for role");
    }
}

const GlobalEntry& find_global(TensorRole role) {
    for (const auto& entry : k_global_entries) {
        if (entry.role == role) return entry;
    }
    throw std::invalid_argument("name_map: unknown global role");
}

const LayerEntry& find_layer(TensorRole role) {
    for (const auto& entry : k_layer_entries) {
        if (entry.role == role) return entry;
    }
    throw std::invalid_argument("name_map: unknown layer role");
}

std::optional<int> parse_non_negative_int(std::string_view text) noexcept {
    if (text.empty()) return std::nullopt;
    int value = 0;
    const char* const begin = text.data();
    const char* const end = begin + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end || value < 0) return std::nullopt;
    return value;
}

std::optional<std::pair<int, std::string_view>> split_layer_prefix(
    std::string_view name, std::string_view prefix) noexcept {
    if (!name.starts_with(prefix)) return std::nullopt;
    const std::string_view rest = name.substr(prefix.size());
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) return std::nullopt;
    const std::optional<int> layer = parse_non_negative_int(rest.substr(0, dot));
    if (!layer || *layer >= seppia::models::inkling2::k_layers) return std::nullopt;
    return std::pair{*layer, rest.substr(dot + 1)};
}

std::optional<GptqPart> parse_gptq_part(std::string_view part) noexcept {
    if (part == "qweight") return GptqPart::qweight;
    if (part == "scales") return GptqPart::scales;
    if (part == "qzeros") return GptqPart::qzeros;
    return std::nullopt;
}

}  // namespace

void validate_gguf_arch(std::string_view arch) {
    if (arch == k_gguf_arch) return;
    if (arch == k_legacy_gguf_arch) {
        throw std::runtime_error(
            "legacy 'inkling2' GGUF architecture is unsupported; re-export with arch 'inkling2_loop'");
    }
    throw std::runtime_error("unsupported GGUF architecture '" + std::string(arch) +
                             "'; expected 'inkling2_loop'");
}

std::string canonical_name(TensorRole role, int layer) {
    require_valid_key(role, layer);
    if (!is_layer_role(role)) return std::string(find_global(role).canonical);
    return "layers." + std::to_string(layer) + "." + std::string(find_layer(role).canonical_suffix);
}

std::string safetensors_name(TensorRole role, int layer) {
    require_valid_key(role, layer);
    if (!is_layer_role(role)) return std::string(find_global(role).safetensors);
    if (role == TensorRole::attn_res_query) {
        return "model.llm.attn_res.attn_queries." + std::to_string(layer - 1);
    }
    if (role == TensorRole::mlp_res_query) {
        return "model.llm.attn_res.mlp_queries." + std::to_string(layer);
    }
    const std::string_view suffix = find_layer(role).safetensors_suffix;
    if (suffix.empty()) {
        throw std::invalid_argument("name_map: role has no Safetensors tensor name");
    }
    return "model.llm.layers." + std::to_string(layer) + "." + std::string(suffix);
}

std::string gguf_name(TensorRole role, int layer) {
    require_valid_key(role, layer);
    if (!is_layer_role(role)) return std::string(find_global(role).gguf);
    const std::string_view suffix = find_layer(role).gguf_suffix;
    if (suffix.empty()) {
        throw std::invalid_argument("name_map: role has no GGUF tensor name");
    }
    return "blk." + std::to_string(layer) + "." + std::string(suffix);
}

std::string gguf_scale_name(std::string_view tensor_name) {
    if (tensor_name.empty()) {
        throw std::invalid_argument("name_map: empty GGUF tensor name for scale");
    }
    return std::string(tensor_name) + ".scale";
}

GptqNames gptq_names(TensorRole role, int layer) {
    std::string base;
    if (role == TensorRole::unembed) {
        if (layer != -1) throw std::invalid_argument("name_map: unembed GPTQ role takes layer = -1");
        base = "unembed";
    } else if (role == TensorRole::attn_wproj || role == TensorRole::attn_wo) {
        require_valid_key(role, layer);
        base = "layers." + std::to_string(layer) +
               (role == TensorRole::attn_wproj ? ".attn.wproj" : ".attn.wo");
    } else {
        throw std::invalid_argument("name_map: role does not support GPTQ override");
    }
    return GptqNames{base + ".qweight", base + ".scales", base + ".qzeros"};
}

std::optional<TensorKey> parse_canonical(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (entry.canonical == name) return TensorKey{entry.role, -1};
    }
    const auto split = split_layer_prefix(name, "layers.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (entry.canonical_suffix == split->second && is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<TensorKey> parse_safetensors(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (entry.safetensors == name) return TensorKey{entry.role, -1};
    }
    constexpr std::string_view k_attn_res_prefix = "model.llm.attn_res.attn_queries.";
    if (name.starts_with(k_attn_res_prefix)) {
        const auto idx = parse_non_negative_int(name.substr(k_attn_res_prefix.size()));
        if (idx && *idx + 1 < seppia::models::inkling2::k_layers) {
            return TensorKey{TensorRole::attn_res_query, *idx + 1};
        }
        return std::nullopt;
    }
    constexpr std::string_view k_mlp_res_prefix = "model.llm.attn_res.mlp_queries.";
    if (name.starts_with(k_mlp_res_prefix)) {
        const auto idx = parse_non_negative_int(name.substr(k_mlp_res_prefix.size()));
        if (idx && *idx < seppia::models::inkling2::k_layers) {
            return TensorKey{TensorRole::mlp_res_query, *idx};
        }
        return std::nullopt;
    }
    const auto split = split_layer_prefix(name, "model.llm.layers.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (!entry.safetensors_suffix.empty() && entry.safetensors_suffix == split->second &&
            is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<TensorKey> parse_gguf(std::string_view name) {
    for (const auto& entry : k_global_entries) {
        if (entry.gguf == name) return TensorKey{entry.role, -1};
    }
    const auto split = split_layer_prefix(name, "blk.");
    if (!split) return std::nullopt;
    for (const auto& entry : k_layer_entries) {
        if (!entry.gguf_suffix.empty() && entry.gguf_suffix == split->second &&
            is_valid_key(entry.role, split->first)) {
            return TensorKey{entry.role, split->first};
        }
    }
    return std::nullopt;
}

std::optional<GptqKey> parse_gptq(std::string_view name) {
    constexpr std::string_view k_unembed_prefix = "unembed.";
    if (name.starts_with(k_unembed_prefix)) {
        const auto part = parse_gptq_part(name.substr(k_unembed_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::unembed, -1, *part};
    }
    const auto split = split_layer_prefix(name, "layers.");
    if (!split) return std::nullopt;
    constexpr std::string_view k_wproj_prefix = "attn.wproj.";
    if (split->second.starts_with(k_wproj_prefix)) {
        const auto part = parse_gptq_part(split->second.substr(k_wproj_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::attn_wproj, split->first, *part};
    }
    constexpr std::string_view k_wo_prefix = "attn.wo.";
    if (split->second.starts_with(k_wo_prefix)) {
        const auto part = parse_gptq_part(split->second.substr(k_wo_prefix.size()));
        if (!part) return std::nullopt;
        return GptqKey{TensorRole::attn_wo, split->first, *part};
    }
    return std::nullopt;
}

std::optional<std::string> safetensors_to_canonical(std::string_view name) {
    const auto key = parse_safetensors(name);
    if (!key) return std::nullopt;
    return canonical_name(key->role, key->layer);
}

std::optional<std::string> gguf_to_canonical(std::string_view name) {
    const auto key = parse_gguf(name);
    if (!key) return std::nullopt;
    return canonical_name(key->role, key->layer);
}

std::optional<std::string> canonical_to_safetensors(std::string_view name) {
    const auto key = parse_canonical(name);
    if (!key) return std::nullopt;
    if (is_layer_role(key->role) && key->role != TensorRole::attn_res_query &&
        key->role != TensorRole::mlp_res_query && find_layer(key->role).safetensors_suffix.empty()) {
        return std::nullopt;
    }
    return safetensors_name(key->role, key->layer);
}

std::optional<std::string> canonical_to_gguf(std::string_view name) {
    const auto key = parse_canonical(name);
    if (!key) return std::nullopt;
    if (is_layer_role(key->role) && find_layer(key->role).gguf_suffix.empty()) {
        return std::nullopt;
    }
    return gguf_name(key->role, key->layer);
}

}  // namespace seppia::model
