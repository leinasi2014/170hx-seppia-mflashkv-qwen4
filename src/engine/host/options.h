#pragma once

#include "seppia/engine.h"

#include <cstddef>
#include <string_view>
#include <vector>

namespace seppia {

inline constexpr int k_min_prefill_slice_tokens = 256;

struct ResolvedOptions {
    Options options{};
    gpu::Profile profile{};
    weights::Policy weight_policy{};
};

struct DecodePlan {
    int budget = 0;
    bool hit_ctx_cap = false;
    bool use_spec = false;
};

DecodePlan plan_decode(int prompt_tokens, int max_ctx, int max_new_tokens,
                       std::size_t forced_tokens, bool has_drafter) noexcept;

gpu::CtxLimit parse_ctx_limit(std::string_view spec);
void parse_host_budget(std::string_view spec, tier::Settings& tier);

std::vector<int> parse_device_list(std::string_view name, std::string_view spec);
std::vector<int> resolved_devices(const Options& options);

Options options_from_env(Options base = {});
void validate_options(const Options& options);
ResolvedOptions resolve_options(const Options& options, const gpu::Facts& facts);

}  // namespace seppia
