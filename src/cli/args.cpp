#include "cli/args.h"

#include "core/host/os.h"
#include "core/host/parse.h"
#include "engine/host/options.h"
#include "models/common/qcache.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <utility>

namespace seppia::cli {
namespace {

std::string upper_metavar(std::string_view name) {
    if (name.starts_with("--")) name.remove_prefix(2);
    std::string out(name);
    for (char& ch : out) {
        ch = ch == '-' ? '_' : static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    }
    return out;
}

template <class Enum, std::size_t N>
std::vector<std::string> enum_choices(const std::array<std::pair<std::string_view, Enum>, N>& table) {
    std::vector<std::string> out;
    out.reserve(N);
    for (const auto& [name, val] : table) {
        (void)val;
        out.emplace_back(name);
    }
    return out;
}

template <class Enum, std::size_t N>
std::string join_names(const std::array<std::pair<std::string_view, Enum>, N>& table) {
    std::string out;
    for (std::size_t i = 0; i < N; ++i) {
        if (i > 0) out += ',';
        out += table[i].first;
    }
    return out;
}

std::string format_help_row(const std::string& left, const std::string& help) {
    std::string out = "  " + left;
    if (out.size() <= 22) out.resize(24, ' ');
    else out += "\n" + std::string(24, ' ');
    out += help;
    out += '\n';
    return out;
}

}

ArgParser::ArgParser(std::string prog, std::string description)
    : prog_(std::move(prog)), description_(std::move(description)) {}

void ArgParser::positional(std::string metavar, std::string help, std::string* out, bool required) {
    positionals_.push_back(Positional{std::move(metavar), std::move(help), out, required, false});
}

void ArgParser::section(std::string heading) {
    sections_.emplace_back(args_.size(), std::move(heading));
}

void ArgParser::add_option(std::string name, std::string metavar, std::string help, Target target,
                           std::vector<std::string> choices, bool required) {
    if (!std::holds_alternative<bool*>(target) && metavar.empty()) metavar = upper_metavar(name);
    args_.push_back(
        Arg{std::move(name), std::move(metavar), std::move(help), target, std::move(choices), required, false});
}

void ArgParser::flag(std::string name, std::string help, bool* out) {
    add_option(std::move(name), {}, std::move(help), out, {}, false);
}

void ArgParser::option(std::string name, std::string metavar, std::string help, std::string* out,
                       std::vector<std::string> choices, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, std::move(choices), required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help,
                       std::vector<std::string>* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help, int* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::option(std::string name, std::string metavar, std::string help, double* out, bool required) {
    add_option(std::move(name), std::move(metavar), std::move(help), out, {}, required);
}

void ArgParser::exclusive(std::vector<std::string> names, bool required) {
    groups_.push_back(Group{std::move(names), required});
}

const ArgParser::Arg* ArgParser::lookup(std::string_view name) const noexcept {
    for (const Arg& a : args_) {
        if (a.name == name) return &a;
    }
    return nullptr;
}

ArgParser::Arg* ArgParser::find(std::string_view name) {
    for (Arg& a : args_) {
        if (a.name == name) return &a;
    }
    std::vector<Arg*> matches;
    for (Arg& a : args_) {
        if (a.name.starts_with(name)) matches.push_back(&a);
    }
    if (matches.size() > 1) {
        std::string list;
        for (const Arg* a : matches) {
            if (!list.empty()) list += ", ";
            list += a->name;
        }
        throw ArgError("ambiguous option: " + std::string(name) + " could match " + list);
    }
    return matches.empty() ? nullptr : matches[0];
}

void ArgParser::store(Arg& arg, const std::string& value) {
    std::visit(
        [&](auto* ptr) {
            using Ptr = std::decay_t<decltype(ptr)>;
            if constexpr (std::is_same_v<Ptr, bool*>) {
                *ptr = true;
            } else if constexpr (std::is_same_v<Ptr, std::string*>) {
                if (!arg.choices.empty() &&
                    std::find(arg.choices.begin(), arg.choices.end(), value) == arg.choices.end()) {
                    std::string list;
                    for (const std::string& c : arg.choices) {
                        if (!list.empty()) list += ", ";
                        list += '\'';
                        list += c;
                        list += '\'';
                    }
                    throw ArgError("argument " + arg.name + ": invalid choice '" + value +
                                   "' (choose from " + list + ")");
                }
                *ptr = value;
            } else if constexpr (std::is_same_v<Ptr, std::vector<std::string>*>) {
                ptr->push_back(value);
            } else if constexpr (std::is_same_v<Ptr, int*> || std::is_same_v<Ptr, double*>) {
                using T = std::remove_pointer_t<Ptr>;
                try {
                    *ptr = parse::number<T>(arg.name, value, value);
                } catch (const std::invalid_argument&) {
                    const char* kind = std::is_same_v<T, int> ? "int" : "float";
                    throw ArgError("argument " + arg.name + ": invalid " + kind + " value '" + value + "'");
                }
            }
        },
        arg.target);
}

void ArgParser::parse_or_throw(int argc, char** argv) {
    std::vector<std::string> unrecognized;
    std::size_t next_pos = 0;
    bool only_positionals = false;

    for (int i = 1; i < argc; ++i) {
        std::string token = argv[i];
        if (!only_positionals && (token == "-h" || token == "--help")) {
            throw HelpRequested{};
        }
        if (!only_positionals && token == "--") {
            only_positionals = true;
            continue;
        }
        if (only_positionals || !token.starts_with("--")) {
            if (next_pos < positionals_.size()) {
                *positionals_[next_pos].out = token;
                positionals_[next_pos].given = true;
                ++next_pos;
            } else {
                unrecognized.push_back(token);
            }
            continue;
        }

        std::optional<std::string> inline_value;
        if (const std::size_t eq = token.find('='); eq != std::string::npos) {
            inline_value = token.substr(eq + 1);
            token.resize(eq);
        }
        Arg* arg = find(token);
        if (!arg) {
            unrecognized.push_back(argv[i]);
            continue;
        }
        if (is_flag(*arg)) {
            if (inline_value.has_value()) {
                throw ArgError("argument " + arg->name + ": ignored explicit argument '" + *inline_value + "'");
            }
            *std::get<bool*>(arg->target) = true;
        } else if (inline_value.has_value()) {
            store(*arg, *inline_value);
        } else {
            const bool missing_val =
                i + 1 >= argc ||
                (std::string_view(argv[i + 1]).starts_with("-") && std::string_view(argv[i + 1]).size() > 1 &&
                 !std::isdigit(static_cast<unsigned char>(argv[i + 1][1])) && argv[i + 1][1] != '.');
            if (missing_val) throw ArgError("argument " + arg->name + ": expected one argument");
            store(*arg, argv[++i]);
        }

        for (const Group& g : groups_) {
            if (std::find(g.names.begin(), g.names.end(), arg->name) == g.names.end()) continue;
            for (const std::string& other : g.names) {
                const Arg* o = lookup(other);
                if (other != arg->name && o && o->given) {
                    throw ArgError("argument " + arg->name + ": not allowed with argument " + other);
                }
            }
        }
        arg->given = true;
    }

    for (const Positional& p : positionals_) {
        if (p.required && !p.given) {
            throw ArgError("missing required positional argument: " + p.metavar);
        }
    }
    std::string missing;
    for (const Arg& a : args_) {
        if (a.required && !a.given) {
            if (!missing.empty()) missing += ", ";
            missing += a.name;
        }
    }
    if (!missing.empty()) throw ArgError("the following arguments are required: " + missing);

    for (const Group& g : groups_) {
        if (!g.required) continue;
        const bool any_given = std::any_of(g.names.begin(), g.names.end(),
                                           [&](const std::string& n) { return given(n); });
        if (!any_given) {
            std::string list;
            for (const std::string& n : g.names) {
                if (!list.empty()) list += ' ';
                list += n;
            }
            throw ArgError("one of the arguments " + list + " is required");
        }
    }
    if (!unrecognized.empty()) {
        std::string list;
        for (const std::string& u : unrecognized) {
            if (!list.empty()) list += ' ';
            list += u;
        }
        throw ArgError("unrecognized arguments: " + list);
    }
}

void ArgParser::parse(int argc, char** argv) {
    try {
        parse_or_throw(argc, argv);
    } catch (const HelpRequested&) {
        std::cout << help();
        std::exit(0);
    } catch (const ArgError& e) {
        std::cerr << usage() << prog_ << ": error: " << e.what() << "\n";
        std::exit(2);
    }
}

bool ArgParser::given(std::string_view name) const noexcept {
    const Arg* a = lookup(name);
    return a != nullptr && a->given;
}

std::string ArgParser::usage() const {
    std::string out = "usage: " + prog_;
    for (const Positional& p : positionals_) {
        out += p.required ? (" " + p.metavar) : (" [" + p.metavar + "]");
    }
    if (!args_.empty()) out += " [options]";
    out += '\n';
    return out;
}

std::string ArgParser::help() const {
    std::string out = usage() + "\n" + description_ + "\n";
    if (!positionals_.empty()) {
        out += "\npositional arguments:\n";
        for (const Positional& p : positionals_) {
            out += format_help_row(p.metavar, p.help);
        }
    }
    std::size_t next_sec = 0;
    const bool has_leading_sec = !sections_.empty() && sections_[0].first == 0;
    if (!has_leading_sec) {
        out += "\noptions:\n  -h, --help            show this help message and exit\n";
    }
    for (std::size_t i = 0; i < args_.size(); ++i) {
        while (next_sec < sections_.size() && sections_[next_sec].first == i) {
            out += "\n" + sections_[next_sec].second + ":\n";
            if (next_sec == 0 && i == 0) {
                out += "  -h, --help            show this help message and exit\n";
            }
            ++next_sec;
        }
        const Arg& a = args_[i];
        out += format_help_row(is_flag(a) ? a.name : a.name + " " + a.metavar, a.help);
    }
    return out;
}

void add_engine_flags(ArgParser& ap, EngineFlags& f) {
    ap.positional("MODEL", "model checkpoint directory (Safetensors) or .gguf file", &f.model, false);
    ap.section("engine options");
    ap.option("--profile", "{" + join_names(gpu::k_preset_names) + "}",
              "GPU serving profile (default: auto)", &f.profile,
              enum_choices(gpu::k_preset_names));
    ap.option("--quant", "COMP=FMT[,...]",
              "quantization spec (repeatable):\n"
              "                        dense={" + join_names(weights::k_dense_names) + "}\n"
              "                        draft={int4,int8,bf16}\n"
              "                        kv={" + join_names(kv::k_format_names) + "}\n"
              "                        vision={" + join_names(gpu::k_vision_format_names) + "}",
              &f.quant);
    ap.option("--ctx", "N|auto", "maximum context tokens or 'auto'", &f.ctx);
    ap.option("--max-batch", "N", "maximum concurrent batch slots [1, 8] (default: 1)", &f.max_batch);
    ap.option("--prefill-chunk", "N", "prompt tokens per prefill chunk", &f.prefill_chunk);
    ap.option("--prefill-slice", "N",
              "prompt tokens per reentrant prefill slice (>= 256, default: 4096)",
              &f.prefill_slice);
    ap.option("--drafter", "{" + join_names(draft::k_kind_names) + "}", "speculative drafter kind",
              &f.drafter, enum_choices(draft::k_kind_names));
    ap.flag("--spec", "shorthand for --drafter dspark", &f.spec);
    ap.exclusive({"--drafter", "--spec"}, false);
    ap.option("--drafter-path", "PATH", "explicit drafter weights path", &f.drafter_path);
    ap.option("--draft-shortlist", "PATH", "custom uint32 draft shortlist binary for DSpark",
              &f.draft_shortlist);
    ap.option("--suffix-corpus", "PATH", "read-only mmap Tier-2 suffix corpus cache (.bin)",
              &f.suffix_corpus);
    ap.option("--draft-tokens", "N", "maximum speculative draft tokens per round [1, 16] (default: 7)",
              &f.draft_tokens);
    ap.option("--min-confidence", "F", "minimum draft token probability threshold [0, 1]", &f.min_confidence);
    ap.flag("--embed-host", "keep BF16 embedding table in pinned host memory", &f.embed_host);
    ap.flag("--no-embed-host", "keep BF16 embedding table in VRAM", &f.no_embed_host);
    ap.exclusive({"--embed-host", "--no-embed-host"}, false);
    ap.flag("--vision", "enable vision tower", &f.vision);
    ap.flag("--no-vision", "disable vision tower", &f.no_vision);
    ap.exclusive({"--vision", "--no-vision"}, false);
    ap.option("--vision-path", "PATH", "optional mmproj-*.gguf vision sidecar", &f.vision_path);
    ap.option("--mmproj", "PATH", "alias for --vision-path", &f.mmproj_path);
    ap.option("--ple-path", "PATH", "optional external PLE n-gram table checkpoint", &f.ple_path);
    ap.option("--layer-policy", "SPEC", "per-layer dense weight policy override", &f.layer_policy);
    ap.option("--quant-override-dir", "DIR", "directory with GPTQ INT4 safetensors overrides", &f.quant_override_dir);
    ap.option("--ablate", "PATH", "ablation safetensors path", &f.ablate);
    ap.option("--steer", "PATH", "steering vector safetensors path", &f.steer);
    ap.option("--steer-scale", "F", "multiplier for steering alphas (default: 1.0)", &f.steer_scale);
    ap.option("--kv-host-budget", "SIZE|auto|off", "pinned host-RAM KV parking budget", &f.kv_host_budget);
    ap.option("--kv-disk-dir", "DIR", "NVMe disk KV parking directory", &f.kv_disk_dir);
    ap.option("--kv-disk-budget", "SIZE", "NVMe disk KV parking budget", &f.kv_disk_budget);
    ap.option("--min-park-tokens", "N", "minimum prompt length for KV parking (default: 4096)",
              &f.min_park_tokens);
    ap.option("--min-park-delta-tokens", "N",
              "minimum token extension before rewriting disk KV snapshot (default: 4096)",
              &f.min_park_delta_tokens);
    ap.option("--qcache-dir", "DIR", "on-disk quantized dense weight cache directory", &f.qcache_dir);
    ap.flag("--no-qcache", "disable on-disk quantized dense weight cache", &f.no_qcache);
    ap.flag("--no-cuda-graphs", "disable CUDA graph capture and replay", &f.no_cuda_graphs);
    ap.option("--device", "N", "CUDA device index (default: 0)", &f.device);
    ap.option("--devices", "LIST", "comma-separated CUDA device indices, e.g. 0,1 (needs --parallel)", &f.devices);
    ap.option("--parallel", "none|pp|tp", "multi-GPU strategy (default: none)", &f.parallel, {"none", "pp", "tp"});
}

Options build_engine_options(const ArgParser& ap, const EngineFlags& f) {
    Options opt = options_from_env();

    if (!f.model.empty()) opt.model_path = f.model;
    if (ap.given("--profile")) {
        opt.preset = parse::named("--profile", f.profile, gpu::k_preset_names);
    }
    for (const std::string& raw : f.quant) {
        std::size_t pos = 0;
        while (pos <= raw.size()) {
            const std::size_t comma = raw.find(',', pos);
            const std::string_view item =
                comma == std::string::npos
                    ? std::string_view(raw).substr(pos)
                    : std::string_view(raw).substr(pos, comma - pos);
            const std::string_view part = parse::trim_ascii(item);
            if (part.empty()) parse::fail("--quant", raw, "empty entry in quantization spec");
            const std::size_t eq = part.find('=');
            if (eq == std::string_view::npos) {
                parse::fail("--quant", raw, "expected component=format (dense, draft, kv, vision)");
            }
            const std::string comp = parse::ascii_lower(parse::trim_ascii(part.substr(0, eq)));
            const std::string fmt = parse::ascii_lower(parse::trim_ascii(part.substr(eq + 1)));
            if (comp == "dense") {
                opt.overrides.dense = parse::named("--quant", raw, weights::k_dense_names, fmt);
            } else if (comp == "draft") {
                opt.overrides.draft = parse::named("--quant", raw, weights::k_dense_names, fmt);
            } else if (comp == "kv") {
                opt.overrides.kv = parse::named("--quant", raw, kv::k_format_names, fmt);
            } else if (comp == "vision") {
                opt.overrides.vision = parse::named("--quant", raw, gpu::k_vision_format_names, fmt);
            } else {
                parse::fail("--quant", raw, "unknown component '" + comp + "' (expected dense, draft, kv, vision)");
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    if (ap.given("--ctx")) opt.overrides.ctx = parse_ctx_limit(f.ctx);
    if (ap.given("--max-batch")) opt.max_batch = f.max_batch;
    if (ap.given("--prefill-chunk")) opt.overrides.prefill_chunk_tokens = f.prefill_chunk;
    if (ap.given("--prefill-slice")) opt.prefill_slice_tokens = f.prefill_slice;
    if (ap.given("--drafter")) {
        opt.overrides.drafter = parse::named("--drafter", f.drafter, draft::k_kind_names);
    } else if (f.spec) {
        opt.overrides.drafter = draft::Kind::dspark;
    }
    if (ap.given("--drafter-path")) opt.drafter.weights_path = f.drafter_path;
    if (ap.given("--draft-shortlist")) opt.drafter.shortlist_path = f.draft_shortlist;
    if (ap.given("--suffix-corpus")) opt.drafter.suffix_corpus_path = f.suffix_corpus;
    if (ap.given("--draft-tokens")) opt.drafter.max_tokens = f.draft_tokens;
    if (ap.given("--min-confidence")) {
        opt.drafter.min_confidence = static_cast<float>(f.min_confidence);
        opt.drafter.min_confidence_explicit = true;
    }
    if (f.embed_host) opt.overrides.is_embed_host = true;
    if (f.no_embed_host) opt.overrides.is_embed_host = false;
    if (f.vision) opt.overrides.has_vision = true;
    if (f.no_vision) opt.overrides.has_vision = false;
    if (ap.given("--vision-path")) opt.vision_path = f.vision_path;
    if (ap.given("--mmproj")) opt.vision_path = f.mmproj_path;
    if (ap.given("--ple-path")) opt.ple_path = f.ple_path;
    if (ap.given("--layer-policy")) {
        auto saved_dir = opt.weight_overrides.quant_override_dir;
        opt.weight_overrides = weights::parse_overrides(f.layer_policy);
        if (!opt.weight_overrides.quant_override_dir.has_value()) {
            opt.weight_overrides.quant_override_dir = std::move(saved_dir);
        }
    }
    if (ap.given("--quant-override-dir")) opt.weight_overrides.quant_override_dir = f.quant_override_dir;
    if (ap.given("--ablate")) opt.edit.ablation_path = f.ablate;
    if (ap.given("--steer")) opt.edit.steer_path = f.steer;
    if (ap.given("--steer-scale")) opt.edit.steer_scale = static_cast<float>(f.steer_scale);
    if (ap.given("--kv-host-budget")) parse_host_budget(f.kv_host_budget, opt.tier);
    if (ap.given("--kv-disk-dir")) opt.tier.disk_dir = f.kv_disk_dir;
    if (ap.given("--kv-disk-budget")) opt.tier.disk_budget_bytes = parse::bytes("--kv-disk-budget", f.kv_disk_budget);
    if (ap.given("--min-park-tokens")) opt.tier.min_park_tokens = f.min_park_tokens;
    if (ap.given("--min-park-delta-tokens")) {
        opt.tier.min_park_delta_tokens = f.min_park_delta_tokens;
    }
    if (f.no_cuda_graphs) opt.use_cuda_graphs = false;
    if (ap.given("--device")) opt.device_index = f.device;
    if (ap.given("--devices")) opt.devices = parse_device_list("--devices", f.devices);
    if (ap.given("--parallel")) opt.parallel = parse::named("--parallel", f.parallel, k_parallel_names);

    qcache::Config qc{};
    qc.enabled = !env::flag("SEPPIA_NO_QCACHE").value_or(false);
    qc.dir = qcache::default_dir();
    if (ap.given("--qcache-dir")) qc.dir = f.qcache_dir;
    if (f.no_qcache) qc.enabled = false;
    qcache::configure(std::move(qc));

    validate_options(opt);
    return opt;
}

}
