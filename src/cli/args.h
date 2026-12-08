#pragma once

#include "seppia/engine.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::cli {

struct ArgError : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct HelpRequested : std::exception {
    const char* what() const noexcept override { return "help"; }
};

class ArgParser {
  public:
    using Target = std::variant<bool*, std::string*, std::vector<std::string>*, int*, double*>;

    ArgParser(std::string prog, std::string description);

    void positional(std::string metavar, std::string help, std::string* out, bool required = false);
    void section(std::string heading);
    void flag(std::string name, std::string help, bool* out);
    void option(std::string name, std::string metavar, std::string help, std::string* out,
                std::vector<std::string> choices = {}, bool required = false);
    void option(std::string name, std::string metavar, std::string help,
                std::vector<std::string>* out, bool required = false);
    void option(std::string name, std::string metavar, std::string help, int* out,
                bool required = false);
    void option(std::string name, std::string metavar, std::string help, double* out,
                bool required = false);
    void exclusive(std::vector<std::string> names, bool required = false);

    void parse_or_throw(int argc, char** argv);
    void parse(int argc, char** argv);
    bool given(std::string_view name) const noexcept;

    std::string usage() const;
    std::string help() const;

  private:
    struct Arg {
        std::string name;
        std::string metavar;
        std::string help;
        Target target;
        std::vector<std::string> choices;
        bool required = false;
        bool given = false;
    };

    struct Positional {
        std::string metavar;
        std::string help;
        std::string* out = nullptr;
        bool required = false;
        bool given = false;
    };

    struct Group {
        std::vector<std::string> names;
        bool required = false;
    };

    static bool is_flag(const Arg& arg) noexcept { return std::holds_alternative<bool*>(arg.target); }
    void add_option(std::string name, std::string metavar, std::string help, Target target,
                    std::vector<std::string> choices, bool required);
    const Arg* lookup(std::string_view name) const noexcept;
    Arg* find(std::string_view name);
    void store(Arg& arg, const std::string& value);

    std::string prog_;
    std::string description_;
    std::vector<Positional> positionals_;
    std::vector<Arg> args_;
    std::vector<std::pair<std::size_t, std::string>> sections_;
    std::vector<Group> groups_;
};

struct EngineFlags {
    std::string model;
    std::string profile = "auto";
    std::vector<std::string> quant;
    std::string ctx;
    int max_batch = 1;
    int prefill_chunk = 0;
    int prefill_slice = 4096;
    std::string drafter;
    bool spec = false;
    std::string drafter_path;
    std::string draft_shortlist;
    std::string suffix_corpus;
    int draft_tokens = 7;
    double min_confidence = 0.8;
    bool embed_host = false;
    bool no_embed_host = false;
    bool vision = false;
    bool no_vision = false;
    std::string vision_path;
    std::string mmproj_path;
    std::string ple_path;
    std::string layer_policy;
    std::string quant_override_dir;
    std::string ablate;
    std::string steer;
    double steer_scale = 1.0;
    std::string kv_host_budget;
    std::string kv_disk_dir;
    std::string kv_disk_budget;
    int min_park_tokens = 4096;
    int min_park_delta_tokens = 4096;
    std::string qcache_dir;
    bool no_qcache = false;
    bool no_cuda_graphs = false;
    int device = 0;
    std::string devices;
    std::string parallel = "none";
};

void add_engine_flags(ArgParser& ap, EngineFlags& flags);
Options build_engine_options(const ArgParser& ap, const EngineFlags& flags);

}
