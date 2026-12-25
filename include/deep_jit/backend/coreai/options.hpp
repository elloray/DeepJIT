#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>

#include <deep_jit/backend/coreai/device.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/utils/hash.hpp>

namespace deep_jit::coreai {

struct CompilerOptions {
    // On a miss only: serialize the graph into the supplied .aimodel path.
    // The source must identify the builder, its dependencies and all weights.
    using Author = std::function<void(const std::filesystem::path&, const std::string&, const std::string&)>;
    std::optional<std::string> flags;  // Canonical JSON passed to the builder.
    Author builder;

    static CompilerOptions default_options(const Env& env, Device& device) {
        device = Device(env);
        return {env.get<std::string>("JIT_GRAPH_OPTIONS", "{}"), {}};
    }
    CompilerOptions override_with(const CompilerOptions& other) const {
        return {other.flags ? other.flags : flags, other.builder ? other.builder : builder};
    }
    std::string effective_flags() const { return flags.value_or("{}"); }
    void update_hash(hash::FNV1a& hash) const { hash.update(effective_flags()); }
    std::string get_post_hook_hash(const Config&) const { return {}; }
};

struct LaunchOptions {
    std::optional<std::string> entry;

    static LaunchOptions default_options(const Env& env) {
        return {env.get<std::string>("JIT_ENTRY", "main")};
    }
    LaunchOptions override_with(const LaunchOptions& other) const {
        return other.entry ? other : *this;
    }
};

}  // namespace deep_jit::coreai
