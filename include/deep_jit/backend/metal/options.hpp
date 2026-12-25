#pragma once

#include <optional>
#include <string>
#include <vector>

#include <deep_jit/backend/metal/device.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/json.hpp>

namespace deep_jit::metal {

struct CompilerOptions {
    std::optional<std::string> optimize_level;
    std::optional<bool> fast_math;
    std::optional<std::vector<std::string>> metal_flags;
    std::vector<std::string> extra_metal_flags;

    static CompilerOptions default_options(const Env& env, Device&) {
        return {
            .optimize_level = "3",
            .fast_math = false,
            .metal_flags = std::vector<std::string>{"-std=metal" + env.get<std::string>("JIT_METAL_STANDARD", "3.1")},
        };
    }

    [[nodiscard]] CompilerOptions override_with(const CompilerOptions& overrides) const {
        CompilerOptions result = *this;
        if (overrides.optimize_level)
            result.optimize_level = overrides.optimize_level;
        if (overrides.fast_math)
            result.fast_math = overrides.fast_math;
        if (overrides.metal_flags)
            result.metal_flags = overrides.metal_flags;
        result.extra_metal_flags.insert(result.extra_metal_flags.end(),
                                        overrides.extra_metal_flags.begin(), overrides.extra_metal_flags.end());
        return result;
    }

    [[nodiscard]] std::vector<std::string> get_flags() const {
        DJ_HOST_ASSERT(optimize_level and not optimize_level->empty(), "Metal optimization level must be specified");
        std::vector<std::string> flags{"-O" + *optimize_level, fast_math.value_or(false) ? "-ffast-math" : "-fno-fast-math"};
        if (metal_flags)
            flags.insert(flags.end(), metal_flags->begin(), metal_flags->end());
        flags.insert(flags.end(), extra_metal_flags.begin(), extra_metal_flags.end());
        return flags;
    }

    void update_hash(hash::FNV1a& hasher) const {
        for (const auto& flag : get_flags())
            hasher.update(flag);
    }

    [[nodiscard]] std::string get_post_hook_hash(const Config&) const { return {}; }

    [[nodiscard]] json to_json() const {
        return json::object_t{
            {"optimize_level", optimize_level},
            {"fast_math", fast_math},
            {"metal_flags", metal_flags},
            {"extra_metal_flags", extra_metal_flags},
        };
    }
};

struct LaunchOptions {
    // When supplied, the caller owns encoding, submission and completion.
    std::optional<MTL::ComputeCommandEncoder*> encoder;
    std::optional<int> num_smem_bytes;
    std::optional<MTL::Size> grid_dim;   // Threadgroups per grid
    std::optional<MTL::Size> block_dim;  // Threads per threadgroup

    static LaunchOptions default_options(const Env&) {
        return {.encoder = nullptr, .num_smem_bytes = 0};
    }

    [[nodiscard]] LaunchOptions override_with(const LaunchOptions& overrides) const {
        LaunchOptions result = *this;
        if (overrides.encoder)
            result.encoder = overrides.encoder;
        if (overrides.num_smem_bytes)
            result.num_smem_bytes = overrides.num_smem_bytes;
        if (overrides.grid_dim)
            result.grid_dim = overrides.grid_dim;
        if (overrides.block_dim)
            result.block_dim = overrides.block_dim;
        return result;
    }
};

}  // namespace deep_jit::metal
