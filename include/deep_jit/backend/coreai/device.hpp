#pragma once

#include <stdexcept>
#include <string>

#include <deep_jit/utils/env.hpp>

namespace deep_jit::coreai {

struct Device {
    // Core AI treats this as a preference. It does not expose per-op placement.
    std::string preference = "auto";

    Device() = default;
    explicit Device(const Env& env) : preference(env.get<std::string>("JIT_DEVICE", "auto")) {}

    void validate() const {
        if (preference != "auto" and preference != "default" and preference != "cpu" and
            preference != "gpu" and preference != "ane")
            throw std::invalid_argument("invalid Core AI device preference: " + preference);
    }
};

}  // namespace deep_jit::coreai
