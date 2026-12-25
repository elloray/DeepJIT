#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>

#include <pybind11/pybind11.h>
#include <deep_jit/backend/coreai/device.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/utils/hash.hpp>

namespace deep_jit::coreai {

namespace py = pybind11;

// Runtime releases the GIL around disk IO. Precompiler can copy options and
// destroy the last reference on its worker, including on an exception path.
using Handle = std::shared_ptr<py::object>;

inline Handle retain(py::object object) {
    return Handle(new py::object(std::move(object)), [](py::object* p) {
        py::gil_scoped_acquire gil;
        delete p;
    });
}

struct CompilerOptions {
    std::optional<std::string> flags;  // Canonical JSON passed to the builder.
    Handle builder;

    static CompilerOptions default_options(const Env& env, const Device&) {
        return {env.get<std::string>("JIT_GRAPH_OPTIONS", "{}"), nullptr};
    }
    CompilerOptions override_with(const CompilerOptions& other) const {
        return {other.flags ? other.flags : flags, other.builder ? other.builder : builder};
    }
    void update_hash(hash::FNV1a& hash) const { hash.update(flags.value_or("{}")); }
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
