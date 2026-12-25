#pragma once

#include <filesystem>

#include <deep_jit/backend/coreai/options.hpp>

namespace deep_jit::coreai {

struct Kernel {
    std::filesystem::path path;
    Handle executable;

    // Output is a Python awaitable which retains the model and bindings.
    void launch(const LaunchOptions& options, const py::dict& inputs,
                const py::object& state, py::object* output) const {
        py::gil_scoped_acquire gil;
        *output = executable->attr("invoke")(options.entry.value(), inputs, state);
    }
};

}  // namespace deep_jit::coreai
