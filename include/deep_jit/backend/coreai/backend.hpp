#pragma once

#include <memory>
#include <optional>
#include <string>

#include <pybind11/pybind11.h>
#include <deep_jit/runtime/runtime.hpp>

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

inline py::module_ bridge() {
    return py::module_::import("deep_jit.coreai._bridge");
}

struct Device {
    std::string preference = "auto";
};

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

namespace deep_jit {

class CoreAI {
public:
    using Device = coreai::Device;
    using CompilerOptions = coreai::CompilerOptions;
    using LaunchOptions = coreai::LaunchOptions;
    using Kernel = coreai::Kernel;

    struct CompilerInfo {
        std::string version;
        std::string get_hash() const { return hash::get_hex_digest(version); }
    };

    CompilerInfo compiler_info;
    // One Runtime (and thus one MemCache) per preference. This is intentionally
    // absent from the graph hash: specialization happens only at load time.
    Device device;

    explicit CoreAI(const Env& env) {
        pybind11::gil_scoped_acquire gil;
        compiler_info.version = coreai::bridge().attr("compiler_info")().cast<std::string>();
        device.preference = env.get<std::string>("JIT_DEVICE", "auto");
    }

    void compile(const std::string& source, const std::filesystem::path& dir,
                 const Env& env, const Config& config, const CompilerOptions& options,
                 const json& extra_meta = nullptr) const {
        DJ_HOST_ASSERT(options.builder, "Core AI needs a registered graph builder on a cache miss");
        pybind11::gil_scoped_acquire gil;
        const json metadata = json::object_t{
            {"config", config.to_json()}, {"compiler_info", compiler_info.version},
            {"compiler_options", options.flags}, {"extra", extra_meta},
        };
        coreai::bridge().attr("save")(dir.string(), source, *options.builder,
                                      metadata.dump(), env.get<bool>("JIT_DEBUG", false));
    }

    std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env& env,
                                 const DiskCache&) const {
        pybind11::gil_scoped_acquire gil;
        auto model = coreai::bridge().attr("load")(dir.string(), device.preference, compiler_info.version,
                                                   env.get<bool>("JIT_DEBUG", false));
        return std::make_shared<Kernel>(Kernel{dir, coreai::retain(std::move(model))});
    }
};
}  // namespace deep_jit
