#pragma once

#include <memory>
#include <string>

#include <deep_jit/backend/coreai/kernel.hpp>
#include <deep_jit/runtime/runtime.hpp>

namespace deep_jit::coreai {

inline py::module_ bridge() {
    return py::module_::import("deep_jit.coreai._bridge");
}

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

    explicit CoreAI(const Env& env) : device(env) {
        pybind11::gil_scoped_acquire gil;
        compiler_info.version = coreai::bridge().attr("compiler_info")().cast<std::string>();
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
