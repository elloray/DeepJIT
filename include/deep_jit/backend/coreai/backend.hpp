#pragma once

#include <AvailabilityMacros.h>

#include <deep_jit/backend/coreai/kernel.hpp>
#include <deep_jit/runtime/runtime.hpp>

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
    // One Runtime (and thus one MemCache) per preference. Specialization
    // happens only at load time, so the preference is absent from the graph key.
    Device device;

    explicit CoreAI(const Env& env) : device(env) {
        compiler_info.version = json(json::object_t{
            {"bridge", 5}, {"runtime", "CoreAI"}, {"compiler", __VERSION__},
            {"sdk", __MAC_OS_X_VERSION_MAX_ALLOWED},
        }).dump();
    }

    void compile(const std::string& source, const std::filesystem::path& dir,
                 const Env& env, const Config& config, const CompilerOptions& options,
                 const json& extra_meta = nullptr) const {
        compile_with_cache_key(source, dir, env, config, options, extra_meta, {});
    }

    void compile_with_cache_key(const std::string& source, const std::filesystem::path& dir,
                                const Env&, const Config& config, const CompilerOptions& options,
                                const json& extra_meta, const std::string& key) const {
        build_asset(source, dir, config, options, extra_meta.is_null() ? "" : extra_meta.dump(), key);
    }

    void verify_cache_entry(const std::filesystem::path& dir) const {
        coreai::detail::check(dj_coreai_verify, dir.c_str(), compiler_info.version.c_str(), nullptr);
    }

    std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env&, const DiskCache&) const {
        return open(dir, compiler_info.version.c_str(), false);
    }

    // Consume a verified export from another authoring toolchain, or a
    // standalone trusted .aimodel. Neither path attempts to compile a graph.
    std::shared_ptr<Kernel> load_export(const std::filesystem::path& dir) const {
        return open(dir, nullptr, false);
    }
    std::shared_ptr<Kernel> load_asset(const std::filesystem::path& asset) const {
        return open(asset, nullptr, true);
    }

protected:
    // An author may already have serialized its diagnostic JSON losslessly.
    // The device and diagnostic fields never participate in graph identity.
    void build_asset(const std::string& source, const std::filesystem::path& dir, const Config& config,
                     const CompilerOptions& options, const std::string& extra_json, const std::string& key) const {
        device.validate();
        DJ_HOST_ASSERT(options.builder, "Core AI needs a registered graph builder on a cache miss");
        // Transport already serialized JSON fields verbatim. Re-encoding
        // arbitrary author metadata via NSNumber can round large integers.
        // An export need not expose the author's absolute build paths.
        const json signature = json::object_t{{"extra_signature", config.extra_signature}};
        json::object_t fields = {
            {"key", json(key).dump()}, {"config", signature.dump()}, {"compiler_info", compiler_info.version},
            {"compiler_options", options.effective_flags()}, {"graph", source},
        };
        if (!extra_json.empty())
            fields.emplace_back("extra", extra_json);
        options.builder(dir / "model.aimodel", source, options.effective_flags());
        coreai::detail::check(dj_coreai_seal, dir.c_str(), json(std::move(fields)).dump().c_str());
    }

private:
    std::shared_ptr<Kernel> open(const std::filesystem::path& path, const char* toolchain, bool raw) const {
        device.validate();
        auto model = coreai::detail::call(dj_coreai_open, path.c_str(), device.preference.c_str(),
                                          toolchain, detail::io_timeout().count(), raw);
        return std::make_shared<Kernel>(Kernel{path, device.preference, std::move(model)});
    }
};

}  // namespace deep_jit
