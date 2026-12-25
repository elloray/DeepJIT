#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <deep_jit/backend/metal/device.hpp>
#include <deep_jit/backend/metal/kernel.hpp>
#include <deep_jit/backend/metal/options.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/command.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/gil.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/str.hpp>

namespace deep_jit {

class Metal {
public:
    using Device = metal::Device;
    using Kernel = metal::Kernel;
    using CompilerOptions = metal::CompilerOptions;
    using LaunchOptions = metal::LaunchOptions;

    struct CompilerInfo {
        std::filesystem::path path;
        std::string version;
        std::string sdk_build;
        std::string deployment_target;

        [[nodiscard]] std::string get_hash() const {
            return hash::FNV1a().update("metal").update(version).update(sdk_build).update(deployment_target).get_hex_digest();
        }

        [[nodiscard]] json to_json() const {
            return json::object_t{
                {"path", path.string()}, {"version", version},
                {"sdk_build", sdk_build}, {"deployment_target", deployment_target},
            };
        }
    };

    CompilerInfo compiler_info;

    explicit Metal(const Env& env) : compiler_info(get_compiler_info(env)) {}

    void compile(const std::string& source, std::filesystem::path dir,
                 const Env& env, const Config& config, const CompilerOptions& options,
                 const json& extra_meta = nullptr) const {
        [[maybe_unused]] GilScopedRelease gil_release;
        dir = run_in_iothread([dir, source] {
            auto path = std::filesystem::absolute(dir).lexically_normal();
            write_file_sync(path / "kernel.metal", source);
            return path;
        });

        // The Metal driver compiles MSL to AIR and links the library in one invocation.
        std::vector<std::string> args{quote(compiler_info.path.string()), "-isysroot", quote(sdk_path)};
        for (const auto& flag : options.get_flags())
            args.push_back(quote(flag));
        for (const auto& include_dir : config.include_dirs) {
            args.emplace_back("-I");
            args.push_back(quote(include_dir.string()));
        }
        args.insert(args.end(), {"kernel.metal", "-o", "kernel.metallib"});
        const auto command = str::join(args);
        const bool print = env.get<bool>("JIT_DEBUG", false) or env.get<bool>("JIT_PRINT_COMPILER_COMMAND", false);
        call_external_command("cd " + quote(dir.string()) + " && " + command, print);

        json::object_t metadata = {
            {"command", command},
            {"config", config.to_json()},
            {"compiler_info", compiler_info.to_json()},
            {"compiler_options", options.to_json()},
        };
        if (not extra_meta.is_null())
            metadata.emplace_back("extra", extra_meta);
        run_in_iothread([dir, data = json(std::move(metadata)).dump()] {
            const auto library = dir / "kernel.metallib";
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(library) and std::filesystem::file_size(library) != 0,
                           "Metal compiler did not produce a library: {}", library.string());
            write_file_sync(dir / "meta.json", data);
        });
    }

    [[nodiscard]] static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env& env) {
        return Kernel::load(dir, env);
    }

private:
    // The shared command runner uses /bin/sh. Preserve each argv boundary.
    static std::string quote(const std::string& arg) {
        DJ_HOST_ASSERT(arg.find('\0') == std::string::npos, "NUL in Metal compiler argument");
        std::string result = "'";
        for (const char c : arg) {
            if (c == '\'')
                result += "'\\''";
            else
                result += c;
        }
        return result + "'";
    }

    static std::string xcrun(const std::string& query) {
        auto output = call_external_command("/usr/bin/xcrun --sdk macosx " + query);
        if (output.ends_with('\n'))
            output.pop_back();
        DJ_HOST_ASSERT(not output.empty(), "empty xcrun result for {}", query);
        return output;
    }

    static CompilerInfo get_compiler_info(const Env& env) {
        auto path = env.get<std::string>("JIT_METAL_COMPILER");
        auto compiler = path ? std::filesystem::absolute(*path) : std::filesystem::path(xcrun("--find metal"));
        auto version = call_external_command(quote(compiler.string()) + " --version");
        // The toolchain mount directory can change between boots.
        if (const auto start = version.find("InstalledDir:"); start != std::string::npos) {
            const auto end = version.find('\n', start);
            version.erase(start, end == std::string::npos ? std::string::npos : end - start + 1);
        }
        return {compiler, version, xcrun("--show-sdk-build-version"), get_env<std::string>("MACOSX_DEPLOYMENT_TARGET")};
    }

    std::string sdk_path = xcrun("--show-sdk-path");
};

}  // namespace deep_jit
