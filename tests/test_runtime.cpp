// Optional backend hooks must leave the existing compile contract intact.
#define DJ_DISABLE_GIL 1
#include <deep_jit/runtime/runtime.hpp>

#include <cassert>
#include <cstdlib>

namespace fs = std::filesystem;
using namespace deep_jit;

struct Original {
    struct Device {};
    using Kernel = std::string;
    struct Options {
        static Options default_options(const Env&, Device&) { return {}; }
        static Options default_options(const Env&) { return {}; }
        Options override_with(const Options&) const { return {}; }
        void update_hash(hash::FNV1a&) const {}
        std::string get_post_hook_hash(const Config&) const { return {}; }
    };
    using CompilerOptions = Options;
    using LaunchOptions = Options;
    struct Info { std::string get_hash() const { return "test"; } } compiler_info;
    explicit Original(const Env&) {}

    void compile(const std::string&, const fs::path& dir, const Env&, const Config&,
                 const Options&, const json&, const std::string& mode = "normal") const {
        write_file_sync(dir / "value", mode);
    }

    static auto load(const fs::path& dir, const Env&) {
        return std::make_shared<Kernel>(read_bytes(dir / "value"));
    }
};

struct Checked : Original {
    using Original::Original;
    void compile_with_cache_key(const std::string&, const fs::path& dir, const Env&, const Config&,
                                const Options&, const json&, const std::string& key) const {
        write_file_sync(dir / "value", key);
    }

    void verify_cache_entry(const fs::path& dir) const {
        if (read_bytes(dir / "value") != dir.filename().string())
            throw std::runtime_error("wrong key");
    }
};

int main(int argc, char** argv) {
    assert(argc == 2);
    const Config config(fs::absolute(argv[1]), "TEST");
    Runtime<Original> original(config);
    assert(*original.compile("old", "source") == "normal");
    Runtime<Checked> checked(config);
    const auto first = checked.compile_without_load("checked", "source");
    assert(read_bytes(first / "value") == checked.cache_key("source", {}));
    write_file_sync(first / "value", "bad");
    const auto second = checked.compile_without_load("checked", "source");
    assert(second != first && read_bytes(second / "value") == first.filename().string());

    // Dry runs must still publish assets through the stock precompiler.
    setenv("TEST_JIT_DRY_RUN", "1", 1);
    setenv("TEST_JIT_COMPILE_THREADS", "1", 1);
    {
        Runtime<Original> dry(config);
        assert(!dry.compile("old", "queued"));
    }
    const auto entry = original.disk_cache.entry("old", original.cache_key("queued", {}));
    assert(entry.hit && read_bytes(entry.path / "value") == "normal");
}
