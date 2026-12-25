// An application supplies its author only to the cold process. Cache readers
// never receive an executable, and nothing in a manifest is executed.
#include <array>
#include <cerrno>
#include <filesystem>
#include <iostream>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <sys/wait.h>

#include <deep_jit/backend/coreai/backend.hpp>

extern char** environ;

namespace ca = deep_jit::coreai;
namespace fs = std::filesystem;
using Jit = deep_jit::Runtime<deep_jit::CoreAI>;

static void build(char* author, std::string destination, std::string source, std::string options) {
    char* args[] = {author, destination.data(), source.data(), options.data(), nullptr};
    pid_t pid;
    if (int error = posix_spawn(&pid, author, nullptr, nullptr, args, environ))
        throw std::system_error(error, std::generic_category(), "launch graph author");
    int status;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR)
            throw std::system_error(errno, std::generic_category(), "wait for graph author");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status))
        throw std::runtime_error("graph author failed");
}

// Exercise the real backend in an empty cache even without a model author.
static void check_cold_miss(Jit& jit, const std::string& source, Jit::CompilerOptions options) {
    const auto key = jit.cache_key(source, options);
    auto other = options;
    other.flags = R"({"bias":3})";
    auto revised = source;
    revised.insert(1, R"("revision":2,)");
    if (jit.cache_key(source, other) == key || jit.cache_key(revised, options) == key)
        throw std::runtime_error("graph or flags missing from cache key");

    struct AuthorError : std::runtime_error { using std::runtime_error::runtime_error; };
    options.builder = [&](const fs::path& out, const std::string& graph, const std::string& flags) {
        if (out.filename() != "model.aimodel" || graph != source || flags != options.effective_flags())
            throw std::runtime_error("incorrect author arguments");
        throw AuthorError("intentional author failure");
    };
    try {
        jit.compile_without_load("coreai", source, options);
        throw std::runtime_error("expected a cold compile failure");
    } catch (const AuthorError&) {}
    if (jit.disk_cache.entry("coreai", key).hit)
        throw std::runtime_error("published a failed build");
    std::cout << "Core AI graph keys and failed build rollback OK\n";
}

int main(int argc, char** argv) try {
    if (argc > 2)
        throw std::invalid_argument("usage: cache [--check-miss | AUTHOR]");
    Jit jit(deep_jit::Config(fs::current_path(), "COREAI", "cache-test-v1"));
    const std::string source = R"({"id":"add","dependencies":{"author":1},"entries":{"main":{}},)"
                               R"("inputs":{"x":{"dtype":"float32","shape":[4]}}})";
    Jit::CompilerOptions options;
    options.flags = R"({"bias":2})";
    if (argc == 2 && std::string_view(argv[1]) == "--check-miss") {
        check_cold_miss(jit, source, options);
        return 0;
    }
    int calls = 0;
    if (argc == 2) {
        options.builder = [&](const fs::path& out, const std::string& graph, const std::string& flags) {
            ++calls;
            build(argv[1], out.string(), graph, flags);
        };
    }
    const auto path = jit.compile_without_load("coreai", source, options);
    if (calls != argc - 1)
        throw std::runtime_error("unexpected number of graph builds");
    options.builder = {};
    auto loaded = jit.backend.load(path, jit.env, jit.disk_cache);
    auto compiled = jit.compile("coreai", source, options);
    auto hot = jit.compile("coreai", source, options);
    if (!compiled || compiled != hot || compiled == loaded || path != compiled->path)
        throw std::runtime_error("invalid cache hit");

    using Vector = std::array<float, 4>;
    Vector x{0, 1, 2, 3};
    ca::Tensors inputs{{"x", ca::Tensor("float32", {4}, x.data(), sizeof(x))}};
    for (const auto& model : {loaded, compiled, hot}) {
        ca::Tensors outputs;
        jit.launch(model, {"main"}, inputs, ca::Tensors{}, &outputs);
        Vector y{};
        outputs.at("y").copy_to(y.data(), sizeof(y));
        if (y != Vector{2, 3, 4, 5})
            throw std::runtime_error("incorrect graph output");
    }
    std::cout << "Core AI cache OK (" << hot->device << "), builds=" << calls << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
