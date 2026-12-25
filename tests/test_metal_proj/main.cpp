#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <deep_jit/backend/metal/backend.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <string_view>

namespace fs = std::filesystem;
using Jit = deep_jit::Runtime<deep_jit::Metal>;
using deep_jit::read;

static void expect_error(std::string_view message, auto test) {
    try {
        test();
    } catch (const deep_jit::exception::Exception& error) {
        DJ_HOST_ASSERT(std::string_view(error.what()).find(message) != std::string_view::npos, "{}", error.what());
        return;
    }
    DJ_PANIC("expected error containing {}", message);
}

static void scale(Jit& jit, const std::shared_ptr<Jit::Kernel>& kernel, int factor, int offset) {
    constexpr uint32_t count = 333;
    auto device = jit.device.get();
    auto input = NS::TransferPtr(device->newBuffer(count * sizeof(float), MTL::ResourceStorageModeShared));
    auto output = NS::TransferPtr(device->newBuffer(count * sizeof(float), MTL::ResourceStorageModeShared));
    auto x = static_cast<float*>(input->contents());
    auto y = static_cast<float*>(output->contents());
    for (uint32_t i = 0; i < count; ++i)
        x[i] = static_cast<float>(i) - 5.5f;
    const Jit::LaunchOptions dims{.grid_dim = MTL::Size(6, 1, 1), .block_dim = MTL::Size(64, 1, 1)};
    jit.launch(kernel, dims, output.get(), input, count);
    for (uint32_t i = 0; i < count; ++i)
        DJ_HOST_ASSERT(y[i] == x[i] * factor + offset);

    // Batch two launches on the same encoder. Only the caller ends and submits it.
    auto command = jit.device.get_queue()->commandBuffer();
    auto encoder = command->computeCommandEncoder();
    auto batch = dims;
    batch.encoder = encoder;
    jit.launch(kernel, batch, output, input, count);
    jit.launch(kernel, batch, input, output, count);
    encoder->endEncoding();
    command->commit();
    command->waitUntilCompleted();
    DJ_HOST_ASSERT(command->status() == MTL::CommandBufferStatusCompleted);
    for (uint32_t i = 0; i < count; ++i)
        DJ_HOST_ASSERT(x[i] == y[i] * factor + offset);

    expect_error("grid", [&] { jit.launch(kernel, {}, output, input, count); });
    expect_error("threadgroup size", [&] {
        jit.launch(kernel, dims.override_with({.block_dim = MTL::Size(0, 1, 1)}), output, input, count);
    });
    expect_error("grid", [&] {
        jit.launch(kernel, dims.override_with({.grid_dim = MTL::Size(std::numeric_limits<uint32_t>::max(), 1, 1)}),
                   output, input, count);
    });
    auto small = NS::TransferPtr(device->newBuffer(1, MTL::ResourceStorageModeShared));
    expect_error("buffer 2", [&] { jit.launch(kernel, dims, output, input, small); });
    expect_error("arguments", [&] { jit.launch(kernel, dims, output, input); });
    expect_error("buffer 1", [&] { jit.launch(kernel, dims, output, nullptr, count); });
    expect_error("inline argument", [&] { jit.launch(kernel, dims, output, input, uint64_t(count)); });
    expect_error("inline argument", [&] { jit.launch(kernel, dims, count, input, count); });
}

static void threadgroup(Jit& jit) {
    auto kernel = jit.compile("reverse", read("kernels/reverse.metal"));
    auto output = NS::TransferPtr(jit.device.get()->newBuffer(192 * sizeof(uint32_t), MTL::ResourceStorageModeShared));
    jit.default_launch_options.grid_dim = MTL::Size(4, 3, 1);
    jit.default_launch_options.block_dim = MTL::Size(8, 2, 1);
    expect_error("threadgroup memory", [&] { jit.launch(kernel, {}, output); });
    expect_error("threadgroup memory", [&] { jit.launch(kernel, {.num_smem_bytes = 63}, output); });
    jit.launch(kernel, {.num_smem_bytes = 64}, output);
    for (uint32_t i = 0; i < 192; ++i)
        DJ_HOST_ASSERT(static_cast<uint32_t*>(output->contents())[i] == (i ^ 15));
}

int main(int argc, char** argv) try {
    DJ_HOST_ASSERT(argc == 4, "usage: main MODE INCLUDE_DIR OFFSET");
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    const std::string_view mode = argv[1];
    const auto offset = std::stoi(argv[3]);
    const auto source = read("kernels/scale.metal");
    auto jit = deep_jit::create_lazy_jit<deep_jit::Metal>(
        deep_jit::Config(fs::current_path(), "TEST", "scale-v1", {argv[2]}, {"test_metal/"}));
    auto kernel = jit->compile("scale", source, {}, "first");
    if (mode == "dry") {
        DJ_HOST_ASSERT(not kernel and not jit->compile("scale", source));
        jit->launch(kernel, {});
        return 0;
    }
    DJ_HOST_ASSERT(kernel and kernel == jit->compile("scale", source, {}, "second"));
    scale(*jit.get(), kernel, 2, offset);
    if (mode == "full") {
        const auto& options = jit->default_compiler_options;
        const Jit::CompilerOptions flags{.extra_metal_flags = {"-DA=1"}};
        const auto extended = options.override_with(flags).override_with({.extra_metal_flags = {"-DB=2"}});
        DJ_HOST_ASSERT(extended.extra_metal_flags == std::vector<std::string>({"-DA=1", "-DB=2"}));
        DJ_HOST_ASSERT(jit->cache_key(source, options) != jit->cache_key(source, extended));
        DJ_HOST_ASSERT(jit->cache_key(source, options) != jit->cache_key(source, options.override_with({.fast_math = true})));
        DJ_HOST_ASSERT(jit->cache_key(source, options) != jit->cache_key(source, options.override_with({.optimize_level = "2"})));
        auto path = jit->compile_without_load("scale", source);
        scale(*jit.get(), deep_jit::Metal::load(path, jit->env), 2, offset);
        auto other = jit->compile("scale", source, {.fast_math = true, .extra_metal_flags = {"-DFACTOR=3"}});
        DJ_HOST_ASSERT(other != kernel);
        scale(*jit.get(), other, 3, offset);
        threadgroup(*jit.get());

        auto multiple = read("kernels/multiple.metal");
        auto library = jit->compile_without_load("multiple", multiple);
        DJ_HOST_ASSERT(fs::is_regular_file(library / "kernel.metallib"));
        expect_error("exactly one kernel", [&] { jit->compile("multiple", multiple); });
        expect_error("consecutive Metal buffer", [&] {
            jit->compile("gap", "kernel void gap(device int* x [[buffer(1)]]) { x[0] = 1; }");
        });
        expect_error("command failed", [&] { jit->compile("broken", "kernel void invalid("); });
    }
    std::cout << "Metal " << mode << " OK\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
