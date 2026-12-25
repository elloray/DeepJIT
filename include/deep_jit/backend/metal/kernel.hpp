#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include <deep_jit/backend/metal/device.hpp>
#include <deep_jit/backend/metal/driver.hpp>
#include <deep_jit/backend/metal/options.hpp>
#include <deep_jit/utils/executor.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/gil.hpp>

namespace deep_jit::metal {

class Kernel {
    struct Binding {
        size_t size;
        bool inline_data;
    };

    NS::SharedPtr<MTL::ComputePipelineState> pipeline;
    std::vector<Binding> buffers;
    bool dynamic_memory = false;

    void read_bindings(const MTL::ComputePipelineReflection* reflection) {
        auto bindings = reflection->bindings();
        // Shader arguments may be declared in a different order than their
        // buffer slots. Collect by index, then reject gaps.
        size_t count = 0;
        for (size_t i = 0; i < bindings->count(); ++i) {
            auto arg = bindings->object<MTL::Binding>(i);
            if (arg->type() == MTL::BindingTypeThreadgroupMemory) {
                DJ_HOST_ASSERT(arg->index() == 0, "only threadgroup(0) is supported");
                dynamic_memory = arg->isUsed();
                continue;
            }
            DJ_HOST_ASSERT(arg->type() == MTL::BindingTypeBuffer, "expected Metal buffer arguments");
            auto buffer = static_cast<MTL::BufferBinding*>(arg);
            if (buffers.size() <= arg->index())
                buffers.resize(arg->index() + 1);
            buffers[arg->index()] = {buffer->bufferDataSize(), buffer->access() == MTL::BindingAccessReadOnly and
                                                              buffer->bufferDataType() != MTL::DataTypePointer};
            ++count;
        }
        DJ_HOST_ASSERT(buffers.size() == count, "expected consecutive Metal buffer indices starting at zero");
    }

    void validate(const LaunchOptions& options, std::span<const driver::Argument> args) const {
        DJ_HOST_ASSERT(options.grid_dim and options.block_dim, "Metal grid and block dimensions must be specified");
        const auto grid = *options.grid_dim, block = *options.block_dim;
        const auto limit = pipeline->device()->maxThreadsPerThreadgroup();
        const auto max_threads = pipeline->maxTotalThreadsPerThreadgroup();
        DJ_HOST_ASSERT(grid.width and grid.height and grid.depth, "Metal grid dimensions must be positive");
        DJ_HOST_ASSERT(block.width and block.height and block.depth and
                       block.width <= limit.width and block.height <= limit.height and block.depth <= limit.depth and
                       block.width <= max_threads / block.height / block.depth, "invalid Metal threadgroup size");
        constexpr auto max_index = std::numeric_limits<uint32_t>::max();
        DJ_HOST_ASSERT(grid.width <= max_index / block.width and grid.height <= max_index / block.height and
                       grid.depth <= max_index / block.depth, "Metal grid exceeds 32-bit thread coordinates");
        const int bytes = options.num_smem_bytes.value_or(0);
        DJ_HOST_ASSERT(bytes >= 0 and bytes % 16 == 0 and (bytes > 0) == dynamic_memory and
                       bytes + pipeline->staticThreadgroupMemoryLength() <= pipeline->device()->maxThreadgroupMemoryLength(),
                       "invalid Metal threadgroup memory size: {}", bytes);
        DJ_HOST_ASSERT(args.size() == buffers.size(), "expected {} Metal arguments, got {}", buffers.size(), args.size());
        for (size_t i = 0; i < args.size(); ++i) {
            const auto& arg = args[i];
            if (arg.bytes) {
                DJ_HOST_ASSERT(buffers[i].inline_data and arg.size == buffers[i].size,
                               "invalid inline argument at Metal buffer {}", i);
            } else {
                DJ_HOST_ASSERT(arg.buffer and arg.buffer->device() == pipeline->device() and arg.buffer->length() >= buffers[i].size,
                               "invalid Metal buffer {}", i);
            }
        }
    }

public:
    [[nodiscard]] static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env& env) {
        [[maybe_unused]] GilScopedRelease gil_release;
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        const auto path = dir / "kernel.metallib";
        const bool debug = env.get<bool>("JIT_DEBUG", false);
        if (debug)
            std::fputs(std::format("Loading Metal library: {}\n", path.string()).c_str(), stdout);
        const auto start = std::chrono::steady_clock::now();
        auto data = run_in_iothread([path] {
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(path), "missing Metal library: {}", path.string());
            return read_bytes(path);
        });

        auto device = Device::get();
        auto function = driver::load_function(device, data);
        NS::Error* error = nullptr;
        MTL::ComputePipelineReflection* reflection = nullptr;
        auto kernel = std::make_shared<Kernel>();
        kernel->pipeline = NS::TransferPtr(device->newComputePipelineState(
            function.get(), MTL::PipelineOptionBindingInfo, &reflection, &error));
        DJ_HOST_ASSERT(kernel->pipeline and reflection, "failed to create Metal pipeline: {}", driver::error_message(error));
        kernel->read_bindings(reflection);
        if (debug or env.get<bool>("JIT_PRINT_LOAD_TIME", false)) {
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            std::fputs(std::format("Load time ({}): {:.2f} ms\n", dir.string(), elapsed.count()).c_str(), stdout);
        }
        return kernel;
    }

    template <typename... Args>
    void launch(const LaunchOptions& options, const Args&... args) const {
        [[maybe_unused]] GilScopedRelease gil_release;
        auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
        const std::array<driver::Argument, sizeof...(Args)> values{driver::argument(args)...};
        validate(options, values);

        auto encoder = options.encoder.value_or(nullptr);
        MTL::CommandBuffer* command = nullptr;
        if (encoder) {
            DJ_HOST_ASSERT(encoder->device() == pipeline->device(), "Metal encoder belongs to a different device");
        } else {
            command = Device::get_queue()->commandBuffer();
            DJ_HOST_ASSERT(command, "failed to create Metal command buffer");
            encoder = command->computeCommandEncoder();
            DJ_HOST_ASSERT(encoder, "failed to create Metal command encoder");
        }
        encoder->setComputePipelineState(pipeline.get());
        for (size_t i = 0; i < values.size(); ++i) {
            const auto& value = values[i];
            if (value.buffer)
                encoder->setBuffer(value.buffer, 0, i);
            else
                encoder->setBytes(value.bytes, value.size, i);
        }
        if (dynamic_memory)
            encoder->setThreadgroupMemoryLength(*options.num_smem_bytes, 0);
        encoder->dispatchThreadgroups(*options.grid_dim, *options.block_dim);
        if (command) {
            encoder->endEncoding();
            command->commit();
            command->waitUntilCompleted();
            DJ_HOST_ASSERT(command->status() == MTL::CommandBufferStatusCompleted,
                           "Metal dispatch failed: {}", driver::error_message(command->error()));
        }
    }
};

}  // namespace deep_jit::metal
