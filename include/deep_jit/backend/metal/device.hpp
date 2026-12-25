#pragma once

#include <Metal/Metal.hpp>

#include <deep_jit/utils/exception.hpp>

namespace deep_jit::metal {

// The macOS default GPU is shared by buffer allocation, pipeline creation
// and dispatch. Compiling a library does not require opening the device.
struct Device {
    static MTL::Device* get() {
        static const auto device = [] {
            auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
            return NS::TransferPtr(MTL::CreateSystemDefaultDevice());
        }();
        DJ_HOST_ASSERT(device, "no default Metal device");
        return device.get();
    }

    static MTL::CommandQueue* get_queue() {
        static const auto queue = NS::TransferPtr(get()->newCommandQueue());
        DJ_HOST_ASSERT(queue, "failed to create Metal command queue");
        return queue.get();
    }
};

}  // namespace deep_jit::metal
