#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>

#include <Metal/Metal.hpp>

#include <deep_jit/utils/exception.hpp>

namespace deep_jit::metal::driver {

inline const char* error_message(NS::Error* error) {
    return error ? error->localizedDescription()->utf8String() : "unknown Metal error";
}

inline NS::SharedPtr<MTL::Function> load_function(MTL::Device* device, const std::string& data) {
    auto bytes = dispatch_data_create(data.data(), data.size(), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    DJ_HOST_ASSERT(bytes, "failed to allocate Metal library data");
    NS::Error* error = nullptr;
    auto library = NS::TransferPtr(device->newLibrary(bytes, &error));
    dispatch_release(bytes);
    DJ_HOST_ASSERT(library, "failed to load Metal library: {}", error_message(error));

    auto names = library->functionNames();
    DJ_HOST_ASSERT(names and names->count() == 1, "expected exactly one kernel in Metal library");
    auto function = NS::TransferPtr(library->newFunction(names->object<NS::String>(0)));
    DJ_HOST_ASSERT(function and function->functionType() == MTL::FunctionTypeKernel,
                   "expected a Metal compute kernel");
    return function;
}

// The encoder copies inline data during setBytes. Buffers stay on the GPU.
struct Argument {
    const MTL::Buffer* buffer;
    const void* bytes;
    size_t size;
};

template <typename T>
Argument argument(const T& value) {
    if constexpr (std::is_convertible_v<T, const MTL::Buffer*>)
        return {value, nullptr, 0};
    else if constexpr (std::is_same_v<T, NS::SharedPtr<MTL::Buffer>>)
        return {value.get(), nullptr, 0};
    else {
        static_assert(std::is_trivially_copyable_v<T> and not std::is_pointer_v<T>,
                      "pass an MTL::Buffer* or a trivially copyable value");
        static_assert(sizeof(T) <= 4096, "pass large Metal arguments in an MTL::Buffer");
        return {nullptr, std::addressof(value), sizeof(T)};
    }
}

}  // namespace deep_jit::metal::driver
