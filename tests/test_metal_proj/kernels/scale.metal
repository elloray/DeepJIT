#include <metal_stdlib>
#include <test_metal/offset.h>
using namespace metal;

#ifndef FACTOR
#define FACTOR 2
#endif

// Signature order differs from binding order.
kernel void scale(device const float* input [[buffer(1)]],
                  device float* output [[buffer(0)]],
                  constant uint& count [[buffer(2)]],
                  uint index [[thread_position_in_grid]]) {
    if (index < count)
        output[index] = input[index] * FACTOR + OFFSET;
}
