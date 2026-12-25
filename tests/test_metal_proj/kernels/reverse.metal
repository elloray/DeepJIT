#include <metal_stdlib>
using namespace metal;

kernel void reverse(device uint* out [[buffer(0)]],
                    threadgroup uint* scratch [[threadgroup(0)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    uint base = (group.x + group.y * 4) * 16;
    scratch[tid] = base + tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[base + tid] = scratch[15 - tid];
}
