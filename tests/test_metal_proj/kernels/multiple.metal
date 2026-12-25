kernel void first(device int* x [[buffer(0)]]) { x[0] = 1; }
kernel void second(device int* x [[buffer(0)]]) { x[0] = 2; }
