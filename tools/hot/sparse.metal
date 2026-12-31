// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

// Span the final 16 words of one mapped tile and the first 16 of the next.
kernel void sparseExchange(device uint *data [[buffer(0)]],
                           device uint *results [[buffer(1)]],
                           constant uint2 &params [[buffer(2)]],
                           uint t [[thread_position_in_grid]]) {
    uint index = params.x + t;
    results[t] = data[index];
    data[index] = params.y + t;
}
