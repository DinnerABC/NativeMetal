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

kernel void writeTile(texture2d<float,access::write> dst [[texture(0)]],
                      uint t [[thread_position_in_grid]]) {
    dst.write(float4(float(t+1)/255.0f,0.0f,1.0f,1.0f),uint2(t,17));
}
kernel void readTile(texture2d<float,access::read> src [[texture(0)]],
                     device uint *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    out[t]=uint(src.read(uint2(t,33)).r*255.0f+0.5f);
}
