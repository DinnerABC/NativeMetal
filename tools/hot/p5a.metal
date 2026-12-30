// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
[[visible]] uint p5aVisible(uint x) { return 3u*x + 7u; }
kernel void p5aCompute(device uint *values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    values[i] = p5aVisible(i);
}
vertex float4 p5aVertex(uint i [[vertex_id]]) {
    return float4(i == 1 ? 3.f : -1.f, i == 2 ? 3.f : -1.f, 0.f, 1.f);
}
fragment float4 p5aFragment() { return float4(p5aVisible(0u) == 7u ? 1.f : 0.f,0.f,1.f,1.f); }
