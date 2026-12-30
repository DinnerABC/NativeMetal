// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
kernel void p3compute(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint v = i + 1;
    for (uint j = 0; j < 512; ++j) v = (v ^ (v >> 7)) * 1664525u + 1013904223u;
    out[i] = v;
}
vertex float4 p3vertex(uint i [[vertex_id]]) {
    return float4(i == 1 ? 3.f : -1.f, i == 2 ? 3.f : -1.f, 0.f, 1.f);
}
fragment float4 p3fragment() { return float4(1.f, 0.5f, 0.f, 1.f); }
