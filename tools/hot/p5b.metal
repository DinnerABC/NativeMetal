// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

vertex float4 boundsVS(uint v [[vertex_id]]) {
    uint i = v % 3;
    float z = v < 3 ? .2f : (v < 6 ? .5f : .8f);
    return float4(i == 1 ? 3.f : -1.f, i == 2 ? 3.f : -1.f, z, 1.f);
}
fragment float4 blueFS() { return float4(0,0,1,1); }
fragment float4 redFS() { return float4(1,0,0,1); }
fragment float4 greenFS() { return float4(0,1,0,1); }

kernel void exactRead(texture2d<uint, access::read> src [[texture(0)]],
                      device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = src.read(uint2(i % 48, i / 48)).x;
}
