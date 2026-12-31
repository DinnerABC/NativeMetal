// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
kernel void tileCounts(device uint *out [[buffer(0)]], uint2 g [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]]) {
    if (g.x<4 && g.y<3 && t<16) out[(g.y*4+g.x)*16+t]=(g.y*4+g.x)*16+t+1;
}

kernel void tileExchange(device uint *out [[buffer(0)]], uint2 g [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]], threadgroup uint *shared [[threadgroup(0)]]) {
    uint base=(g.y*4+g.x)*16;
    shared[t]=base+16-t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[base+t]=shared[15-t];
}
