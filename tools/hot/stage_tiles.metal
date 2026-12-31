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

struct TileSample { uint2 pair; };
kernel void tileImage(imageblock<TileSample,imageblock_layout_explicit> ib,
                      device uint *out [[buffer(0)]], uint2 g [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
    uint base=(g.y*4+g.x)*16;
    ib.data(ushort2(t,15))->pair=uint2(base+16-t,0x5a);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    uint2 data=ib.data(ushort2(15-t,15))->pair;
    out[base+t]=data.y==0x5a ? data.x : 0;
}

// The same color texture is stored by the previous fragment stage,
// transformed here, then loaded by a subsequent draw.
kernel void tileAttachment(texture2d<float,access::read_write> color [[texture(0)]],
                           uint2 xy [[thread_position_in_grid]]) {
    float4 c=color.read(xy);
    color.write(float4(c.g,0,c.r,1),xy);
}
struct Pixel { float4 rgba [[color(0)]]; };
kernel void tileImplicit(imageblock<Pixel,imageblock_layout_implicit> ib, ushort2 xy [[thread_position_in_threadgroup]]) {
    Pixel v=ib.read(xy);
    v.rgba=float4(v.rgba.g,0,v.rgba.r,1);
    ib.write(v,xy);
}
