// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
kernel void putTiles(texture2d<float,access::write> image [[texture(0)]],
                     constant uint &height [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    uint2 p=uint2((i%4)*256+7,(i/4)*height+1);
    image.write(float4(1.0f),p-uint2(7,0));
    image.write(float4(float(25+i)/255.0f,0.25f,0.5f,1.0f),p);
}
kernel void getTiles(texture2d<float,access::read> image [[texture(0)]],
                     constant uint &height [[buffer(0)]], device uint *out [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    uint2 p=uint2((i%4)*256+7,(i/4)*height+1);
    auto v=image.sparse_read(p);
    auto c=v.value();
    out[i]=uint(c.r*255.0f+0.5f)+256u*uint(c.a)+512u*uint(v.resident());
}
struct Link { device uint *ptr; };
kernel void indirectAccess(constant Link &link [[buffer(0)]], device uint *out [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    uint k=i+4096-16;
    out[i]=link.ptr[k];
    link.ptr[k]=i+71;
}
struct Pixel { float4 pos [[position]]; float val [[flat]]; };
vertex Pixel vsAccess(uint id [[vertex_id]], device const uint *src [[buffer(0)]]) {
    float2 p=float2(id==1?3.0f:-1.0f,id==2?3.0f:-1.0f);
    return {float4(p,0.0f,1.0f),float(src[4096]+src[4080])};
}
fragment float4 fsAccess(Pixel p [[stage_in]], device uint *data [[buffer(0)]]) {
    uint i=uint(p.pos.x);
    uint r=data[4096+i];
    data[4096+i]=121;
    data[32+i]=r+uint(p.val);
    return float4(p.val/255.0f,float(r),0.0f,1.0f);
}

kernel void filterTiles(texture2d<float,access::sample> image [[texture(0)]],
                        device uint *out [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    constexpr sampler nearest(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler bilinear(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = float2(511.5f+0.5f*i,1.5f)/float2(1024,32);
    auto a=image.sparse_sample(nearest,uv,level(0.0f));
    auto b=image.sparse_sample(bilinear,uv,level(0.0f));
    out[i]=uint(a.value().r*255.0f+0.5f)+512u*uint(a.resident());
    out[i+3]=uint(b.value().r*255.0f+0.5f)+512u*uint(b.resident());
}
