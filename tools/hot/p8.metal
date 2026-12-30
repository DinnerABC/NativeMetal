#include <metal_stdlib>
using namespace metal;
vertex float4 triangle(uint v [[vertex_id]]) {
    return float4(v==1 ? 3.f : -1.f, v==2 ? 3.f : -1.f, .25f, 1);
}
struct Pattern { float z [[depth(any)]]; uint mask [[sample_mask]]; };
fragment Pattern samples(float4 p [[position]], constant uint &k [[buffer(0)]]) {
    // Reverse the order in every other 8-pixel stripe.
    float z = k==0 ? .5f : k==1 ? .125f : k==2 ? .875f : .25f;
    return { (uint(p.x)&8) ? 1.f-z : z, 1u<<k };
}
struct Point { float4 p [[position]]; uint instance [[flat]]; };
vertex Point halves(uint v [[vertex_id]], uint i [[instance_id]]) {
    return {float4(float(v&1)+float(i)-1.f,(v&2)?1.f:-1.f,.25f,1.f),i};
}
fragment float4 shade(Point in [[stage_in]]) {
    return in.instance ? float4(0,1,0,1) : float4(1,0,0,1);
}
