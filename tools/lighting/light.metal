// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float3 n; };
vertex V tri(uint i [[vertex_id]]) {
    float2 xy=float2((i<<1)&2,i&2)*2-1;
    return {float4(xy,0,1),float3(xy,0.45)};
}
fragment float4 varying(V v [[stage_in]]) { return float4(v.n,1); }
fragment float4 rim(V v [[stage_in]]) {
    float3 n=normalize(v.n);
    float l=saturate(dot(n,normalize(float3(-.3,.7,.6))));
    return float4(l,n.z,powr(1-n.z,5.f),1);
}
fragment float4 halfRim(V v [[stage_in]]) {
    half3 n=normalize(half3(v.n));
    half l=saturate(dot(n,normalize(half3(-.3,.7,.6))));
    return float4(l,n.z,powr(1.h-n.z,5.h),1);
}
fragment float4 div16(V v [[stage_in]]) {
    half a=half(v.p.x)*0.000001h,b=half(v.p.y)*0.000001h;
    return float4(a,b,a/b,1);
}
fragment float4 deriv(V v [[stage_in]]) {
    half2 n=half2(v.n.xy);
    return float4(float2(dfdx(n))*16,float2(dfdy(n))*16);
}
fragment float4 tangent(V v [[stage_in]]) {
    float3 n=normalize(v.n);
    return float4(normalize(cross(dfdx(n),dfdy(n))),1);
}
fragment float4 bones(V v [[stage_in]],constant float4 *m [[buffer(0)]]) {
    return float4(normalize(m[0].xyz*v.n.x+m[1].xyz*v.n.y+m[2].xyz*v.n.z),1);
}
fragment float4 mul32(V v [[stage_in]]) {
    uint u=(uint(v.p.x)+uint(v.p.y)*32+0x12700001u)*37u;
    return float4(uint4(u)>>uint4(0,8,16,24)&255u)/255;
}
constexpr sampler point(coord::normalized, filter::nearest, mip_filter::nearest);
fragment float4 sampleMap(V v [[stage_in]], texture2d<float> t [[texture(0)]]) {
    return t.sample(point,v.p.xy/32,level(0));
}
fragment float4 normalMap(V v [[stage_in]], texture2d<float> t [[texture(0)]]) {
    float2 n=t.sample(point,v.p.xy/32,level(0)).xy*2-1;
    return float4(n,sqrt(saturate(1-dot(n,n))),1);
}
fragment float4 ibl(V v [[stage_in]], texturecube<float> t [[texture(0)]]) {
    return t.sample(point,normalize(v.n),level(v.p.x<16?0.f:1.f));
}
struct Args { texture2d<float> tex [[id(0)]]; constant float4 *buf [[id(1)]]; };
fragment float4 indirect(V v [[stage_in]],constant Args &a [[buffer(0)]]) {
    return a.tex.sample(point,v.p.xy/32,level(0))+a.buf[uint(v.p.y)%3];
}
fragment float4 iblOffset(V v [[stage_in]], texturecube<float> t [[texture(0)]]) {
    return t.sample(point,normalize(v.n+float3(.007,0,0)),level(v.p.x<16?0.f:1.f));
}
fragment float4 divNormal(V v [[stage_in]]) {
    half a=half(v.p.x)*0.125h,b=half(v.p.y)*0.125h;
    return float4(a,b,a/b,1);
}
fragment float4 divWide(V v [[stage_in]]) {
    float a=v.p.x*float(0.000001h),b=v.p.y*float(0.000001h);
    return float4(a,b,a/b,1);
}
fragment float4 edge16(V v [[stage_in]]) {
    half a=half(v.p.x)*0.000001h,b=half(v.p.y)*0.000001h;
    half r=a/b;
    return float4(smoothstep(.96h,1.04h,r),step(1.125h,r),step(.875h,r),1);
}
fragment float4 edgeNormal(V v [[stage_in]]) {
    half r=half(v.p.x)/half(v.p.y);
    return float4(smoothstep(.96h,1.04h,r),step(1.125h,r),step(.875h,r),1);
}
fragment float4 shadow(V v [[stage_in]], depth2d<float> t [[texture(0)]]) {
    constexpr sampler s(filter::nearest,compare_func::less);
    return float4(t.sample_compare(s,v.p.xy/32,v.p.x/32),0,0,1);
}
// Half constant 0.000001h has 17 subnormal units. Pixel centers are half integers.
// Return exact half encodings as small integers to avoid RGBA16F store ambiguity.
fragment float4 rounding(V v [[stage_in]]) {
    half a=half(v.p.x)*0.000001h,b=half(v.p.y)*0.000001h;
    return float4(as_type<ushort>(a),as_type<ushort>(b),rint(v.p.x*17),rint(v.p.y*17));
}
fragment float4 edgeRef(V v [[stage_in]]) {
    float r=rint(v.p.x*17)/rint(v.p.y*17);
    return float4(smoothstep(.96f,1.04f,r),step(1.125f,r),step(.875f,r),1);
}
fragment float4 bitsNormal(V v [[stage_in]]) {
    half a=half(v.p.x)*0.125h;
    ushort bits=as_type<ushort>(a);
    return float4(bits&255u,bits>>8,a,1);
}
fragment float4 bitsDirect(V v [[stage_in]]) {
    ushort u=ushort(rint(v.p.x*17));
    half a=as_type<half>(u);
    return float4(float(a)*16777216.f,u,v.p.y,1);
}
