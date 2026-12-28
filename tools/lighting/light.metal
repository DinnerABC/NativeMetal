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

// Exercise the same scaled integer rounding sequence as the candidate lowering
// on devices still running the previous compiler.
fragment float4 gridBits(V v [[stage_in]]) {
    float2 a=v.p.xy*float(0.000001h);
    float2 u=rint(abs(a)*0x1p24f);
    ushort2 bits=ushort2(u)|ushort2(as_type<uint2>(a)>>16 & 0x8000u);
    return float4(float2(bits),rint(v.p.xy*17));
}
fragment float4 gridEdge(V v [[stage_in]]) {
    float2 u=rint(v.p.xy*float(0.000001h)*0x1p24f)*0x1p-24f;
    half r=half(u.x/u.y);
    return float4(smoothstep(.96h,1.04h,r),step(1.125h,r),step(.875h,r),1);
}
fragment float4 rop(V v [[stage_in]]) {
    float x=v.p.x;
    return float4(1+x*0x1p-10f,x*0x1p-24f,-x*0x1p-24f,65504.f+x*2);
}
struct G { float4 normal [[color(0)]]; float4 material [[color(1)]]; };
fragment G gbuffer(V v [[stage_in]]) {
    float2 uv=v.p.xy/32.f;
    float3 n=normalize(float3(v.n.xy*1.3,1));
    float3 t=normalize(cross(float3(0,1,0),n));
    float3 b=cross(n,t);
    float3 local=normalize(float3(.2*sin(uv.x*18),.1*cos(uv.y*14),1));
    return {float4(normalize(float3x3(t,b,n)*local),.2+.6*uv.y),float4(.2+uv.x*.6,.24,.09,uv.x)};
}
fragment float4 cloth(V v [[stage_in]], texture2d<float> nt [[texture(0)]],
                      texture2d<float> mt [[texture(1)]]) {
    float4 g=nt.read(uint2(v.p.xy)), m=mt.read(uint2(v.p.xy));
    float3 n=normalize(g.xyz), l=normalize(float3(-.55,.62,.8)), eye=float3(0,0,1);
    float3 h=normalize(l+eye);
    float nl=saturate(dot(n,l)), nv=saturate(n.z), nh=saturate(dot(n,h));
    float a=g.w*g.w, a2=a*a, k=(g.w+1)*(g.w+1)/8;
    float den=nh*nh*(a2-1)+1;
    float d=a2/(3.14159265*den*den);
    float vis=0.25/((nl*(1-k)+k)*(nv*(1-k)+k));
    float3 f0=mix(float3(.04),m.rgb,m.w);
    float3 f=f0+(1-f0)*powr(1-h.z,5.f);
    float3 diff=(1-m.w)*(1-f)*m.rgb/3.14159265;
    float3 rim=float3(.25,.45,.8)*powr(1-nv,3.f);
    return float4((diff+d*f*vis)*nl*5+m.rgb*.18+rim,1);
}
fragment float4 bloom(V v [[stage_in]], texture2d<float> hdr [[texture(0)]]) {
    float3 sum=0;
    int2 xy=int2(v.p.xy);
    for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++)
        sum+=max(hdr.read(uint2(clamp(xy+int2(x,y),0,31))).xyz-1.f,0.f);
    float3 c=hdr.read(uint2(xy)).xyz+sum/9;
    return float4(c/(1+c),1);
}
fragment float4 feedback(V v [[stage_in]], float4 old [[color(0)]]) {
    return float4(old.rgb*.5+float3(v.p.xy/64,.25),1);
}
