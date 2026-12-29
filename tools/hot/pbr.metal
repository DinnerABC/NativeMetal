// Apple functions are extracted from the pinned Modern Rendering sample at test time.
#include <metal_stdlib>
using namespace metal;
#include "lighting.inc"
vertex float4 surfaceVertex(uint i [[vertex_id]]) {
    return float4(i==1?3.f:-1.f,i==2?3.f:-1.f,0.5f,1);
}
struct Lighting {
    half4 normalShadow [[color(0)]];
    half4 direct [[color(1)]];
    half4 ambient [[color(2)]];
    half4 display [[color(3)]];
};
fragment Lighting surfaceFragment(float4 pos [[position]],
    texture2d<half> normalMap [[texture(0)]], texture2d<half> base [[texture(1)]],
    texturecube<half> env [[texture(2)]],texture2d<half> lut [[texture(3)]],
    depth2d<float> shadowMap [[texture(4)]]) {
    constexpr sampler linearSampler(filter::linear,address::clamp_to_edge);
    constexpr sampler cmp(filter::linear,address::clamp_to_edge,compare_func::less);
    uint i=uint(pos.x), j=uint(pos.y);
    float2 uv=pos.xy/float2(16,4);
    half4 normal_sample=normalMap.sample(linearSampler,uv);
    half3 tangent_normal=normalize(normal_sample.xyz*2.0h-1.0h);
    half3 t=half3(0.8h,0.6h,0);
    half3 b=half3(-0.6h,0.8h,0);
    half3 n=normalize(tangent_normal.x*t+tangent_normal.y*b+half3(0,0,tangent_normal.z));
    half3 color=base.sample(linearSampler,uv).rgb;
    half metal=half(i&3u)/3.h;
    AAPLPixelSurfaceData s={};
    s.normal=n; s.F0=mix(half3(.04h),color,metal);
    s.albedo=color*(1.h-metal);s.roughness=half((i>>2)+1)*.25h;
    s.emissive=half3(.002h,.004h,.001h);
    half3 view=normalize(half3(half(j)*.35h,0,1.h-half(j)*.28h));
    half3 light=normalize(half3(-.35h,.2h,.95h));
    half shadow=half(shadowMap.sample_compare(cmp,uv,j==2?.75f:.25f));
    half3 direct=evaluateBRDF(s,view,light)*half3(3,2,1)*shadow;
    half3 ambient=IBL(s,env,lut,view,.6f,.8f);
    half ao=half(.4f+.6f*uv.y);
    half3 hdr=(direct+ambient)*ao+s.emissive;
    return {half4(n,shadow),half4(direct,s.roughness),half4(ambient,metal),
            half4(hdr/(1.0h+hdr),ao)};
}
