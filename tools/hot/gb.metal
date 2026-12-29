// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "AAPLGBuffer.metal"
#include "AAPLDirectionalLight.metal"
float4 full(uint i){return float4(i==1?3.f:-1.f,i==2?3.f:-1.f,0.5f,1.f);}
vertex ColorInOut gbVertex(uint i [[vertex_id]]) {
 ColorInOut v={};v.position=full(i);v.eye_position=float3(0,0,2);
 v.tex_coord=float2(.5f);v.shadow_uv=float2(.5f);
 v.shadow_depth=half(.5f+.25f*v.position.x);
 v.tangent=half3(1,0,0);v.bitangent=half3(0,-1,0);v.normal=half3(0,0,1);
 return v;
}
vertex QuadInOut sunVertex(uint i [[vertex_id]]) {
 QuadInOut v={};v.position=full(i);v.eye_position=float3(0,0,2);return v;
}
fragment half4 edge(uint s [[sample_id]]) {
 return half4(half(s)*.25h,1.h,.5h,.5h);
}
kernel void writeGroups(device uint *args [[buffer(0)]]) {
    args[4]=16;args[5]=1;args[6]=1;
}
kernel void writeGrid(device uint *args [[buffer(0)]]) {
 args[4]=17;args[5]=5;args[6]=3;args[7]=8;args[8]=2;args[9]=2;
}
kernel void gridCheck(device uint *out [[buffer(0)]],uint3 pos [[thread_position_in_grid]]) {
 out[pos.x+24*(pos.y+6*pos.z)]=1+pos.x+100*pos.y+10000*pos.z;
}
fragment half4 mipFeedback(texture2d<half> t [[texture(0)]]) {
 constexpr sampler s(coord::normalized,filter::linear,mip_filter::nearest,lod_clamp(0.f,0.f));
 return t.sample(s,float2(.5f),level(0.f))+half4(.125h,0.h,0.h,0.h);
}
kernel void pcfCheck(depth2d<float> depth [[texture(0)]],device float4 *out [[buffer(0)]],uint i [[thread_position_in_grid]]){
 constexpr sampler lt(coord::normalized,filter::linear,address::clamp_to_edge,compare_func::less);
 constexpr sampler gt(coord::normalized,filter::linear,address::clamp_to_edge,compare_func::greater);
 float2 p=float2((float(i)+.5f)/8.f,.5f);
 out[i]=float4(depth.sample_compare(lt,p,.5f),depth.sample_compare(gt,p,.5f),
               depth.sample_compare(lt,p,.25f),depth.sample_compare(gt,p,.75f));
}
kernel void normalCheck(texture2d<float> normal [[texture(0)]],device float4 *out [[buffer(0)]],uint i [[thread_position_in_grid]]){
 constexpr sampler s(coord::normalized,filter::linear,address::clamp_to_edge);
 float2 xy=normal.sample(s,float2((float(i)+.5f)/4.f,.5f),level(0.f)).xy*2.f-1.f;
 out[i]=float4(xy,sqrt(saturate(1.f-dot(xy,xy))),1.f);
}
kernel void lodCheck(texture2d<float> image [[texture(0)]],sampler sam [[sampler(0)]],device float4 *out [[buffer(0)]],uint i [[thread_position_in_grid]]){
 out[i]=image.sample(sam,float2(.5f),level(float(i)*.5f));
}
fragment half4 clampFragment(texture2d<half> tex [[texture(0)]],sampler s [[sampler(0)]]) {
 return tex.sample(s,float2(.5f),level(0.f));
}
fragment half4 blendFeedback(half4 old [[color(0), raster_order_group(0)]]) {
 return old.yzxw*half4(.5h,.5h,.5h,1.h)+half4(.125h,.25h,.375h,0.h);
}
