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
