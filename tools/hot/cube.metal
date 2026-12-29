#include "AAPLShaders.metal"
vertex ColorInOut cubeVertex(uint i [[vertex_id]]) {
    ColorInOut o={};
    o.position=float4(i==1?3.f:-1.f,i==2?3.f:-1.f,0.5f,1.f);
    o.texCoord=o.position.xy;
    o.normal=half3(0,0,1);
    return o;
}
fragment float4 cubeImplicit(ColorInOut in [[stage_in]], constant float4 &p [[buffer(3)]],
                            texturecube<half> cube [[texture(3)]],sampler sm [[sampler(1)]]) {
    float3 dir=p.xyz;
    float2 uv=in.texCoord*p.w;
    if(dir.x!=0) dir.yz=uv;
    else if(dir.y!=0) dir.xz=uv;
    else dir.xy=uv;
    return float4(cube.sample(sm,dir));
}
