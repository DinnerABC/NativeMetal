#include <metal_stdlib>
using namespace metal;
vertex float4 screen(uint i [[vertex_id]]) {
    return float4(i == 1 ? 3.f : -1.f, i == 2 ? 3.f : -1.f, 0, 1);
}
struct Quad {
    half4 a [[color(0)]];
    half4 b [[color(1)]];
    half4 c [[color(2)]];
    half4 d [[color(3)]];
};
fragment Quad mrt(float4 p [[position]]) {
    half2 uv = half2(p.xy / 192.f);
    return {half4(uv,0,1), half4(uv,1,1), half4(1,uv,1), half4(0,uv,1)};
}
struct Pair { half4 a [[color(0)]]; half4 b [[color(1)]]; };
fragment Pair split(float4 p [[position]]) {
    half4 c = half4(half2(p.xy / 192.f), p.x < 96 ? 0.25h : 0.75h, 1);
    return {c,c};
}
fragment half4 mip(float4 p [[position]], texture2d<half> t [[texture(0)]]) {
    constexpr sampler s(coord::normalized, filter::nearest, mip_filter::nearest);
    return t.sample(s, p.xy / 192.f, level(floor(p.x / 32.f)));
}
fragment half4 edge(float4 p [[position]]) {
    half2 uv = half2(p.xy / 96.f - 1.f);
    half3 n = normalize(half3(uv, 0.015625h));
    half spec = pow(max(n.z, 0.0h), 8.0h) * 256.0h;
    return half4(n.xy, spec, p.x < 96 ? 0.00006103515625h : 65504.h);
}
kernel void tick(device uint *buf [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    buf[i] = i + 17;
}

fragment half4 accumulate(half4 previous [[color(0)]]) {
    return previous + half4(0.125h, 0.25h, 0.0625h, 0.25h);
}
fragment half4 mark_depth() { return half4(1,0,0,1); }
fragment half4 verify_depth() { return half4(0,1,0,1); }
