// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Metal 4 exposes ulong max/min, but no ulong fetch_add. Each ticket
// contributes the same 64-bit delta. Publish the cumulative sum atomically.
kernel void count64(device atomic_uint *tickets [[buffer(0)]],
                    device atomic_ulong *counter [[buffer(1)]]) {
    uint ticket = atomic_fetch_add_explicit(tickets, 1u, memory_order_relaxed);
    atomic_max_explicit(counter, (ulong(ticket)+1) * 0x100000001ul, memory_order_relaxed);
}

template<class T> inline void p6matrix(device T *data) {
    simdgroup_matrix<T,8,8> a,b,c,d;
    simdgroup_load(a,data,8);
    simdgroup_load(b,data+64,8);
    simdgroup_load(c,data+128,8);
    simdgroup_multiply_accumulate(d,a,b,c);
    simdgroup_store(d,data+192,8);
}
kernel void mat16(device half *p [[buffer(0)]]) { p6matrix(p); }
kernel void mat32(device float *p [[buffer(0)]]) { p6matrix(p); }

constant uint variant [[function_constant(0)]];
kernel void batch(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = i * 17 + variant;
}

[[visible]] uint plus(uint x) { return x + 13; }
[[visible]] uint triple(uint x) { return x * 3; }
using Op = uint(uint);
struct Resources {
    array<texture2d<uint,access::read>,2> tex [[id(0)]];
    array<device uint *,2> buf [[id(2)]];
};
kernel void indexed(constant Resources &r [[buffer(0)]], device uint *out [[buffer(1)]],
                    visible_function_table<Op> f [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint x = r.tex[i&1].read(uint2(0)).x + r.buf[(i>>1)&1][0] + i;
    out[i] = f[(i>>2)&1](x);
}

kernel void inverseRate(constant rasterization_rate_map_data &data [[buffer(0)]],
                        device const float2 *src [[buffer(1)]],
                        device float2 *dst [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder decoder(data);
    dst[i] = decoder.map_physical_to_screen_coordinates(src[i], 0);
}
struct V {float4 p [[position]];};
struct Payload {float dx;};
[[object]] void emitObject(object_data Payload &payload [[payload]],mesh_grid_properties grid,
  uint g [[threadgroup_position_in_grid]], constant float *offsets [[buffer(0)]]) {
 payload.dx=offsets[g]; grid.set_threadgroups_per_grid(uint3(1));
}
[[mesh]] void emitMesh(const object_data Payload &payload [[payload]],metal::mesh<V,void,3,1,topology::triangle> out) {
  out.set_vertex(0,V{float4(payload.dx-1,-1,0,1)});
  out.set_vertex(1,V{float4(payload.dx+1,-1,0,1)});
  out.set_vertex(2,V{float4(payload.dx,1,0,1)});
  out.set_index(0,0); out.set_index(1,1); out.set_index(2,2);
  out.set_primitive_count(1);
}
fragment float4 meshSolid() { return float4(1,0,0,1); }

// Independent mesh stage. Three lanes emit an indexed triangle, and the
// caller can cull it by setting the primitive count to zero.
[[mesh]] void standaloneMesh(constant float *control [[buffer(0)]],
                            uint i [[thread_index_in_threadgroup]],
                            metal::mesh<V,void,3,1,topology::triangle> out) {
    if (i<3) {
        float x=i==0 ? -1.f : (i==1 ? 1.f : 0.f);
        out.set_vertex(i,V{float4(control[0]+x,i==2?1.f:-1.f,0.f,1.f)});
        out.set_index(i,uchar(i));
        if (i==0) out.set_primitive_count(control[1]>0.f ? 1u : 0u);
    }
}
