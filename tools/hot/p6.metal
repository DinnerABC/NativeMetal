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
kernel void forwardRate(constant rasterization_rate_map_data &data [[buffer(0)]],
                        device const float2 *src [[buffer(1)]],
                        device float2 *dst [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder decoder(data);
    dst[i] = decoder.map_screen_to_physical_coordinates(src[i], 0);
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

struct GridVertex {
    float4 pos [[position]];
    float2 uv [[user(texcoord0)]];
    half3 tint;
    uint mask [[flat]];
};
[[object]] void gridObject(object_data Payload &payload [[payload]], mesh_grid_properties grid,
                           uint3 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                           threadgroup uint *shared [[threadgroup(0)]]) {
    shared[i]=g.x+2*g.y+i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!i) {
        payload.dx=float(shared[1]-1);
        grid.set_threadgroups_per_grid(uint3(2,1,1));
    }
}
[[mesh]] void gridMesh(const object_data Payload &payload [[payload]],
                       metal::mesh<GridVertex,void,4,2,topology::triangle> out,
                       uint3 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
    uint row=uint(payload.dx)+g.y;
    float2 uv=float2(i&1,i>>1);
    float2 xy=float2(g.x,row)+uv;
    out.set_vertex(i,GridVertex{float4(xy.x-1,1-xy.y*.5f,0,1),uv,
        half3(half(g.x),half(row&1),0),row>>1});
    out.set_index(i,uchar(i==3?2:i));
    if (i==0) {
        out.set_index(4,1); out.set_index(5,3);
        out.set_primitive_count(2);
    }
}
fragment float4 gridColor(GridVertex v [[stage_in]]) {
    return float4(v.uv.x>.5f ? 1.f-float(v.tint.x) : float(v.tint.x),float(v.tint.y),float(v.mask),1);
}

// Only odd checkerboard cells survive. All three group coordinates
// participate in the record address and in the reference image.
[[mesh]] void gridDirect(uint3 g [[threadgroup_position_in_grid]],
                         metal::mesh<V,void,4,2,topology::triangle> out) {
    float x=float(g.x)-1.f, y=1.f-.5f*float(g.y+2*g.z);
    out.set_vertex(0,V{float4(x,y,0,1)});
    out.set_vertex(1,V{float4(x+1,y,0,1)});
    out.set_vertex(2,V{float4(x,y-.5f,0,1)});
    out.set_vertex(3,V{float4(x+1,y-.5f,0,1)});
    out.set_index(0,0); out.set_index(1,1); out.set_index(2,2);
    out.set_index(3,2); out.set_index(4,1); out.set_index(5,3);
    out.set_primitive_count(((g.x+g.y+g.z)&1)*2);
}

// The second object emits only one row, leaving two cells untouched.
[[object]] void variableObject(object_data Payload &payload [[payload]], mesh_grid_properties grid,
                              uint g [[threadgroup_position_in_grid]]) {
    payload.dx=float(g*2);
    grid.set_threadgroups_per_grid(uint3(2,2-g,1));
}

struct EdgeData { uint tag [[flat]]; float4 color [[flat]]; };
struct EdgeVertex { float4 p [[position]]; short2 bias [[flat]]; uchar2 lanes [[flat]]; };
struct DotVertex { float4 p [[position]]; float size [[point_size]]; short2 bias [[flat]]; uchar2 lanes [[flat]]; };
struct EdgeInput {
    short2 bias [[flat]];
    uchar2 lanes [[flat]];
    uint tag [[flat]];
    float4 color [[flat]];
};
fragment float4 edgeColor(EdgeInput v [[stage_in]]) {
    if (v.bias.x!=-7 || v.bias.y!=260 || v.lanes.x!=201 || v.lanes.y!=3) return float4(0,0,1,1);
    return float4(v.color.x,float(v.tag),0,1);
}
[[mesh]] void edges(metal::mesh<EdgeVertex,EdgeData,4,2,topology::line> m) {
    for (uint i=0;i<4;i++) {
        float2 pos=float2((i&1)?.75f:-.75f, .484375f-float(i>>1));
        m.set_vertex(i,EdgeVertex{float4(pos,0,1),short2(-7,260),uchar2(201,3)});
        m.set_index(i,uchar(i));
    }
    m.set_primitive(0,EdgeData{0,float4(1)});
    m.set_primitive(1,EdgeData{1,float4(0)});
    m.set_primitive_count(2);
}
[[mesh]] void dots(metal::mesh<DotVertex,EdgeData,2,3,topology::point> m) {
    for (uint i=0;i<2;i++) {
        m.set_vertex(i,DotVertex{float4(float(i)-.484375f,.484375f,0,1),3,short2(-7,260),uchar2(201,3)});
        m.set_index(i,uchar(i));
    }
    m.set_primitive(0,EdgeData{0,float4(1)});
    m.set_primitive(1,EdgeData{1,float4(0)});
    m.set_primitive_count(2);
}
[[mesh]] void faces(metal::mesh<EdgeVertex,EdgeData,4,2,topology::triangle> m) {
    for (uint i=0;i<4;i++) {
        float2 pos=float2(float(i&1)*2-1,1-float(i>>1)*2);
        m.set_vertex(i,EdgeVertex{float4(pos,0,1),short2(-7,260),uchar2(201,3)});
    }
    m.set_index(0,0); m.set_index(1,1); m.set_index(2,2);
    m.set_index(3,2); m.set_index(4,1); m.set_index(5,3);
    m.set_primitive(0,EdgeData{0,float4(1)});
    m.set_primitive(1,EdgeData{1,float4(0)});
    m.set_primitive_count(2);
}

kernel void inverseRateSecond(constant rasterization_rate_map_data &data [[buffer(0)]],
                        device const float2 *src [[buffer(1)]],
                        device float2 *dst [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder decoder(data);
    dst[i] = decoder.map_physical_to_screen_coordinates(src[i], 1);
}
kernel void forwardRateSecond(constant rasterization_rate_map_data &data [[buffer(0)]],
                        device const float2 *src [[buffer(1)]],
                        device float2 *dst [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder decoder(data);
    dst[i] = decoder.map_screen_to_physical_coordinates(src[i], 1);
}

kernel void inverseRateDynamic(constant rasterization_rate_map_data &data [[buffer(0)]],
                        device const float2 *src [[buffer(1)]],
                        device float2 *dst [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder decoder(data);
    dst[i] = decoder.map_physical_to_screen_coordinates(src[i], i & 1u);
}
kernel void forwardRateDynamic(constant rasterization_rate_map_data &data [[buffer(0)]],
                        device const float2 *src [[buffer(1)]],
                        device float2 *dst [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder decoder(data);
    dst[i] = decoder.map_screen_to_physical_coordinates(src[i], i & 1u);
}

vertex float4 rateTriangle(uint i [[vertex_id]]) {
    return float4(i==1 ? 3.f : -1.f, i==2 ? 3.f : -1.f, 0.f, 1.f);
}
fragment float4 ratePair(float4 pos [[position]],
                         constant rasterization_rate_map_data &data [[buffer(0)]]) {
    rasterization_rate_map_decoder decoder(data);
    uint side = uint(pos.x) / 64u;
    float2 screen = float2((uint(pos.x)%64u)*29u, uint(pos.y)*29u);
    return float4(decoder.map_screen_to_physical_coordinates(screen,side), float(side), 1.f);
}
