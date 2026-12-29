#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct RtParams {
    uint width;
    uint height;
    uint rayMask;
    uint pad;
};

kernel void rtParityKernel(
    device float4 *outPixels [[buffer(0)]],
    instance_acceleration_structure accelStruct [[buffer(1)]],
    constant RtParams &params [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]])
{
    if (tid.x >= params.width || tid.y >= params.height) return;
    const uint idx = tid.y * params.width + tid.x;
    if (is_null_instance_acceleration_structure(accelStruct)) {
        outPixels[idx] = float4(-1.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float u = ((float(tid.x) + 0.5f) / float(params.width)) * 2.0f - 1.0f;
    float v = 1.0f - ((float(tid.y) + 0.5f) / float(params.height)) * 2.0f;

    ray r;
    r.origin = float3(0.0f, 0.5f, 4.0f);
    r.direction = normalize(float3(u * 1.4f, v * 1.4f, -2.0f));
    r.min_distance = 0.01f;
    r.max_distance = 100.0f;

    intersector<triangle_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(false);

    auto hit = inter.intersect(r, accelStruct, params.rayMask);
    if (hit.type == intersection_type::triangle) {
        float2 bc = hit.triangle_barycentric_coord;
        float instCode = float(hit.instance_id + 1u);
        float primCode = float(hit.primitive_id);
        outPixels[idx] = float4(hit.distance, bc.x, bc.y, instCode * 100.0f + primCode);
    } else {
        outPixels[idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
