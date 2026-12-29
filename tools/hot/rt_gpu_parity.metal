#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct RtParams {
    uint width;
    uint height;
    uint rayMask;
    float time;
};

// Case 44: Instanced static triangles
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

// Case 47: Instance motion + primitive motion blur + world_space_data
kernel void rtParityMotionKernel(
    device float4 *outPixels [[buffer(0)]],
    acceleration_structure<instancing, primitive_motion, instance_motion> accelStruct [[buffer(1)]],
    constant RtParams &params [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]])
{
    if (tid.x >= params.width || tid.y >= params.height) return;
    const uint idx = tid.y * params.width + tid.x;

    float u = ((float(tid.x) + 0.5f) / float(params.width)) * 2.0f - 1.0f;
    float v = 1.0f - ((float(tid.y) + 0.5f) / float(params.height)) * 2.0f;

    ray r;
    r.origin = float3(0.0f, 0.0f, 5.0f);
    r.direction = normalize(float3(u * 1.4f, v * 1.4f, -2.0f));
    r.min_distance = 0.01f;
    r.max_distance = 100.0f;

    intersector<triangle_data, instancing, world_space_data, primitive_motion, instance_motion> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(false);

    auto hit = inter.intersect(r, accelStruct, params.rayMask, params.time);
    if (hit.type == intersection_type::triangle) {
        float2 bc = hit.triangle_barycentric_coord;
        float4x3 o2w = hit.object_to_world_transform;
        float tx = o2w[3].x + o2w[0].x; // exercises world_space_data transform output
        outPixels[idx] = float4(hit.distance, bc.x, tx, float(hit.instance_id + 1u) * 100.0f + float(hit.primitive_id));
    } else {
        outPixels[idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Case 48: Catmull-Rom round curves + curve_data
kernel void rtParityCurveKernel(
    device float4 *outPixels [[buffer(0)]],
    instance_acceleration_structure accelStruct [[buffer(1)]],
    constant RtParams &params [[buffer(2)]],
    uint2 tid [[thread_position_in_grid]])
{
    if (tid.x >= params.width || tid.y >= params.height) return;
    const uint idx = tid.y * params.width + tid.x;

    float u = ((float(tid.x) + 0.5f) / float(params.width)) * 2.0f - 1.0f;
    float v = 1.0f - ((float(tid.y) + 0.5f) / float(params.height)) * 2.0f;

    ray r;
    r.origin = float3(0.0f, 0.0f, 4.0f);
    r.direction = normalize(float3(u * 1.4f, v * 1.4f, -2.0f));
    r.min_distance = 0.01f;
    r.max_distance = 100.0f;

    intersector<triangle_data, curve_data, instancing> inter;
    inter.assume_geometry_type(geometry_type::curve);
    inter.force_opacity(forced_opacity::opaque);
    inter.accept_any_intersection(false);

    auto hit = inter.intersect(r, accelStruct, params.rayMask);
    if (hit.type == intersection_type::curve) {
        outPixels[idx] = float4(hit.distance, hit.curve_parameter, 0.0f, float(hit.instance_id + 1u) * 100.0f + float(hit.primitive_id));
    } else {
        outPixels[idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
