// SPDX-License-Identifier: BSD-2-Clause-Patent
// Apple sample is extracted unchanged by the local harness.
#include "AAPLDirectionalLight.metal"
kernel void checkSun(constant AAPLFrameData &frame [[buffer(0)]],
                     device float4 *values [[buffer(1)]],uint i [[thread_position_in_grid]]) {
    QuadInOut point;
    point.position=float4(0,0,0,1);
    point.eye_position=float3(0,0,2);
    half4 n=half4(0,0,(i & 1u) ? -1.h : 1.h,half(i>>1)/8.h);
    values[i]=float4(deferred_directional_lighting_fragment_common(
        point,frame,2.0f,n,half4(0.25h,0.5h,0.75h,0.5h)));
}
