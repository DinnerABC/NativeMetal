// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
#include "AAPLUserDylib.h"
kernel void checkLink(device const float4 *input [[buffer(0)]],
                      device float4 *output [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    output[i] = AAPLUserDylib::getFullScreenColor(input[i]);
}
vertex float4 linkVertex(uint i [[vertex_id]]) {
    return float4(i==1?3.f:-1.f,i==2?3.f:-1.f,0.f,1.f);
}
fragment float4 linkFragment() {
    return AAPLUserDylib::getFullScreenColor(float4(.25f,.5f,.75f,1.f));
}
