// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
#include "AAPLUserDylib.h"
kernel void checkLink(device const float4 *input [[buffer(0)]],
                      device float4 *output [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    output[i] = AAPLUserDylib::getFullScreenColor(input[i]);
}
