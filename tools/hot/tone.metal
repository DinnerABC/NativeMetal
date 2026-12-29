// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "AAPLShaders.metal"
#include "AAPLShaderCommon.metal"
kernel void checkTone(device const float4 *input [[buffer(0)]],
                      device float4 *output [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    float4 v = input[i];
    half3 c = half3(v.rgb);
    output[3*i] = float4(half4(tonemapByLuminance(c), ManualExposureCoefficient(v.w)));
    output[3*i+1] = float4(half4(RinehardOperator(c, 1.f), KeyExposureCoefficient(v.w, 0.5f)));
    output[3*i+2] = float4(half4(RinehardExOperator(c, 4.h, 1.f), 1.h));
}
