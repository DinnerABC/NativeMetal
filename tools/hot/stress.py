# SPDX-License-Identifier: BSD-2-Clause-Patent
# Generate straight-line independent writes, so the optimizer has no source loop.
print("""#include <metal_stdlib>
using namespace metal;
kernel void largeStores(device const uint *a [[buffer(0)]],device uint *b [[buffer(1)]]) {""")
for i in range(6144):
 print(f'if(a[{i}] & 1u) b[{i}]=(a[{i}]*17u + {i}u) ^ (a[{i}] >> 3u);')
print('}')
