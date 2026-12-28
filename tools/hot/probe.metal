#include <metal_stdlib>
using namespace metal;
kernel void hotProbe(device uint *data [[buffer(0)]],uint i [[thread_position_in_grid]]){data[i]=data[i]*17u+i+1u;}
