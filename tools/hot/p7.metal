// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
struct Commands { command_buffer commands [[id(0)]]; };
kernel void generateDraws(constant Commands &args [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    render_command cmd(args.commands, i);
    cmd.draw_primitives(primitive_type::triangle, i * 6, 6, 1u - (i & 1u), 0);
}
vertex float4 stripe(uint v [[vertex_id]]) {
    uint local = v % 6;
    float x = float(v / 6) + float(local == 1 || local == 4 || local == 5);
    float y = float(local == 2 || local == 3 || local == 5);
    return float4(x * 0.5f - 1.0f, y * 2.0f - 1.0f, 0, 1);
}
fragment float4 red() { return float4(1,0,0,1); }

kernel void generateIndexed(constant Commands &args [[buffer(0)]],
                            device const uint *indices [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    render_command cmd(args.commands, i);
    cmd.draw_indexed_primitives(primitive_type::triangle, 6, indices + i * 6, 1u - (i & 1u));
}
