// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>

enum { NM_MESH_CHILDREN = 32, NM_MESH_ATTRIBUTES = 16 };
typedef struct {
    char type[16], name[96], user[96];
    uint32_t lanes, bits, offset;
} NmMeshAttribute;

// One record per group: count, expanded indices, padding, then
// attribute-major arrays of 16-byte slots (position first).
typedef struct {
    uint32_t vertices, primitives, position_offset, stride, attributes;
    uint32_t arity, vertex_fields, point_size_offset;
    NmMeshAttribute fields[NM_MESH_ATTRIBUTES];
} NmMeshLayout;
