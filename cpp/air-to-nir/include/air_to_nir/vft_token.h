// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>
// Wire layout: uint32 count, then count symbol tokens. Zero means unbound.
// A pipeline must reject collisions before emitting an indirect call.
static inline uint32_t nm_vft_token(const char *entry) {
    if (!entry || !*entry) return 0;
    uint32_t h = 2166136261u;
    while (*entry) h = (h ^ (uint8_t)*entry++) * 16777619u;
    return h ? h : 1u;
}
