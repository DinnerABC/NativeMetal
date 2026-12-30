#pragma once

namespace nm_air {
// A 512-thread group consumes four W128 waves. The normal 6->8 retry
// misses kernels limited to a single group by register pressure.
constexpr bool retry_large_compute(unsigned threads, unsigned waves, unsigned blocks,
                                   bool subgroup, unsigned scratch) {
    return threads >= 256 && threads <= 1024 && waves > 0 && waves < 6 &&
           blocks >= 64 && !subgroup && !scratch;
}
constexpr bool better_large_compute(unsigned waves, unsigned next, unsigned words,
                                    unsigned candidate, unsigned scratch) {
    return !scratch && candidate && candidate <= words && next >= waves + 2;
}
}
