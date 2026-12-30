#pragma once
// Clip in logical coordinates. A physical pixel belongs to [lo,hi) iff
// its center does. Adjacent logical scissors therefore share one edge.
static NSUInteger nm_rate_edge(NSUInteger x, float origin, double scale, NSUInteger size) {
    return (NSUInteger)fmin(size, fmax(0., ceil(((double)x-origin)*scale-.5)));
}

// Combine consecutive tiles only when their affine transforms are identical.
// Integer spans keep the last partial tile exact.
static NSUInteger nm_rate_run(const float *axis, NSUInteger start, NSUInteger extent) {
    NSUInteger n = std::min<NSUInteger>(32, extent-start);
    const float *t = axis + 2 + start/32;
    for (NSUInteger i=1; start+n<extent; ++i) {
        NSUInteger next = std::min<NSUInteger>(32, extent-start-n);
        if ((t[i+1]-t[i])*32 != (t[1]-t[0])*next) break;
        n += next;
    }
    return n;
}
