// SPDX-License-Identifier: BSD-2-Clause-Patent
// Minimal Metal 4 frontend for NativeAdrenoMetalV2.
// Included at the end of NativeAdrenoMetalV2.mm so all build systems and host
// tests compile it without modifying build scripts.

#if defined(__MAC_26_0) || defined(__IPHONE_26_0)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"

#include <time.h>
#include <unordered_map>

static auto &nmTextures = *new NMWeakRIDRegistry;
static auto &nmSamplers = *new NMWeakRIDRegistry;
static auto &nmTensors = *new NMWeakRIDRegistry;
static inline void nm_v2_mtl4_register_tex_rid(uint64_t rid, NMV2Texture *tex) { nmTextures.bind(rid, tex); }
static inline void nm_v2_mtl4_unregister_tex_owner(NMV2Texture *tex) { nmTextures.remove(tex); }
static inline void nm_v2_mtl4_register_smp_rid(uint64_t rid, NMV2SamplerState *smp) { nmSamplers.bind(rid, smp); }
static inline void nm_v2_mtl4_unregister_smp_owner(NMV2SamplerState *smp) { nmSamplers.remove(smp); }

#include "NativeAdrenoMetalV2_MTL4_Tensor.inc"

// ---------------------------------------------------------------------------
// Feature toggle & resource-ID reverse lookup tables
// ---------------------------------------------------------------------------

static inline BOOL nm_v2_metal4_enabled(void) {
#if TARGET_OS_OSX
    static const BOOL sEnabled = []() {
        const char *dis = getenv("NM_V2_DISABLE_METAL4");
        if (dis && dis[0] != '\0' && dis[0] != '0') return NO;
        const char *en = getenv("NM_V2_ENABLE_METAL4");
        if (en && en[0] != '\0' && en[0] == '0') return NO;
        return YES;
    }();
    return sEnabled;
#else
    const char *dis = getenv("NM_V2_DISABLE_METAL4");
    if (dis && dis[0] != '\0' && dis[0] != '0') return NO;
    const char *en = getenv("NM_V2_ENABLE_METAL4");
    return (en && en[0] != '\0' && en[0] != '0') ? YES : NO;
#endif
}

static inline NMV2Buffer *nm_v2_mtl4_lookup_buf_va_ex(NMV2DeviceState *st,
                                                      uint64_t gpuVa,
                                                      NSUInteger *outOffset,
                                                      uint64_t *outBaseVa,
                                                      uint64_t *outEndVa) {
    if (outOffset) *outOffset = 0u;
    if (outBaseVa) *outBaseVa = 0ULL;
    if (outEndVa) *outEndVa = 0ULL;
    if (!st || gpuVa == 0ULL) return nil;
    NMV2Buffer *found = nil;
    NSUInteger foundOff = 0u;
    uint64_t baseVa = 0ULL, endVa = 0ULL;
    os_unfair_lock_lock(&st->_bufVaMapLock);
    auto it = st->_bufVaMap.upper_bound(gpuVa);
    auto upper = it;
    while (it != st->_bufVaMap.begin()) {
        --it;
        if (gpuVa >= it->first && gpuVa < it->second.endVa && it->second.owner != nil) {
            found = it->second.owner;
            foundOff = (NSUInteger)(gpuVa - it->first);
            baseVa = it->first;
            // Do not reuse a range across a second allocation or a nested alias.
            endVa = upper == st->_bufVaMap.end() ? it->second.endVa
                                                  : std::min(it->second.endVa, upper->first);
            if (std::next(it) != upper) endVa = baseVa;
            break;
        }
        if (gpuVa - it->first > (1ULL << 32)) break;
    }
    os_unfair_lock_unlock(&st->_bufVaMapLock);
    if (outOffset) *outOffset = foundOff;
    if (outBaseVa) *outBaseVa = baseVa;
    if (outEndVa) *outEndVa = endVa;
    return found;
}

static inline NMV2Buffer *nm_v2_mtl4_lookup_buf_va(NMV2DeviceState *st,
                                                   uint64_t gpuVa,
                                                   NSUInteger *outOffset) {
    return nm_v2_mtl4_lookup_buf_va_ex(st, gpuVa, outOffset, nullptr, nullptr);
}

static inline uint64_t nm_v2_mtl4_now_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

static inline MTLRenderStages nm_v2_mtl4_to_render_stages(MTLStages stages) {
    MTLRenderStages out = 0;
    if (stages & MTLStageVertex) out |= MTLRenderStageVertex;
    if (stages & MTLStageFragment) out |= MTLRenderStageFragment;
    if (stages & MTLStageTile) out |= MTLRenderStageTile;
    if (stages & MTLStageObject) out |= MTLRenderStageObject;
    if (stages & MTLStageMesh) out |= MTLRenderStageMesh;
    if (out == 0) out = (MTLRenderStageVertex | MTLRenderStageFragment);
    return out;
}

// ---------------------------------------------------------------------------
// NMV2MTL4CommandAllocator
// ---------------------------------------------------------------------------

// Only the recording front end uses these pages. Backend batches own their
// serialized commands and resource leases independently of the encoder.
struct NM4Page {
    alignas(16) unsigned char data[16384];
    size_t used = 0;
    bool retired = false;
};
struct NM4Arena {
    std::mutex lock;
    std::vector<std::shared_ptr<NM4Page>> pages;
    size_t cursor = 0;
    template<class T> std::shared_ptr<T> make() {
        static_assert(alignof(T) <= 16 && sizeof(T) <= sizeof(NM4Page::data));
        std::lock_guard guard(lock);
        for (;; ++cursor) {
            if (cursor == pages.size()) pages.push_back(std::make_shared<NM4Page>());
            auto &page = pages[cursor];
            if (page->retired) {
                if (page.use_count() != 1) continue;
                page->used = 0;
                page->retired = false;
            }
            size_t pos = (page->used + 15) & ~size_t(15);
            if (sizeof(T) > sizeof(page->data) - pos) continue;
            page->used = pos + sizeof(T);
            T *record = new (page->data + pos) T{};
            return {record, [owner = page](T *value) { value->~T(); (void)owner; }};
        }
    }
    void reset() {
        std::lock_guard guard(lock);
        for (auto &page : pages) page->retired = true;
        cursor = 0;
    }
};

@interface NMV2MTL4CommandAllocator : NMV2Object <MTL4CommandAllocator> {
@public
    __strong id<MTLDevice> _device;
    NSString *_label;
    NM4Arena _arena;
    NMV2Lock _gridLock;
    NMV2Buffer *_gridFree[8];
    NSUInteger _gridCount;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CommandAllocatorDescriptor *)descriptor;
@end

@implementation NMV2MTL4CommandAllocator
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CommandAllocatorDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = [descriptor.label copy];
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (uint64_t)allocatedSize { std::lock_guard guard(_arena.lock); return _arena.pages.size() * sizeof(NM4Page::data); }
- (void)reset {
    _arena.reset();
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4ArgumentTable (zero-allocation inline arrays + write-time lookup)
// ---------------------------------------------------------------------------

static constexpr NSUInteger kNmV2Mtl4MaxBufs = 32u;
static constexpr NSUInteger kNmV2Mtl4MaxTexs = 128u;
static constexpr NSUInteger kNmV2Mtl4MaxSmps = 16u;

struct NMV2MTL4BufBinding {
    __strong NMV2Tensor *tensor = nil;
    uint64_t resolvedEpoch = 0ULL;
    uint64_t rangeEnd = 0ULL;
    uint64_t gpuAddress = 0ULL;
    NSUInteger offset = 0u;
    NSUInteger attributeStride = 0u;
    __strong NMV2Buffer *cachedBuf = nil;
};

struct NMV2MTL4TexBinding {
    uint64_t resolvedEpoch = 0ULL;
    uint64_t rid = 0ULL;
    __strong NMV2Texture *cachedTex = nil;
};

struct NMV2MTL4SmpBinding {
    uint64_t resolvedEpoch = 0ULL;
    uint64_t rid = 0ULL;
    __strong NMV2SamplerState *cachedSmp = nil;
};

@interface NMV2MTL4ArgumentTable : NMV2Object <MTL4ArgumentTable> {
@public
    __strong id<MTLDevice> _device;
    __unsafe_unretained NMV2DeviceState *_devState;
    NSString *_label;
    uint32_t _bufMask;
    uint64_t _texMask[2];
    uint32_t _smpMask;
    uint64_t _gen;
    uint64_t _bufGen;
    uint64_t _texGen;
    uint64_t _smpGen;
    uint64_t _lastBufEpoch;
    uint64_t _lastBufBaseVa;
    uint64_t _lastBufEndVa;
    __strong NMV2Buffer *_lastBuf;
    NMV2MTL4BufBinding _buffers[kNmV2Mtl4MaxBufs];
    NMV2MTL4TexBinding _textures[kNmV2Mtl4MaxTexs];
    NMV2MTL4SmpBinding _samplers[kNmV2Mtl4MaxSmps];
    NSUInteger _bufCount, _texCount, _smpCount;
    BOOL _supportAttributeStrides;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4ArgumentTableDescriptor *)descriptor;
@end

@implementation NMV2MTL4ArgumentTable
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4ArgumentTableDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _devState = nm_v2_state(device);
    _label = [descriptor.label copy];
    _bufCount = descriptor.maxBufferBindCount;
    _texCount = descriptor.maxTextureBindCount;
    _smpCount = descriptor.maxSamplerStateBindCount;
    if (_bufCount > kNmV2Mtl4MaxBufs || _texCount > kNmV2Mtl4MaxTexs ||
        _smpCount > kNmV2Mtl4MaxSmps) return nil;
    _supportAttributeStrides = descriptor.supportAttributeStrides;
    _bufMask = 0u;
    _texMask[0] = 0ULL;
    _texMask[1] = 0ULL;
    _smpMask = 0u;
    _gen = 1ULL;
    _bufGen = 1ULL;
    _texGen = 1ULL;
    _smpGen = 1ULL;
    _lastBufEpoch = 0ULL;
    _lastBufBaseVa = 0ULL;
    _lastBufEndVa = 0ULL;
    _lastBuf = nil;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }

- (void)_resolveAddress:(MTLGPUAddress)gpuAddress stride:(NSUInteger)stride
                  index:(NSUInteger)bindingIndex epoch:(uint64_t)curEpoch {
    NMV2MTL4BufBinding &slot = _buffers[bindingIndex];
    slot.rangeEnd = 0;
    slot.resolvedEpoch = curEpoch;
    slot.gpuAddress = gpuAddress;
    slot.attributeStride = stride;
    if (gpuAddress == 0ULL) {
        slot.offset = 0u;
        if (slot.cachedBuf) slot.cachedBuf = nil;
        _bufMask &= ~(1u << bindingIndex);
    } else {
        if (_lastBuf && _lastBufEpoch == curEpoch &&
            gpuAddress >= _lastBufBaseVa && gpuAddress < _lastBufEndVa) {
            if (slot.cachedBuf != _lastBuf) slot.cachedBuf = _lastBuf;
            slot.rangeEnd = _lastBufEndVa;
            slot.offset = (NSUInteger)(gpuAddress - _lastBufBaseVa);
        } else {
            NSUInteger off = 0u;
            uint64_t bva = 0ULL, eva = 0ULL;
            NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va_ex(_devState, gpuAddress, &off, &bva, &eva);
            if (slot.cachedBuf != buf) slot.cachedBuf = buf;
            slot.rangeEnd = eva;
            slot.offset = off;
            if (buf) {
                if (_lastBuf != buf) _lastBuf = buf;
                _lastBufBaseVa = bva;
                _lastBufEndVa = eva;
                _lastBufEpoch = curEpoch;
            }
        }
        _bufMask |= (1u << bindingIndex);
    }
    ++_bufGen;
    ++_gen;
}

// Inline the common ring update; only VA resolution crosses a method boundary.
static inline __attribute__((always_inline)) void nm4_bind_address(
    __unsafe_unretained NMV2MTL4ArgumentTable *self, MTLGPUAddress gpuAddress,
    NSUInteger stride, NSUInteger bindingIndex) {
    if (bindingIndex >= self->_bufCount) {
        nm_v2_oslog_err("MTL4 Buf index %lu exceeds table capacity", (unsigned long)bindingIndex);
        return;
    }
    NMV2MTL4BufBinding &slot = self->_buffers[bindingIndex];
    if (slot.gpuAddress != gpuAddress && slot.tensor) slot.tensor = nil;
    const uint64_t curEpoch = gNmV2Mtl4BufEpoch.load(std::memory_order_acquire);
    if (slot.gpuAddress == gpuAddress && slot.attributeStride == stride &&
        (gpuAddress == 0ULL || (slot.cachedBuf && slot.resolvedEpoch == curEpoch))) return;
    // Interleaved ring buffers advance independently. Reuse the resolved
    // slot before consulting the shared last-buffer cache or locking the VA map.
    if (slot.cachedBuf && slot.resolvedEpoch == curEpoch && gpuAddress &&
        gpuAddress < slot.rangeEnd && gpuAddress >= slot.gpuAddress - slot.offset) {
        slot.offset = gpuAddress - (slot.gpuAddress - slot.offset);
        slot.gpuAddress = gpuAddress;
        slot.attributeStride = stride;
        ++self->_bufGen;
        ++self->_gen;
        return;
    }
    [self _resolveAddress:gpuAddress stride:stride index:bindingIndex epoch:curEpoch];
}

- (void)setAddress:(MTLGPUAddress)gpuAddress attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (!_supportAttributeStrides) {
        nm_v2_oslog_err("MTL4 dynamic stride requires supportAttributeStrides");
        return;
    }
    nm4_bind_address(self, gpuAddress, stride, index);
}

- (void)setAddress:(MTLGPUAddress)gpuAddress atIndex:(NSUInteger)bindingIndex {
    nm4_bind_address(self, gpuAddress, 0u, bindingIndex);
}

- (void)setResource:(MTLResourceID)resourceID atBufferIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _bufCount) {
        nm_v2_oslog_err("MTL4 Buf index %lu exceeds table capacity", (unsigned long)bindingIndex);
        return;
    }
    nm4_bind_address(self, resourceID._impl, 0u, bindingIndex);
    _buffers[bindingIndex].tensor = nmTensors.lookup(resourceID._impl, _device);
}

- (void)setTexture:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _texCount) {
        nm_v2_oslog_err("MTL4 Tex index %lu exceeds table capacity", (unsigned long)bindingIndex);
        return;
    }
    NMV2MTL4TexBinding &slot = _textures[bindingIndex];
    const uint64_t rid = resourceID._impl;
    const uint64_t curEpoch = nmTextures.epoch.load(std::memory_order_acquire);
    if (slot.rid == rid && (rid == 0ULL || (slot.cachedTex && slot.resolvedEpoch == curEpoch))) return;
    slot.resolvedEpoch = curEpoch;
    slot.rid = rid;
    const NSUInteger word = bindingIndex >> 6;
    const uint64_t bit = 1ULL << (bindingIndex & 63u);
    if (rid == 0ULL) {
        if (slot.cachedTex) slot.cachedTex = nil;
        _texMask[word] &= ~bit;
    } else {
        // Material tables often repeat a resource in adjacent slots. Never
        // reuse it after a registry change, or extend its lifetime past unbind.
        const auto &other = _textures[bindingIndex ^ 1u];
        NMV2Texture *tex = other.rid == rid && other.resolvedEpoch == curEpoch && other.cachedTex
            ? other.cachedTex : nmTextures.lookup(rid, _device);
        if (slot.cachedTex != tex) slot.cachedTex = tex;
        _texMask[word] |= bit;
    }
    ++_texGen;
    ++_gen;
}

- (void)setSamplerState:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex >= _smpCount) {
        nm_v2_oslog_err("MTL4 Smp index %lu exceeds table capacity", (unsigned long)bindingIndex);
        return;
    }
    NMV2MTL4SmpBinding &slot = _samplers[bindingIndex];
    const uint64_t rid = resourceID._impl;
    const uint64_t curEpoch = nmSamplers.epoch.load(std::memory_order_acquire);
    if (slot.rid == rid && (rid == 0ULL || (slot.cachedSmp && slot.resolvedEpoch == curEpoch))) return;
    slot.resolvedEpoch = curEpoch;
    slot.rid = rid;
    if (rid == 0ULL) {
        if (slot.cachedSmp) slot.cachedSmp = nil;
        _smpMask &= ~(1u << bindingIndex);
    } else {
        // Material tables often repeat a resource in adjacent slots. Never
        // reuse it after a registry change, or extend its lifetime past unbind.
        const auto &other = _samplers[bindingIndex ^ 1u];
        NMV2SamplerState *smp = other.rid == rid && other.resolvedEpoch == curEpoch && other.cachedSmp
            ? other.cachedSmp : nmSamplers.lookup(rid, _device);
        if (slot.cachedSmp != smp) slot.cachedSmp = smp;
        _smpMask |= (1u << bindingIndex);
    }
    ++_smpGen;
    ++_gen;
}
@end

#include "NativeAdrenoMetalV2_MTL4_ML.inc"

// ---------------------------------------------------------------------------
// NMV2MTL4CounterHeap
// ---------------------------------------------------------------------------

// Long division in base 2^16 avoids backend-dependent 64-bit division.
// Multiply the quotient modulo 2^64, including the carry from the remainder.
#define NM4_SCALE_BODY \
    uint a = (t.y % 12u) * 65536u + (t.x >> 16); \
    uint b = (a % 12u) * 65536u + (t.x & 65535u); \
    uint q = ((a / 12u) << 16) | (b / 12u); \
    uint lo = (q & 65535u) * 625u + (b % 12u) * 625u / 12u; \
    uint mid = (q >> 16) * 625u + (lo >> 16); \
    return uint2((lo & 65535u) | (mid << 16), (t.y / 12u) * 625u + (mid >> 16));
#if NM_V2_HOST_TEST
static uint64_t nm4_mock_scale(uint64_t ticks) {
    struct uint2 { uint32_t x, y; uint2(uint32_t lo, uint32_t hi) : x(lo), y(hi) {} };
    auto convert = [](uint2 t) -> uint2 { NM4_SCALE_BODY };
    auto result = convert(uint2{(uint32_t)ticks, (uint32_t)(ticks >> 32)});
    return result.x | ((uint64_t)result.y << 32);
}
#else
#define NM4_MSL_TEXT_(...) #__VA_ARGS__
#define NM4_MSL_TEXT(...) NM4_MSL_TEXT_(__VA_ARGS__)
static const char nm4CounterSource[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
inline uint2 nm4_ticks(uint2 t) { )MSL" NM4_MSL_TEXT(NM4_SCALE_BODY) R"MSL( }
kernel void nm4_scale(device const uint2 *ticks [[buffer(0)]],
                      device uint2 *ns [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    uint2 t = ticks[i];
    ns[i] = nm4_ticks(t);
}
)MSL";
#undef NM4_MSL_TEXT
#undef NM4_MSL_TEXT_
#endif
#undef NM4_SCALE_BODY

@interface NMV2MTL4CounterHeap : NMV2Object <MTL4CounterHeap> {
@public
    __strong id<MTLDevice> _device;
    NSString *_label;
    std::mutex _scaleLock;
    id<MTLComputePipelineState> _scale;
    MTL4CounterHeapType _type;
    NSUInteger _count;
    os_unfair_lock _lock;
    NMV2Buffer *_ticks;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CounterHeapDescriptor *)descriptor;
- (BOOL)convert:(NSRange)range into:(uint64_t *)out;
@end

@implementation NMV2MTL4CounterHeap
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTL4CounterHeapDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _type = descriptor ? descriptor.type : MTL4CounterHeapTypeTimestamp;
    _count = descriptor ? descriptor.count : 0u;
    _lock = OS_UNFAIR_LOCK_INIT;
    if (!_count || _count > device.maxBufferLength / 8 || _type != MTL4CounterHeapTypeTimestamp) return nil;
    _ticks = (NMV2Buffer *)[device newBufferWithLength:_count * 8 options:MTLResourceStorageModeShared];
    if (!_ticks || !_ticks->_res.cpu_ptr) return nil;
    [self invalidateCounterRange:NSMakeRange(0, _count)];
    return self;
}
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSUInteger)count { return _count; }
- (MTL4CounterHeapType)type { return _type; }

// Both CPU queries and queued resolves use the very same 19.2 MHz
// conversion. Split the quotient to avoid overflow on long uptimes.
- (BOOL)convert:(NSRange)range into:(uint64_t *)out {
    auto &r = _ticks->_res;
    auto *st = nm_v2_state(_device);
    if (!st || nm_v2_resource_prepare_cpu_read(st->_dev, r.token_id, r.token_generation,
                                              r.token_kind, r.token_flags) != NM_V2_OK) return NO;
    os_unfair_lock_lock(&_lock);
    for (NSUInteger i = 0; i < range.length; ++i) {
        uint64_t t = ((const uint64_t *)r.cpu_ptr)[range.location + i];
        out[i] = t / 12 * 625 + t % 12 * 625 / 12;
    }
    os_unfair_lock_unlock(&_lock);
    return YES;
}

- (nullable NSData *)resolveCounterRange:(NSRange)range {
    if (range.location > _count || range.length > _count - range.location) return nil;
    auto data = [NSMutableData dataWithLength:range.length * 8];
    return data && [self convert:range into:(uint64_t *)data.mutableBytes] ? data : nil;
}

- (void)invalidateCounterRange:(NSRange)range {
    if (range.location > _count || range.length > _count - range.location) return;
    auto &r = _ticks->_res;
    os_unfair_lock_lock(&_lock);
    memset((uint64_t *)r.cpu_ptr + range.location, 0, range.length * 8);
    os_unfair_lock_unlock(&_lock);
    nm_v2_resource_mark_cpu_written(nm_v2_state(_device)->_dev, r.token_id, r.token_generation,
                                    r.token_kind, r.token_flags);
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4CommitFeedback
// ---------------------------------------------------------------------------

@interface NMV2MTL4CommitFeedback : NSObject <MTL4CommitFeedback> {
@public
    NSError *_error;
    CFTimeInterval _gpuStartTime;
    CFTimeInterval _gpuEndTime;
}
@end

@implementation NMV2MTL4CommitFeedback
- (NSError *)error { return _error; }
- (CFTimeInterval)GPUStartTime { return _gpuStartTime; }
- (CFTimeInterval)GPUEndTime { return _gpuEndTime; }
@end

// ---------------------------------------------------------------------------
// Forward declarations for CommandBuffer & Encoders
// ---------------------------------------------------------------------------

@class NMV2MTL4CommandBuffer;
static NM4Arena &nm4_arena(NMV2MTL4CommandBuffer *cb);
static NMV2MTL4CommandAllocator *nm4_grid_owner(NMV2MTL4CommandBuffer *cb);

// ---------------------------------------------------------------------------
// NMV2MTL4RenderCommandEncoder
// ---------------------------------------------------------------------------

struct NMV2MTL4StageCache {
    // Keep the last flushed identity alive across intervening setArgumentTable
    // calls. An allocator can otherwise recycle the address with the same gen.
    __strong NMV2MTL4ArgumentTable *table = nil;
    uint64_t gen = 0ULL;
    uint64_t bufGen = 0ULL;
    uint64_t texGen = 0ULL;
    uint64_t smpGen = 0ULL;
    uint32_t bufMask = 0u;
    uint64_t texMask[2] = {};
    uint32_t smpMask = 0u;
    uint64_t bufAddr[kNmV2Mtl4MaxBufs] = {};
    NSUInteger bufStride[kNmV2Mtl4MaxBufs] = {};
    uint64_t texRid[kNmV2Mtl4MaxTexs] = {};
    uint64_t smpRid[kNmV2Mtl4MaxSmps] = {};

    // Only reconsider offsets when the entire binding set is unchanged.
    bool offsetsOnly(__unsafe_unretained NMV2MTL4ArgumentTable *t) const {
        return t && table == t && bufMask && bufMask == t->_bufMask &&
               texGen == t->_texGen && smpGen == t->_smpGen;
    }

    bool current(__unsafe_unretained NMV2MTL4ArgumentTable *candidate) const {
        return table == candidate && (!candidate || gen == candidate->_gen);
    }

    void reset() {
        table = nil;
        gen = 0ULL;
        bufGen = 0ULL;
        texGen = 0ULL;
        smpGen = 0ULL;
        bufMask = 0u;
        texMask[0] = 0ULL;
        texMask[1] = 0ULL;
        smpMask = 0u;
    }
};

struct NMV2MTL4RenderSavedState {
    uint32_t validMask = 0u; // bitmask of fields explicitly set on this encoder
    MTLViewport viewports[16];
    uint32_t viewportCount = 0u;
    MTLScissorRect scissors[16];
    uint32_t scissorCount = 0u;
    MTLVertexAmplificationViewMapping ampMappings[16];
    uint32_t ampCount = 1u;
    bool ampHasMappings = false;
    MTLCullMode cullMode = MTLCullModeNone;
    MTLDepthClipMode depthClipMode = MTLDepthClipModeClip;
    float depthBias = 0.0f;
    float depthSlopeScale = 0.0f;
    float depthClamp = 0.0f;
    float depthMinBound = 0.0f;
    float depthMaxBound = 1.0f;
    MTLTriangleFillMode fillMode = MTLTriangleFillModeFill;
    float blendR = 0.0f, blendG = 0.0f, blendB = 0.0f, blendA = 0.0f;
    uint32_t stencilFront = 0u;
    uint32_t stencilBack = 0u;
    MTLVisibilityResultMode visMode = MTLVisibilityResultModeDisabled;
    NSUInteger visOffset = 0u;
    MTLWinding frontFacing = MTLWindingClockwise;

    enum : uint32_t {
        kPso         = 1u << 0,
        kViewports   = 1u << 1,
        kAmp         = 1u << 2,
        kCull        = 1u << 3,
        kDepthClip   = 1u << 4,
        kDepthBias   = 1u << 5,
        kDepthBounds = 1u << 6,
        kScissors    = 1u << 7,
        kFillMode    = 1u << 8,
        kBlendColor  = 1u << 9,
        kDss         = 1u << 10,
        kStencilRef  = 1u << 11,
        kVisResult   = 1u << 12,
        kFrontFacing = 1u << 13,
    };

    void reset() {
        validMask = 0u;
        viewportCount = 0u;
        scissorCount = 0u;
        ampCount = 1u;
        ampHasMappings = false;
    }
};

// Restricted compute-backed mesh path. Positions and indices stay on GPU.
@interface NMV2MeshPipeline : NMV2RenderPipelineState {
@public
    id<MTLComputePipelineState> _objectKernel, _meshKernel, _gridGuard;
    NSUInteger _capacity;
    id<MTLRenderPipelineState> _raster;
    MTLSize _objectSize, _meshSize;
    NSUInteger _objectLimit, _meshLimit, _stride, _indices, _children;
    MTLPrimitiveType _topology;
}
@end
@implementation NMV2MeshPipeline
- (BOOL)usesMeshShaderEmulation { return YES; }
- (MTLSize)requiredThreadsPerObjectThreadgroup { return _objectSize; }
- (MTLSize)requiredThreadsPerMeshThreadgroup { return _meshSize; }
@end

// Explicit imageblock storage is local to a compute workgroup. It
// cannot alias a render attachment or survive a render pass split.
@interface NMV2TilePipeline : NMV2RenderPipelineState {
@public
    id<MTLComputePipelineState> _kernel;
    MTLSize _required;
    NSUInteger _limit;
    BOOL _matches;
    MTLPixelFormat _implicitColor;
    BOOL _fragmentTile;
}
@end
@implementation NMV2TilePipeline
- (NSUInteger)imageblockSampleLength {
    return ((NMV2ComputePipelineState *)_kernel)->_imageblockSampleBytes;
}
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)size {
    return [_kernel imageblockMemoryLengthForDimensions:size];
}
- (NSUInteger)maxTotalThreadsPerThreadgroup { return _limit; }
- (MTLSize)requiredThreadsPerTileThreadgroup { return _required; }
- (BOOL)threadgroupSizeMatchesTileSize { return _matches; }
@end
static inline void nm_v2_mtl4_flush_compute_args(id<MTLComputeCommandEncoder>,
    NMV2ComputeCommandEncoder *, NMV2MTL4ArgumentTable *, NMV2MTL4StageCache *);

@interface NMV2MTL4RenderCommandEncoder : NMV2Object <MTL4RenderCommandEncoder> {
@public
    __strong id<MTLDevice> _device;
    __unsafe_unretained NMV2DeviceState *_devState;
    __weak NMV2MTL4CommandBuffer *_cmdBuf;
    __strong id<MTLCommandBuffer> _underlyingCB;
    __strong MTLRenderPassDescriptor *_origRpd;
    BOOL _suspending;
    __strong NSMutableArray<void (^)(id<MTLRenderCommandEncoder>)> *_pendingState;
    __strong id<MTLRenderCommandEncoder> _enc;
    __unsafe_unretained NMV2RenderCommandEncoder *_rawEnc;
    NMV2MeshPipeline *_meshPipeline;
    NMV2MTL4ArgumentTable *_ot, *_mt;
    NMV2TilePipeline *_tilePipeline;
    __strong id<MTLRenderPipelineState> _savedPso;
    __strong id<MTLDepthStencilState> _savedDss;
    NMV2MTL4RenderSavedState _savedState;
    uint8_t _logicalToPhysical[8];
    uint8_t _physicalToLogical[8];
    BOOL _colorMapIdentity; // requested encoder map, retained across PSO changes
    BOOL _inheritMap;
    BOOL _hasSplitSubpass;
    NSString *_label;
    __strong NMV2MTL4ArgumentTable *_vt;
    __strong NMV2MTL4ArgumentTable *_ft;
    __strong NMV2MTL4ArgumentTable *_tt;
    NSUInteger _tileMemory, _objectMemory[kNMV2MaxComputeBufferSlots];
    BOOL _tileDispatched;
    NMV2MTL4StageCache _vCache;
    NMV2MTL4StageCache _fCache;
    uint64_t _lastIdxEpoch;
    uint64_t _lastIdxBaseVa;
    uint64_t _lastIdxEndVa;
    __strong NMV2Buffer *_lastIdxBuf;
    // Reset applies once per logical pass, even when a color remap creates
    // multiple native passes. Track only queried offsets, never clear unrelated slots.
    NSMutableIndexSet *_priorQueries;
    NSMutableIndexSet *_segmentQueries;
    BOOL _ended;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                 commandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB
                       origRpd:(MTLRenderPassDescriptor *)origRpd;
- (void)_resetForCommandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB
                       origRpd:(MTLRenderPassDescriptor *)origRpd;
@end

static inline void nm_v2_mtl4_report_cb_error(id cbObj, int32_t code, NSString *message) {
    if ([cbObj isKindOfClass:[NMV2CommandBuffer class]]) {
        NMV2CommandBuffer *cb = (NMV2CommandBuffer *)cbObj;
        BOOL loggedByMakeError = NO;
        NMV2_LOCK(cb) {
            if (!cb->_error) {
                cb->_error = nm_make_error(code, message);
                loggedByMakeError = YES;
            }
        }
        if (loggedByMakeError) return;
    }
    nm_v2_oslog_err("[NM-V2 MTL4] %s", message.UTF8String ?: "(null)");
}

static inline bool nm_v2_mtl4_valid_span(NMV2Buffer *buf, NSUInteger offset, NSUInteger size) {
    return buf && buf->_res.token_id && offset <= buf->_length && size <= buf->_length - offset;
}

static NMCPUICB *nm4_icb(id<MTLCommandBuffer> cb, id buffer, NSRange range) {
    NMCPUICB *icb = [buffer isKindOfClass:[NMCPUICB class]] ? buffer : nil;
    if (!icb || icb.storage.device != cb.device || range.location > icb.size ||
        range.length > icb.size - range.location) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Invalid CPU ICB or command range");
        return nil;
    }
    return icb;
}

static bool nm4_icb_range(id<MTLCommandBuffer> cb, MTLGPUAddress va, NSRange *range) {
    NSUInteger off = 0;
    auto buf = nm_v2_mtl4_lookup_buf_va(nm_v2_state(cb.device), va, &off);
    MTLIndirectCommandBufferExecutionRange args{};
    // CPU expansion cannot observe a pending GPU producer.
    if (!va || (va & 3) || !nm_v2_mtl4_valid_span(buf, off, sizeof(args)) ||
        buf.storageMode != MTLStorageModeShared || buf->_gpuEverWritten.load() || !buf.contents) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Expected CPU-authored shared ICB range");
        return false;
    }
    memcpy(&args, (const uint8_t *)buf.contents + off, sizeof(args));
    *range = NSMakeRange(args.location, args.length);
    return true;
}

static void nm4_sample(id<MTLCommandBuffer> underlying, id<MTL4CounterHeap> heap, NSUInteger index) {
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)underlying;
    if (!cb || !cb->_batch) return;
    if (![heap isKindOfClass:[NMV2MTL4CounterHeap class]] ||
        ((NMV2MTL4CounterHeap *)heap)->_device != cb.device || index >= heap.count) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Invalid timestamp heap/index");
        return;
    }
    __unsafe_unretained NMV2Buffer *ticks = ((NMV2MTL4CounterHeap *)heap)->_ticks;
    // This allocation is exclusive to the heap. Register a conservative
    // write once per batch, but emit every timestamp at its original position.
    if (cb->_batchTimestampStorage != ticks) {
        std::vector<NMV2CmdPhysAccess> accesses;
        nm_v2_append_buffer_subrange_access(accesses, ticks, 0, ticks->_length, YES);
        if (![cb _recordCommandAccesses:accesses allowSplit:YES outDidSplit:nullptr]) return;
        nm_v2_cb_retain_fast(cb, ticks);
        cb->_batchTimestampStorage = ticks;
    }
    auto &r = ticks->_res;
    int32_t rc = nm_v2_batch_write_timestamp(cb->_batch, r.token_id, r.token_generation,
                                            r.token_kind, r.token_flags, index * 8);
    if (rc != NM_V2_OK) {
        nm_v2_mtl4_report_cb_error(cb, rc, @"GPU timestamp recording failed");
        return;
    }
    cb->_hasGpuCommands = YES;
#if NM_V2_HOST_TEST
    // The host executes NOP IBs. Sample only when this segment retires.
    if (![cb _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *, uint64_t, NSError **) {
        uint64_t ns = nm_v2_mtl4_now_ns();
        ((uint64_t *)ticks->_res.cpu_ptr)[index] = ns / 625 * 12 + ns % 625 * 12 / 625;
        return YES;
    }]) nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"Mock clock segment failed");
#endif
}

static inline bool nm_v2_mtl4_valid_indices(NMV2Buffer *buf, NSUInteger offset, NSUInteger length,
                                            MTLIndexType type, NSUInteger count) {
    if (type != MTLIndexTypeUInt16 && type != MTLIndexTypeUInt32) return false;
    const NSUInteger elem = type == MTLIndexTypeUInt16 ? 2 : 4;
    return ((offset | length) & (elem - 1)) == 0 && count <= UINT32_MAX &&
           count <= length / elem && nm_v2_mtl4_valid_span(buf, offset, length);
}

static inline void nm_v2_mtl4_bind_render_table(id<MTLRenderCommandEncoder> enc,
                                                NMV2RenderCommandEncoder *re,
                                                NMV2MTL4ArgumentTable *table,
                                                NMV2MTL4StageCache *cache,
                                                BOOL isFrag) {
    if (!enc) return;
    const BOOL sameTable = (cache->table == table);
    if (!table) {
        if (sameTable && cache->bufMask == 0u &&
            cache->texMask[0] == 0ULL && cache->texMask[1] == 0ULL && cache->smpMask == 0u) {
            return;
        }
    } else if (sameTable && cache->gen == table->_gen) {
        return;
    }
    const BOOL doBufs = !sameTable || !table || cache->bufGen != table->_bufGen;
    const BOOL doTexs = !sameTable || !table || cache->texGen != table->_texGen;
    const BOOL doSmps = !sameTable || !table || cache->smpGen != table->_smpGen;
    if (!sameTable) cache->table = table;
    cache->gen = table ? table->_gen : 0ULL;
    cache->bufGen = table ? table->_bufGen : 0ULL;
    cache->texGen = table ? table->_texGen : 0ULL;
    cache->smpGen = table ? table->_smpGen : 0ULL;

    NMV2RenderSlotTable *slots = (re && !re->_ended) ? re->_slots : nullptr;
    NMV2CommandBuffer *ucb = re ? re->_cmdBuf : nil;

    if (doBufs) {
        auto unbindBuf = [&](unsigned i) {
            cache->bufAddr[i] = 0ULL;
            cache->bufStride[i] = 0u;
            cache->bufMask &= ~(1u << i);
            if (slots && i < kNMV2MaxComputeBufferSlots) {
                const uint32_t bit = 1u << i;
                if (isFrag) {
                    if (slots->fragmentTransientBuffers[i]) slots->fragmentTransientBuffers[i] = nil;
                    slots->fragmentBuffers[i] = nil;
                    slots->fragmentOffsets[i] = 0ULL;
                    slots->fragmentSizes[i] = 0ULL;
                    re->_fsBufMask &= ~bit;
                    re->_fsDirtyBufMask |= bit;
                    re->_fsDirectUboDirtyBufMask |= bit;
                } else {
                    if (slots->vertexTransientBuffers[i]) slots->vertexTransientBuffers[i] = nil;
                    slots->vertexBuffers[i] = nil;
                    slots->vertexOffsets[i] = 0ULL;
                    slots->vertexSizes[i] = 0ULL;
                    slots->vertexAttributeStrides[i] = 0u;
                    re->_vsBufMask &= ~bit;
                    re->_vsDirtyVbSlotMask |= bit;
                    re->_vsDirtyBufMask |= bit;
                    re->_vsDirectUboDirtyBufMask |= bit;
                }
            } else if (isFrag) {
                [enc setFragmentBuffer:nil offset:0u atIndex:i];
            } else {
                [enc setVertexBuffer:nil offset:0u atIndex:i];
            }
        };

        const uint32_t targetBufMask = table ? table->_bufMask : 0u;
        uint32_t clearBufs = cache->bufMask & ~targetBufMask;
        while (clearBufs) {
            const unsigned i = (unsigned)__builtin_ctz(clearBufs);
            clearBufs &= clearBufs - 1u;
            unbindBuf(i);
        }

        uint32_t bm = targetBufMask;
        while (bm) {
            const unsigned i = (unsigned)__builtin_ctz(bm);
            bm &= bm - 1u;
            const NMV2MTL4BufBinding &b = table->_buffers[i];
            if (b.tensor) {
                nm_v2_cb_retain_fast(ucb, b.tensor->_backingBuffer);
                [re useResource:b.tensor->_backingBuffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            }
            NMV2Buffer *buf = b.cachedBuf;
            if (!buf) {
                if (!b.tensor && b.gpuAddress) nm_v2_mtl4_report_cb_error(ucb, NM_V2_ERR_INVALID_ARG, @"Invalid buffer VA");
                if (cache->bufMask & (1u << i)) unbindBuf(i);
                continue;
            }
            if ((cache->bufMask & (1u << i)) &&
                cache->bufAddr[i] == b.gpuAddress && cache->bufStride[i] == b.attributeStride) {
                continue;
            }
            const NSUInteger prevStride = cache->bufStride[i];
            cache->bufAddr[i] = b.gpuAddress;
            cache->bufStride[i] = b.attributeStride;
            cache->bufMask |= (1u << i);
            if (slots && i < kNMV2MaxComputeBufferSlots && b.offset <= buf->_length) {
                const uint32_t bit = 1u << i;
                const uint64_t newSize = (uint64_t)(buf->_length - b.offset);
                if (isFrag) {
                    if (slots->fragmentBuffers[i] == buf && !slots->fragmentTransientBuffers[i]) {
                        slots->fragmentOffsets[i] = (uint64_t)b.offset;
                        slots->fragmentSizes[i] = newSize;
                        re->_fsBufMask |= bit;
                        re->_fsDirtyBufMask |= bit;
                        re->_fsDirectUboDirtyBufMask |= bit;
                    } else {
                        if (slots->fragmentTransientBuffers[i]) slots->fragmentTransientBuffers[i] = nil;
                        slots->fragmentBuffers[i] = buf;
                        slots->fragmentOffsets[i] = (uint64_t)b.offset;
                        slots->fragmentSizes[i] = newSize;
                        re->_fsBufMask |= bit;
                        re->_fsDirtyBufMask |= bit;
                        re->_fsDirectUboDirtyBufMask |= bit;
                        nm_v2_cb_retain_fast(ucb, buf);
                    }
                } else {
                    if (slots->vertexBuffers[i] == buf && !slots->vertexTransientBuffers[i]) {
                        slots->vertexOffsets[i] = (uint64_t)b.offset;
                        slots->vertexSizes[i] = newSize;
                        slots->vertexAttributeStrides[i] = (uint32_t)b.attributeStride;
                        re->_vsBufMask |= bit;
                        re->_vsDirtyVbSlotMask |= bit;
                        re->_vsDirtyBufMask |= bit;
                        re->_vsDirectUboDirtyBufMask |= bit;
                    } else {
                        if (slots->vertexTransientBuffers[i]) slots->vertexTransientBuffers[i] = nil;
                        slots->vertexBuffers[i] = buf;
                        slots->vertexOffsets[i] = (uint64_t)b.offset;
                        slots->vertexSizes[i] = newSize;
                        slots->vertexAttributeStrides[i] = (uint32_t)b.attributeStride;
                        re->_vsBufMask |= bit;
                        re->_vsDirtyVbSlotMask |= bit;
                        re->_vsDirtyBufMask |= bit;
                        re->_vsDirectUboDirtyBufMask |= bit;
                        nm_v2_cb_retain_fast(ucb, buf);
                    }
                }
            } else if (isFrag) {
                [enc setFragmentBuffer:buf offset:b.offset atIndex:i];
            } else if (b.attributeStride > 0u || prevStride > 0u) {
                [enc setVertexBuffer:buf
                              offset:b.offset
                     attributeStride:(b.attributeStride > 0u ? b.attributeStride : MTLAttributeStrideStatic)
                             atIndex:i];
            } else {
                [enc setVertexBuffer:buf offset:b.offset atIndex:i];
            }
        }
    }

    if (doTexs) {
        auto unbindTex = [&](unsigned i) {
            const unsigned w = i >> 6;
            const uint64_t bit = 1ULL << (i & 63u);
            cache->texRid[i] = 0ULL;
            cache->texMask[w] &= ~bit;
            if (slots && i < kNMV2MaxTextureSlots) {
                if (isFrag) {
                    slots->fragmentTextures[i] = nil;
                    if (i < 64u) re->_fsTexMaskLo &= ~bit;
                    else re->_fsTexMaskHi &= ~bit;
                    re->_fsBindlessDirty = YES;
                } else {
                    slots->vertexTextures[i] = nil;
                    if (i < 64u) re->_vsTexMaskLo &= ~bit;
                    else re->_vsTexMaskHi &= ~bit;
                    re->_vsBindlessDirty = YES;
                }
            } else if (isFrag) {
                [enc setFragmentTexture:nil atIndex:i];
            } else {
                [enc setVertexTexture:nil atIndex:i];
            }
        };

        for (unsigned w = 0u; w < 2u; ++w) {
            const uint64_t targetTexMask = table ? table->_texMask[w] : 0ULL;
            uint64_t clearTexs = cache->texMask[w] & ~targetTexMask;
            while (clearTexs) {
                const unsigned bit = (unsigned)__builtin_ctzll(clearTexs);
                clearTexs &= clearTexs - 1ULL;
                unbindTex((w << 6) | bit);
            }
            uint64_t tm = targetTexMask;
            while (tm) {
                const unsigned bit = (unsigned)__builtin_ctzll(tm);
                tm &= tm - 1ULL;
                const unsigned i = (w << 6) | bit;
                const uint64_t maskBit = 1ULL << bit;
                const NMV2MTL4TexBinding &t = table->_textures[i];
                NMV2Texture *tex = t.cachedTex;
                if (!tex) {
                    if (t.rid) nm_v2_mtl4_report_cb_error(ucb, NM_V2_ERR_INVALID_ARG, @"Invalid texture RID");
                    if (cache->texMask[w] & maskBit) unbindTex(i);
                    continue;
                }
                if ((cache->texMask[w] & maskBit) && cache->texRid[i] == t.rid) continue;
                cache->texRid[i] = t.rid;
                cache->texMask[w] |= maskBit;
                if (slots && i < kNMV2MaxTextureSlots) {
                    if (__builtin_expect(tex->_hasIosurfaceBacking, 0) && ucb) {
                        [ucb _recordLinearAnchorUse:tex];
                    }
                    if (__builtin_expect(tex->_ycbcrSourceTex != nil, 0)) {
                        nm_v2_refresh_ycbcr_rgb_texture(tex, ucb);
                    }
                    if (isFrag) {
                        slots->fragmentTextures[i] = tex;
                        if (i < 64u) re->_fsTexMaskLo |= maskBit;
                        else re->_fsTexMaskHi |= maskBit;
                        re->_fsBindlessDirty = YES;
                    } else {
                        slots->vertexTextures[i] = tex;
                        if (i < 64u) re->_vsTexMaskLo |= maskBit;
                        else re->_vsTexMaskHi |= maskBit;
                        re->_vsBindlessDirty = YES;
                    }
                    nm_v2_cb_retain_fast(ucb, tex);
                } else if (isFrag) {
                    [enc setFragmentTexture:tex atIndex:i];
                } else {
                    [enc setVertexTexture:tex atIndex:i];
                }
            }
        }
    }

    if (doSmps) {
        auto unbindSmp = [&](unsigned i) {
            cache->smpRid[i] = 0ULL;
            cache->smpMask &= ~(1u << i);
            if (slots && i < kNMV2MaxSamplerSlots) {
                const uint16_t sbit = (uint16_t)(1u << i);
                if (isFrag) {
                    slots->fragmentSamplers[i] = nil;
                    re->_fsSampMask &= (uint16_t)~sbit;
                    re->_fsBindlessDirty = YES;
                } else {
                    slots->vertexSamplers[i] = nil;
                    re->_vsSampMask &= (uint16_t)~sbit;
                    re->_vsBindlessDirty = YES;
                }
            } else if (isFrag) {
                [enc setFragmentSamplerState:nil atIndex:i];
            } else {
                [enc setVertexSamplerState:nil atIndex:i];
            }
        };

        const uint32_t targetSmpMask = table ? table->_smpMask : 0u;
        uint32_t clearSmps = cache->smpMask & ~targetSmpMask;
        while (clearSmps) {
            const unsigned i = (unsigned)__builtin_ctz(clearSmps);
            clearSmps &= clearSmps - 1u;
            unbindSmp(i);
        }

        uint32_t sm = targetSmpMask;
        while (sm) {
            const unsigned i = (unsigned)__builtin_ctz(sm);
            sm &= sm - 1u;
            const NMV2MTL4SmpBinding &s = table->_samplers[i];
            NMV2SamplerState *smp = s.cachedSmp;
            if (!smp) {
                if (s.rid) nm_v2_mtl4_report_cb_error(ucb, NM_V2_ERR_INVALID_ARG, @"Invalid sampler RID");
                if (cache->smpMask & (1u << i)) unbindSmp(i);
                continue;
            }
            if ((cache->smpMask & (1u << i)) && cache->smpRid[i] == s.rid) continue;
            cache->smpRid[i] = s.rid;
            cache->smpMask |= (1u << i);
            if (slots && i < kNMV2MaxSamplerSlots) {
                const uint16_t sbit = (uint16_t)(1u << i);
                if (isFrag) {
                    slots->fragmentSamplers[i] = smp;
                    re->_fsSampMask |= sbit;
                    re->_fsBindlessDirty = YES;
                } else {
                    slots->vertexSamplers[i] = smp;
                    re->_vsSampMask |= sbit;
                    re->_vsBindlessDirty = YES;
                }
                nm_v2_cb_retain_fast(ucb, smp);
            } else if (isFrag) {
                [enc setFragmentSamplerState:smp atIndex:i];
            } else {
                [enc setVertexSamplerState:smp atIndex:i];
            }
        }
    }
}

static inline void nm_v2_mtl4_replay_saved_state(NMV2MTL4RenderCommandEncoder *self,
                                                 id<MTLRenderCommandEncoder> enc) {
    const NMV2MTL4RenderSavedState &st = self->_savedState;
    const uint32_t m = st.validMask;
    if ((m & NMV2MTL4RenderSavedState::kPso) && self->_savedPso) {
        [enc setRenderPipelineState:self->_savedPso];
    }
    if ((m & NMV2MTL4RenderSavedState::kViewports) && st.viewportCount > 0u) {
        if (st.viewportCount == 1u) [enc setViewport:st.viewports[0]];
        else [enc setViewports:st.viewports count:st.viewportCount];
    }
    if (m & NMV2MTL4RenderSavedState::kAmp) {
        [enc setVertexAmplificationCount:st.ampCount
                            viewMappings:st.ampHasMappings ? st.ampMappings : nullptr];
    }
    if (m & NMV2MTL4RenderSavedState::kCull) [enc setCullMode:st.cullMode];
    if (m & NMV2MTL4RenderSavedState::kDepthClip) [enc setDepthClipMode:st.depthClipMode];
    if (m & NMV2MTL4RenderSavedState::kDepthBias) {
        [enc setDepthBias:st.depthBias slopeScale:st.depthSlopeScale clamp:st.depthClamp];
    }
    if ((m & NMV2MTL4RenderSavedState::kDepthBounds) &&
        [enc respondsToSelector:@selector(setDepthTestMinBound:maxBound:)]) {
        [enc setDepthTestMinBound:st.depthMinBound maxBound:st.depthMaxBound];
    }
    if ((m & NMV2MTL4RenderSavedState::kScissors) && st.scissorCount > 0u) {
        if (st.scissorCount == 1u) [enc setScissorRect:st.scissors[0]];
        else [enc setScissorRects:st.scissors count:st.scissorCount];
    }
    if (m & NMV2MTL4RenderSavedState::kFillMode) [enc setTriangleFillMode:st.fillMode];
    if (m & NMV2MTL4RenderSavedState::kBlendColor) {
        [enc setBlendColorRed:st.blendR green:st.blendG blue:st.blendB alpha:st.blendA];
    }
    if (m & NMV2MTL4RenderSavedState::kDss) [enc setDepthStencilState:self->_savedDss];
    if (m & NMV2MTL4RenderSavedState::kStencilRef) {
        [enc setStencilFrontReferenceValue:st.stencilFront backReferenceValue:st.stencilBack];
    }
    if (m & NMV2MTL4RenderSavedState::kVisResult) {
        [enc setVisibilityResultMode:st.visMode offset:st.visOffset];
    }
    if (m & NMV2MTL4RenderSavedState::kFrontFacing) [enc setFrontFacingWinding:st.frontFacing];
}

static inline id<MTLRenderCommandEncoder> nm_v2_mtl4_ensure_render_enc(NMV2MTL4RenderCommandEncoder *self) {
    if (self->_enc) return self->_enc;
    if (self->_ended || !self->_underlyingCB || !self->_origRpd) return nil;
    MTLRenderPassDescriptor *rpd = self->_origRpd;
    if (self->_inheritMap && !self->_colorMapIdentity) {
        // Load actions belong to the physical pass even for unmapped clear-only targets.
        for (NSUInteger p=0;p<8;p++) {
            auto a=self->_origRpd.colorAttachments[p];
            if (self->_physicalToLogical[p]<8 || !a.texture || a.loadAction!=MTLLoadActionClear ||
                a.storeAction!=MTLStoreActionStore || a.texture.storageMode==MTLStorageModeMemoryless) continue;
            auto clear=[MTLRenderPassDescriptor renderPassDescriptor];
            clear.colorAttachments[0]=a;
            auto enc=[self->_underlyingCB renderCommandEncoderWithDescriptor:clear];
            if (!enc) return nil;
            [enc endEncoding];
            a.loadAction=MTLLoadActionLoad;
        }
        rpd = [self->_origRpd copy];
        rpd.rasterizationRateMap = self->_origRpd.rasterizationRateMap;
        for (NSUInteger l = 0u; l < 8u; ++l) {
            const NSUInteger p = self->_logicalToPhysical[l];
            rpd.colorAttachments[l] = (p < 8u)
                ? self->_origRpd.colorAttachments[p]
                : nil;
        }
    }
    id<MTLRenderCommandEncoder> enc = [self->_underlyingCB renderCommandEncoderWithDescriptor:rpd];
    if (!enc) return nil;
    self->_enc = enc;
    self->_rawEnc = [enc isKindOfClass:[NMV2RenderCommandEncoder class]]
        ? (NMV2RenderCommandEncoder *)enc : nil;
    if (self->_label) enc.label = self->_label;
    if (self->_hasSplitSubpass) {
        nm_v2_mtl4_replay_saved_state(self, enc);
        if (self->_priorQueries && self->_savedState.visMode != MTLVisibilityResultModeDisabled &&
            self->_savedState.visOffset < rpd.visibilityResultBuffer.length)
            [self->_segmentQueries addIndex:self->_savedState.visOffset / 8];
    }
    if (!self->_hasSplitSubpass && (self->_savedState.validMask & NMV2MTL4RenderSavedState::kPso))
        [enc setRenderPipelineState:self->_savedPso];
    if (!self->_hasSplitSubpass && self->_savedState.scissorCount) {
        const auto &st = self->_savedState;
        if (st.scissorCount == 1) [enc setScissorRect:st.scissors[0]];
        else [enc setScissorRects:st.scissors count:st.scissorCount];
    }
    if (self->_pendingState && self->_pendingState.count > 0u) {
        for (void (^block)(id<MTLRenderCommandEncoder>) in self->_pendingState) {
            block(enc);
        }
        [self->_pendingState removeAllObjects];
    }
    return enc;
}

static inline void nm_v2_mtl4_defer_or_apply(NMV2MTL4RenderCommandEncoder *self,
                                             void (^block)(id<MTLRenderCommandEncoder>)) {
    if (self->_ended) return;
    if (self->_enc) {
        block(self->_enc);
        return;
    }
    if (!self->_pendingState) {
        self->_pendingState = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    [self->_pendingState addObject:[block copy]];
}

static inline __attribute__((always_inline)) void
nm_v2_mtl4_flush_render_tables(__unsafe_unretained NMV2MTL4RenderCommandEncoder *self) {
    if (!self->_enc && !nm_v2_mtl4_ensure_render_enc(self)) return;
    const bool vertexCurrent=self->_vCache.current(self->_vt);
    const bool fragmentCurrent=self->_fCache.current(self->_ft);
    if (vertexCurrent && fragmentCurrent) return;
    // A streaming fragment constant changes address every draw. The
    // bound slot owns the resource, so these offset updates need no ARC.
    __unsafe_unretained NMV2RenderCommandEncoder *re = self->_rawEnc;
    auto *cache = &self->_fCache;
    __unsafe_unretained NMV2MTL4ArgumentTable *ft = self->_ft;
    if (re && !re->_ended && re->_slots && cache->bufMask == 1 &&
        vertexCurrent && cache->offsetsOnly(ft)) {
        const auto &b = ft->_buffers[0];
        auto *slots = re->_slots;
        if (b.cachedBuf && !b.tensor && slots->fragmentBuffers[0] == b.cachedBuf &&
            !slots->fragmentTransientBuffers[0] && b.offset <= b.cachedBuf->_length) {
            slots->fragmentOffsets[0] = b.offset;
            slots->fragmentSizes[0] = b.cachedBuf->_length - b.offset;
            re->_fsBufMask |= 1u;
            re->_fsDirtyBufMask |= 1u;
            re->_fsDirectUboDirtyBufMask |= 1u;
            cache->bufAddr[0] = b.gpuAddress;
            cache->bufStride[0] = b.attributeStride;
            cache->gen = ft->_gen;
            cache->bufGen = ft->_bufGen;
            return;
        }
    }
    if (!vertexCurrent && (self->_vt || self->_vCache.table)) {
        nm_v2_mtl4_bind_render_table(self->_enc, self->_rawEnc, self->_vt, &self->_vCache, NO);
    }
    if (!fragmentCurrent && (self->_ft || self->_fCache.table)) {
        nm_v2_mtl4_bind_render_table(self->_enc, self->_rawEnc, self->_ft, &self->_fCache, YES);
    }
}

@implementation NMV2MTL4RenderCommandEncoder
- (instancetype)initWithDevice:(id<MTLDevice>)device
                 commandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB
                       origRpd:(MTLRenderPassDescriptor *)origRpd {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _devState = nm_v2_state(device);
    [self _resetForCommandBuffer:cmdBuf underlyingCB:underlyingCB origRpd:origRpd];
    return self;
}

- (void)_resetForCommandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB
                       origRpd:(MTLRenderPassDescriptor *)origRpd {
    _cmdBuf = cmdBuf;
    _underlyingCB = underlyingCB;
    _suspending = NO;
    _origRpd = origRpd; // Exclusive until endEncoding releases the descriptor.
    _priorQueries = origRpd.visibilityResultBuffer && origRpd.visibilityResultType == MTLVisibilityResultTypeReset
        ? [NSMutableIndexSet indexSet] : nil;
    _segmentQueries = _priorQueries ? [NSMutableIndexSet indexSet] : nil;
    if (_pendingState) [_pendingState removeAllObjects];
    _enc = nil;
    _rawEnc = nil;
    _meshPipeline=nil; _ot=nil; _mt=nil;
    _tilePipeline = nil;
    _savedPso = nil;
    _savedDss = nil;
    _savedState.reset();
    for (NSUInteger i = 0u; i < 8u; ++i) {
        _logicalToPhysical[i] = (uint8_t)i;
        _physicalToLogical[i] = (uint8_t)i;
    }
    _inheritMap = NO;
    _colorMapIdentity = YES;
    _hasSplitSubpass = NO;
    _label = nil;
    _vt = nil;
    _ft = nil;
    _tt = nil;
    _tileMemory=0;
    _tileDispatched=NO;
    memset(_objectMemory,0,sizeof(_objectMemory));
    // A recycled wrapper targets fresh slots. Even a different table can
    // share addresses with the last pass and hit the per-slot delta checks.
    _fCache.reset();
    _vCache.reset();
    _lastIdxEpoch = 0ULL;
    _lastIdxBaseVa = 0ULL;
    _lastIdxEndVa = 0ULL;
    _lastIdxBuf = nil;
    _ended = NO;
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    _label = [label copy];
    if (_label && _enc) _enc.label = _label;
}
- (nullable id<MTL4CommandBuffer>)commandBuffer { return (id<MTL4CommandBuffer>)_cmdBuf; }
- (NSUInteger)tileWidth { return _origRpd.tileWidth ?: 32; }
- (NSUInteger)tileHeight { return _origRpd.tileHeight ?: 32; }

- (NMV2Buffer *)_resolveDrawBuf:(uint64_t)gpuVa outOffset:(NSUInteger *)outOff {
    const uint64_t curEpoch = gNmV2Mtl4BufEpoch.load(std::memory_order_acquire);
    if (_lastIdxBuf && _lastIdxEpoch == curEpoch &&
        gpuVa >= _lastIdxBaseVa && gpuVa < _lastIdxEndVa) {
        *outOff = (NSUInteger)(gpuVa - _lastIdxBaseVa);
        return _lastIdxBuf;
    }
    uint64_t bva = 0ULL, eva = 0ULL;
    NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va_ex(_devState, gpuVa, outOff, &bva, &eva);
    if (buf) {
        _lastIdxBuf = buf;
        _lastIdxBaseVa = bva;
        _lastIdxEndVa = eva;
        _lastIdxEpoch = curEpoch;
    }
    return buf;
}

- (void)_flushArgumentTables {
    nm_v2_mtl4_flush_render_tables(self);
}

- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable atStages:(MTLRenderStages)stages {
    if (_ended) return;
    if (argumentTable && (![argumentTable isKindOfClass:NMV2MTL4ArgumentTable.class] ||
                          argumentTable.device != _device)) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid render argument table");
        return;
    }
    // Contents remain generation-checked at draw time, even for the same table.
    if ((!(stages & MTLRenderStageVertex) || argumentTable == _vt) &&
        (!(stages & MTLRenderStageFragment) || argumentTable == _ft) &&
        (!(stages & MTLRenderStageObject) || argumentTable == _ot) &&
        (!(stages & MTLRenderStageMesh) || argumentTable == _mt) &&
        (!(stages & MTLRenderStageTile) || argumentTable == _tt)) return;
    NMV2MTL4ArgumentTable *t = [argumentTable isKindOfClass:[NMV2MTL4ArgumentTable class]]
        ? (NMV2MTL4ArgumentTable *)argumentTable : nil;
    if (stages & MTLRenderStageVertex) _vt = t;
    if (stages & MTLRenderStageFragment) _ft = t;
    if (stages & MTLRenderStageObject) _ot = t;
    if (stages & MTLRenderStageMesh) _mt = t;
    if (stages & MTLRenderStageTile) _tt = t;
}

- (void)_splitRenderPass {
    // Only attachments actually used in the previous mapping have contents
    // to reload. Leave clear actions intact for newly mapped attachments.
    for (NSUInteger l = 0; l < 8; ++l) {
        const uint8_t p = _inheritMap ? _logicalToPhysical[l] : uint8_t(l);
        if (p >= 8 || !_origRpd.colorAttachments[p].texture) continue;
        const auto action = _origRpd.colorAttachments[p].storeAction;
        const bool resolve = action == MTLStoreActionMultisampleResolve ||
                             action == MTLStoreActionStoreAndMultisampleResolve;
        [_enc setColorStoreAction:resolve ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionStore
                          atIndex:l];
        _origRpd.colorAttachments[p].loadAction = MTLLoadActionLoad;
    }
    if (_origRpd.depthAttachment.texture) {
        [_enc setDepthStoreAction:MTLStoreActionStore];
        _origRpd.depthAttachment.loadAction = MTLLoadActionLoad;
    }
    if (_origRpd.stencilAttachment.texture) {
        [_enc setStencilStoreAction:MTLStoreActionStore];
        _origRpd.stencilAttachment.loadAction = MTLLoadActionLoad;
    }
    [_enc endEncoding];
    _enc = nil;
    _rawEnc = nil;
    if (_priorQueries) {
        [_priorQueries addIndexes:_segmentQueries];
        [_segmentQueries removeAllIndexes];
        _origRpd.visibilityResultType = MTLVisibilityResultTypeAccumulate;
    }
    _vCache.reset();
    _fCache.reset();
    _hasSplitSubpass = YES;
}

- (void)setColorAttachmentMap:(nullable MTLLogicalToPhysicalColorAttachmentMap *)mapping {
    if (_ended) return;
    id errCb = _rawEnc ? _rawEnc->_cmdBuf : _underlyingCB;
    uint8_t l2p[8];
    uint8_t p2l[8];
    uint8_t rawMap[8];
    uint8_t usedPhys = 0u;
    for (NSUInteger i = 0u; i < 8u; ++i) {
        l2p[i] = 0xFFu;
        p2l[i] = 0xFFu;
        rawMap[i] = (uint8_t)i;
    }
    uint8_t active = 0;
    auto colors = _origRpd.colorAttachments;
    for (NSUInteger l = 0; l < 8; ++l) {
        auto slot = colors[l];
        if (slot.texture || slot.resolveTexture) active |= uint8_t(1u << l);
        if (!mapping) continue;
        NSUInteger p = [mapping getPhysicalIndexForLogicalIndex:l];
        if (p >= 8 && p != NSNotFound) {
            nm_v2_mtl4_report_cb_error(errCb, NM_V2_ERR_INVALID_ARG,
                                       @"MTL4 setColorAttachmentMap: physical index out of range");
            return;
        }
        rawMap[l] = p == NSNotFound ? 0xff : uint8_t(p);
    }
    // Explicit remaps win over default identity entries.
    for (bool identity : {false, true}) {
        for (uint8_t l = 0; l < 8; ++l) {
            uint8_t p = rawMap[l];
            if (p >= 8 || (p == l) != identity || !(active & (1u << p)) ||
                (usedPhys & (1u << p))) continue;
            usedPhys |= uint8_t(1u << p);
            l2p[l] = p;
            p2l[p] = l;
        }
    }
    BOOL isIdentity = YES;
    for (uint8_t l = 0; l < 8; ++l) {
        // A hole and an unused identity slot are physically equivalent.
        if (l2p[l] == 0xff && !(active & (1u << l))) l2p[l] = l;
        if (l2p[l] != l) isIdentity = NO;
    }
    if (!memcmp(l2p, _logicalToPhysical, sizeof(l2p))) return;
    if (_enc) [self _splitRenderPass];
    for (NSUInteger i = 0u; i < 8u; ++i) {
        _logicalToPhysical[i] = l2p[i];
        _physicalToLogical[i] = p2l[i];
    }
    _colorMapIdentity = isIdentity;
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    _meshPipeline=nil;
    const bool raster = object_getClass(pipelineState) == NMV2RenderPipelineState.class;
    if (!raster && [pipelineState isKindOfClass:[NMV2MeshPipeline class]]) {
        _tilePipeline=nil;
        if (pipelineState.device!=_device) {
            nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_INVALID_ARG,@"Foreign mesh pipeline");
            return;
        }
        _meshPipeline=(NMV2MeshPipeline *)pipelineState;
        return;
    }
    if (!raster && [pipelineState isKindOfClass:[NMV2TilePipeline class]]) {
        if (pipelineState.device!=_device) {
            nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_INVALID_ARG,@"Foreign tile pipeline");
            return;
        }
        _tilePipeline=(NMV2TilePipeline *)pipelineState;
        return;
    }
    _tilePipeline=nil;
    // Classic and default MTL4 PSOs use identity even if the encoder has a map.
    BOOL inherit = (raster || [pipelineState isKindOfClass:NMV2RenderPipelineState.class]) &&
        ((NMV2RenderPipelineState *)pipelineState)->_nm4InheritMap;
    if (_enc && !_colorMapIdentity && inherit != _inheritMap) [self _splitRenderPass];
    _inheritMap = inherit;
    _savedPso = pipelineState;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kPso;
    if (_enc) [_enc setRenderPipelineState:pipelineState];
}
- (void)setViewport:(MTLViewport)viewport {
    _savedState.viewports[0] = viewport;
    _savedState.viewportCount = 1u;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kViewports;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setViewport:viewport];
    });
}
- (void)setViewports:(const MTLViewport *)viewports count:(NSUInteger)count {
    if (!viewports || count == 0u) return;
    const uint32_t saveN = (uint32_t)(count < 16u ? count : 16u);
    std::memcpy(_savedState.viewports, viewports, saveN * sizeof(MTLViewport));
    _savedState.viewportCount = saveN;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kViewports;
    NSData *data = [NSData dataWithBytes:viewports length:count * sizeof(MTLViewport)];
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setViewports:(const MTLViewport *)data.bytes count:count];
    });
}
- (void)setVertexAmplificationCount:(NSUInteger)count
                       viewMappings:(nullable const MTLVertexAmplificationViewMapping *)viewMappings {
    if (count == 0 || count > 16) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid amplification count");
        return;
    }
    _savedState.ampCount = (uint32_t)count;
    _savedState.ampHasMappings = (viewMappings != nullptr && count > 0u);
    if (_savedState.ampHasMappings) {
        const uint32_t saveN = (uint32_t)(count < 16u ? count : 16u);
        std::memcpy(_savedState.ampMappings, viewMappings, saveN * sizeof(MTLVertexAmplificationViewMapping));
    }
    _savedState.validMask |= NMV2MTL4RenderSavedState::kAmp;
    NSData *data = (viewMappings && count > 0u)
        ? [NSData dataWithBytes:viewMappings length:count * sizeof(MTLVertexAmplificationViewMapping)]
        : nil;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setVertexAmplificationCount:count
                          viewMappings:data ? (const MTLVertexAmplificationViewMapping *)data.bytes : nullptr];
    });
}
- (void)setCullMode:(MTLCullMode)cullMode {
    _savedState.cullMode = cullMode;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kCull;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setCullMode:cullMode];
    });
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    _savedState.depthClipMode = depthClipMode;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kDepthClip;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setDepthClipMode:depthClipMode];
    });
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    _savedState.depthBias = depthBias;
    _savedState.depthSlopeScale = slopeScale;
    _savedState.depthClamp = clamp;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kDepthBias;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setDepthBias:depthBias slopeScale:slopeScale clamp:clamp];
    });
}
- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound {
    if (!std::isfinite(minBound) || !std::isfinite(maxBound) ||
        minBound < 0.0f || maxBound > 1.0f || minBound > maxBound) {
        nm_v2_mtl4_report_cb_error(_rawEnc ? _rawEnc->_cmdBuf : _underlyingCB, NM_V2_ERR_INVALID_ARG,
                                   @"MTL4 setDepthTestMinBound:maxBound: invalid range");
        return;
    }
    _savedState.depthMinBound = minBound;
    _savedState.depthMaxBound = maxBound;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kDepthBounds;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        if ([e respondsToSelector:@selector(setDepthTestMinBound:maxBound:)]) {
            [e setDepthTestMinBound:minBound maxBound:maxBound];
        }
    });
}
- (void)setScissorRect:(MTLScissorRect)rect {
    if (_ended) return;
    _savedState.scissors[0] = rect;
    _savedState.scissorCount = 1u;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kScissors;
    if (__builtin_expect(_rawEnc != nil, 1)) nm4_set_scissor(_rawEnc, rect);
    else if (_enc) [_enc setScissorRect:rect];
    // First encoder creation replays the last saved scissors without a heap block.
}
- (void)setScissorRects:(const MTLScissorRect *)scissorRects count:(NSUInteger)count {
    if (_ended || !scissorRects || !count) return;
    if (count > 16) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Too many scissors");
        return;
    }
    std::memcpy(_savedState.scissors, scissorRects, count * sizeof(MTLScissorRect));
    _savedState.scissorCount = (uint32_t)count;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kScissors;
    if (_enc) [_enc setScissorRects:scissorRects count:count];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    _savedState.fillMode = fillMode;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kFillMode;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setTriangleFillMode:fillMode];
    });
}
- (void)setBlendColorRed:(float)red green:(float)green blue:(float)blue alpha:(float)alpha {
    _savedState.blendR = red;
    _savedState.blendG = green;
    _savedState.blendB = blue;
    _savedState.blendA = alpha;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kBlendColor;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setBlendColorRed:red green:green blue:blue alpha:alpha];
    });
}
- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)depthStencilState {
    _savedDss = depthStencilState;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kDss;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setDepthStencilState:depthStencilState];
    });
}
- (void)setStencilReferenceValue:(uint32_t)referenceValue {
    _savedState.stencilFront = referenceValue;
    _savedState.stencilBack = referenceValue;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kStencilRef;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setStencilReferenceValue:referenceValue];
    });
}
- (void)setStencilFrontReferenceValue:(uint32_t)frontReferenceValue
                   backReferenceValue:(uint32_t)backReferenceValue {
    _savedState.stencilFront = frontReferenceValue;
    _savedState.stencilBack = backReferenceValue;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kStencilRef;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setStencilFrontReferenceValue:frontReferenceValue backReferenceValue:backReferenceValue];
    });
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
    if (_ended) return;
    if (_priorQueries && mode != MTLVisibilityResultModeDisabled &&
        offset < _origRpd.visibilityResultBuffer.length && !(offset & 7)) {
        const NSUInteger slot = offset / 8;
        // Native visibility mode is pass-wide. Separate first-use resets from
        // revisits when both occur after a remap.
        auto type = [_priorQueries containsIndex:slot] ? MTLVisibilityResultTypeAccumulate
                                                      : MTLVisibilityResultTypeReset;
        if (_enc && type != _origRpd.visibilityResultType) [self _splitRenderPass];
        _origRpd.visibilityResultType = type;
        [_segmentQueries addIndex:slot];
    }
    _savedState.visMode = mode;
    _savedState.visOffset = offset;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kVisResult;
    if (_priorQueries && _hasSplitSubpass) {
        [nm_v2_mtl4_ensure_render_enc(self) setVisibilityResultMode:mode offset:offset];
        return;
    }
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setVisibilityResultMode:mode offset:offset];
    });
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    if (_suspending) storeAction = MTLStoreActionStore;
    if (colorAttachmentIndex >= 8u) {
        nm_v2_mtl4_report_cb_error(_rawEnc ? _rawEnc->_cmdBuf : _underlyingCB, NM_V2_ERR_INVALID_ARG,
                                   @"MTL4 setColorStoreAction:atIndex: index out of range");
        return;
    }
    if (_origRpd) _origRpd.colorAttachments[colorAttachmentIndex].storeAction = storeAction;
    const NSUInteger mapped = (!_inheritMap || _colorMapIdentity) ? colorAttachmentIndex : _physicalToLogical[colorAttachmentIndex];
    if (mapped < 8u) {
        [nm_v2_mtl4_ensure_render_enc(self) setColorStoreAction:storeAction atIndex:mapped];
    }
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    if (_suspending) storeAction = MTLStoreActionStore;
    if (_origRpd) _origRpd.depthAttachment.storeAction = storeAction;
    [nm_v2_mtl4_ensure_render_enc(self) setDepthStoreAction:storeAction];
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    if (_suspending) storeAction = MTLStoreActionStore;
    if (_origRpd) _origRpd.stencilAttachment.storeAction = storeAction;
    [nm_v2_mtl4_ensure_render_enc(self) setStencilStoreAction:storeAction];
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    _savedState.frontFacing = frontFacingWinding;
    _savedState.validMask |= NMV2MTL4RenderSavedState::kFrontFacing;
    nm_v2_mtl4_defer_or_apply(self, ^(id<MTLRenderCommandEncoder> e) {
        [e setFrontFacingWinding:frontFacingWinding];
    });
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    // A single compute dispatch can consume the pass allocation at
    // offset zero. It cannot keep it live across separate dispatches.
    if (index || offset || (length&15) || length>32768 || length>_origRpd.threadgroupMemoryLength) {
        nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_UNSUPPORTED,@"Unsupported tile memory range");
        return;
    }
    _tileMemory=length;
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (index>=kNMV2MaxComputeBufferSlots || length>32768 || (length&15)) {
        nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_UNSUPPORTED,@"Unsupported object memory range");
        return;
    }
    _objectMemory[index]=length;
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount {
    if (vertexCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    if (__builtin_expect(_rawEnc != nil, 1))
        return nm4_draw_direct(_rawEnc, primitiveType, vertexStart, vertexCount, 1, 0);
    [_enc drawPrimitives:primitiveType vertexStart:vertexStart vertexCount:vertexCount instanceCount:1 baseInstance:0];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount {
    if (vertexCount == 0u || instanceCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    if (__builtin_expect(_rawEnc != nil, 1))
        return nm4_draw_direct(_rawEnc, primitiveType, vertexStart, vertexCount, instanceCount, 0);
    [_enc drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:instanceCount baseInstance:0];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (vertexCount == 0u || instanceCount == 0u) return;
    nm_v2_mtl4_flush_render_tables(self);
    if (__builtin_expect(_rawEnc != nil, 1))
        return nm4_draw_direct(_rawEnc, primitiveType, vertexStart, vertexCount, instanceCount, baseInstance);
    [_enc drawPrimitives:primitiveType
             vertexStart:vertexStart
             vertexCount:vertexCount
           instanceCount:instanceCount
            baseInstance:baseInstance];
}

- (void)drawPrimitives:(MTLPrimitiveType)primitiveType indirectBuffer:(MTLGPUAddress)indirectBuffer {
    NSUInteger off = 0u;
    NMV2Buffer *buf = [self _resolveDrawBuf:indirectBuffer outOffset:&off];
    if ((indirectBuffer & 3) || !nm_v2_mtl4_valid_span(buf, off, sizeof(MTLDrawPrimitivesIndirectArguments))) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid indirect draw arguments");
        return;
    }
    nm_v2_mtl4_flush_render_tables(self);
    [_enc drawPrimitives:primitiveType indirectBuffer:buf indirectBufferOffset:off];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength {
    if (indexCount == 0u) return;
    NSUInteger off = 0u;
    NMV2Buffer *buf = [self _resolveDrawBuf:indexBuffer outOffset:&off];
    if (!nm_v2_mtl4_valid_indices(buf, off, indexBufferLength, indexType, indexCount)) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid index buffer range");
        return;
    }
    nm_v2_mtl4_flush_render_tables(self);
    [_enc drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:buf
              indexBufferOffset:off instanceCount:1 baseVertex:0 baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
                instanceCount:(NSUInteger)instanceCount {
    if (indexCount == 0u || instanceCount == 0u) return;
    NSUInteger off = 0u;
    NMV2Buffer *buf = [self _resolveDrawBuf:indexBuffer outOffset:&off];
    if (!nm_v2_mtl4_valid_indices(buf, off, indexBufferLength, indexType, indexCount)) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid index buffer range");
        return;
    }
    nm_v2_mtl4_flush_render_tables(self);
    [_enc drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:buf
              indexBufferOffset:off
                  instanceCount:instanceCount baseVertex:0 baseInstance:0];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (indexCount == 0u || instanceCount == 0u) return;
    NSUInteger off = 0u;
    NMV2Buffer *buf = [self _resolveDrawBuf:indexBuffer outOffset:&off];
    if (!nm_v2_mtl4_valid_indices(buf, off, indexBufferLength, indexType, indexCount)) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid index buffer range");
        return;
    }
    nm_v2_mtl4_flush_render_tables(self);
    [_enc drawIndexedPrimitives:primitiveType
                     indexCount:indexCount
                      indexType:indexType
                    indexBuffer:buf
              indexBufferOffset:off
                  instanceCount:instanceCount
                     baseVertex:baseVertex
                   baseInstance:baseInstance];
}

- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(MTLGPUAddress)indexBuffer
            indexBufferLength:(NSUInteger)indexBufferLength
               indirectBuffer:(MTLGPUAddress)indirectBuffer {
    NSUInteger idxOff = 0u, indOff = 0u;
    NMV2Buffer *idxBuf = [self _resolveDrawBuf:indexBuffer outOffset:&idxOff];
    NMV2Buffer *indBuf = [self _resolveDrawBuf:indirectBuffer outOffset:&indOff];
    if (!nm_v2_mtl4_valid_indices(idxBuf, idxOff, indexBufferLength, indexType, 1) ||
        (indirectBuffer & 3) || !nm_v2_mtl4_valid_span(indBuf, indOff, sizeof(MTLDrawIndexedPrimitivesIndirectArguments))) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid indirect indexed draw range");
        return;
    }
    nm_v2_mtl4_flush_render_tables(self);
    [_rawEnc drawIndexedPrimitives:primitiveType indexType:indexType indexBuffer:idxBuf
                indexBufferOffset:idxOff indirectBuffer:indBuf indirectBufferOffset:indOff
                       indexLimit:indexBufferLength];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (nm_gpu_records(buffer, NO)) {
        nm_v2_mtl4_flush_render_tables(self);
        [_enc executeCommandsInBuffer:buffer withRange:range];
        return;
    }
    NMCPUICB *icb = nm4_icb(_underlyingCB, buffer, range);
    if (!icb) return;
    if (icb.type != MTLIndirectCommandTypeDraw) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Wrong ICB encoder type");
        return;
    }
    for (NSUInteger i = range.location; i < NSMaxRange(range); ++i) {
        const auto cmd = icb.commands[i];
        if (!cmd.kind) continue;
        if (cmd.kind != icb.type || !_savedPso) {
            nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid ICB command or missing pipeline");
            return;
        }
        [self drawPrimitives:cmd.primitive vertexStart:cmd.first vertexCount:cmd.count
               instanceCount:cmd.instances baseInstance:cmd.base];
    }
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer indirectBuffer:(MTLGPUAddress)va {
    NSRange range{};
    if (nm4_icb_range(_underlyingCB, va, &range)) [self executeCommandsInBuffer:buffer withRange:range];
}

- (void)drawMeshThreadgroups:(MTLSize)grid
 threadsPerObjectThreadgroup:(MTLSize)objectSize
   threadsPerMeshThreadgroup:(MTLSize)meshSize {
    [self _drawMesh:grid objectSize:objectSize meshSize:meshSize indirect:nil offset:0];
}
- (void)_drawMesh:(MTLSize)grid objectSize:(MTLSize)objectSize meshSize:(MTLSize)meshSize
         indirect:(id<MTLBuffer>)input offset:(NSUInteger)offset {
    if (!grid.width || !grid.height || !grid.depth) return;
    auto p=_meshPipeline;
    auto valid=[](MTLSize t, MTLSize req, NSUInteger limit) {
        return t.width && t.height && t.depth && t.width<=limit/t.height/t.depth &&
            ((!req.width && !req.height && !req.depth) ||
             (t.width==req.width && t.height==req.height && t.depth==req.depth));
    };
    auto tex=_origRpd.colorAttachments[0].texture;
    if (!p || _ended || grid.width>65535/grid.height/grid.depth ||
        !tex || tex.storageMode==MTLStorageModeMemoryless || tex.sampleCount!=1 ||
        _origRpd.depthAttachment.texture || _origRpd.stencilAttachment.texture ||
        _origRpd.rasterizationRateMap || _origRpd.renderTargetArrayLength>1 ||
        !valid(meshSize,p->_meshSize,p->_meshLimit) ||
        (p->_objectKernel && !valid(objectSize,p->_objectSize,p->_objectLimit))) {
        nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_UNSUPPORTED,@"Invalid mesh dispatch or attachment");
        return;
    }
    NSUInteger groups=grid.width*grid.height*grid.depth;
    NSUInteger records=groups*p->_children;
    if (records>(64u<<20)/p->_stride || (p->_objectKernel && groups>256)) {
        nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_UNSUPPORTED,@"Mesh scratch budget exceeded");
        return;
    }
    id<MTLBuffer> payload=p->_objectKernel ? [_device newBufferWithLength:groups*16384 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> gridArgs=p->_objectKernel ? [_device newBufferWithLength:groups*16 options:MTLResourceStorageModeShared] : nil;
    auto record=[_device newBufferWithLength:records*p->_stride options:MTLResourceStorageModeShared];
    id<MTLBuffer> checked=input?[_device newBufferWithLength:16 options:MTLResourceStorageModeShared]:nil;
    if ((input && !checked) || (p->_objectKernel && (!payload || !gridArgs)) || !record || !nm_v2_mtl4_ensure_render_enc(self)) {
        nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_BACKEND,@"Mesh storage or pass allocation failed");
        return;
    }
    // Undispatched child slots must emit no triangles, including on BO reuse.
    memset(record.contents,0,record.length);
    if (gridArgs) memset(gridArgs.contents,0,gridArgs.length);
    [self _splitRenderPass];
    auto ce=[_underlyingCB computeCommandEncoder];
    if (!ce) {
        nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_BACKEND,@"Cannot begin mesh dispatch");
        return;
    }
    if (input) {
        // Read the arguments after preceding GPU writes. Never use a CPU
        // snapshot or dispatch unbounded counts into fixed scratch storage.
        [ce setComputePipelineState:p->_gridGuard];
        [ce setBuffer:input offset:offset atIndex:0];
        [ce setBuffer:checked offset:0 atIndex:1];
        [ce dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [ce setBuffer:nil offset:0 atIndex:0];
        [ce setBuffer:nil offset:0 atIndex:1];
    }
    auto dispatch=[&](MTLSize size) {
        if (checked) [ce dispatchThreadgroupsWithIndirectBuffer:checked indirectBufferOffset:0 threadsPerThreadgroup:size];
        else [ce dispatchThreadgroups:grid threadsPerThreadgroup:size];
    };
    if (p->_objectKernel) {
        [ce setComputePipelineState:p->_objectKernel];
        for (NSUInteger i=0;i<kNMV2MaxComputeBufferSlots;i++)
            if (_objectMemory[i]) [ce setThreadgroupMemoryLength:_objectMemory[i] atIndex:i];
        NMV2MTL4StageCache cache{};
        if (_ot) nm_v2_mtl4_flush_compute_args(ce,(NMV2ComputeCommandEncoder *)ce,_ot,&cache);
        [ce setBuffer:payload offset:0 atIndex:14];
        [ce setBuffer:gridArgs offset:0 atIndex:15];
        dispatch(objectSize);
        [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    for (NSUInteger i=0;i<kNMV2MaxComputeBufferSlots;i++)
        if (_objectMemory[i]) [ce setThreadgroupMemoryLength:0 atIndex:i];
    [ce setComputePipelineState:p->_meshKernel];
    NMV2MTL4StageCache cache{};
    if (_mt) nm_v2_mtl4_flush_compute_args(ce,(NMV2ComputeCommandEncoder *)ce,_mt,&cache);
    if (p->_objectKernel) {
        for (NSUInteger g=0;g<groups;g++) {
            [ce setBuffer:payload offset:g*16384 atIndex:14];
            [ce setBuffer:record offset:g*p->_children*p->_stride atIndex:15];
            [ce dispatchThreadgroupsWithIndirectBuffer:gridArgs indirectBufferOffset:g*16 threadsPerThreadgroup:meshSize];
        }
    } else {
        [ce setBuffer:record offset:0 atIndex:15];
        dispatch(meshSize);
    }
    [ce endEncoding];
    nm_v2_mtl4_flush_render_tables(self);
    [_enc setRenderPipelineState:p->_raster];
    [_enc setVertexBuffer:record offset:0 atIndex:0];
    [_enc drawPrimitives:p->_topology vertexStart:0 vertexCount:records*p->_indices];
    _vCache.reset();
}
- (void)drawMeshThreads:(MTLSize)threads
threadsPerObjectThreadgroup:(MTLSize)os
threadsPerMeshThreadgroup:(MTLSize)ms {
    if (!threads.width || !threads.height || !threads.depth) return;
    auto size=_meshPipeline && _meshPipeline->_objectKernel ? os : ms;
    if (!size.width || !size.height || !size.depth || threads.width%size.width || threads.height%size.height || threads.depth%size.depth) {
        nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_UNSUPPORTED,@"Expected complete mesh workgroups");
        return;
    }
    [self drawMeshThreadgroups:MTLSizeMake(threads.width/size.width,threads.height/size.height,threads.depth/size.depth) threadsPerObjectThreadgroup:os threadsPerMeshThreadgroup:ms];
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                   threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
                     threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    NSUInteger off=0;
    auto buf=[self _resolveDrawBuf:indirectBuffer outOffset:&off];
    if (!_meshPipeline || !indirectBuffer || (indirectBuffer&3) ||
        !nm_v2_mtl4_valid_span(buf,off,sizeof(MTLDispatchThreadgroupsIndirectArguments))) {
        nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_INVALID_ARG,@"Invalid indirect mesh arguments");
        return;
    }
    [self _drawMesh:MTLSizeMake(_meshPipeline->_capacity,1,1) objectSize:threadsPerObjectThreadgroup
           meshSize:threadsPerMeshThreadgroup indirect:buf offset:off];
}
- (void)dispatchThreadsPerTile:(MTLSize)t {
    auto p=_tilePipeline;
    auto r=_origRpd;
    auto fail=[&](NSString *message) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED, message);
    };
    if (_ended || !p || !r || r.imageblockSampleLength!=p.imageblockSampleLength ||
        (r.imageblockSampleLength && _tileDispatched) ||
        (r.threadgroupMemoryLength && (_tileDispatched || !_tileMemory || r.threadgroupMemoryLength>32768)) ||
        r.renderTargetArrayLength>1 || r.rasterizationRateMap) {
        fail(@"Invalid tile allocation or unsupported persistent tile state");
        return;
    }
    const NSUInteger tw=r.tileWidth ?: 32, th=r.tileHeight ?: 32;
    if (r.imageblockSampleLength) {
        auto bytes=[p imageblockMemoryLengthForDimensions:MTLSizeMake(tw,th,1)];
        if (!bytes || bytes>32768 || _tileMemory>32768-bytes ||
            p->_kernel.staticThreadgroupMemoryLength>32768-bytes-_tileMemory) {
            fail(@"Tile imageblock exceeds shared memory budget");
            return;
        }
    }
    const auto req=p->_required;
    if (!t.width || !t.height || t.depth!=1 || t.width>tw || t.height>th || t.width>p->_limit/t.height ||
        (p->_matches && (tw!=t.width || th!=t.height)) ||
        ((req.width || req.height || req.depth) &&
         (req.width!=t.width || req.height!=t.height || req.depth!=t.depth))) {
        fail(@"Invalid tile threadgroup dimensions");
        return;
    }
    NSUInteger w=r.renderTargetWidth, h=r.renderTargetHeight;
    auto accept=[&](MTLRenderPassAttachmentDescriptor *a) {
        id<MTLTexture> tex=a.texture;
        if (!tex) return true;
        if (tex.sampleCount!=1 || tex.storageMode==MTLStorageModeMemoryless ||
            a.level>=tex.mipmapLevelCount || a.level>=sizeof(NSUInteger)*8) return false;
        const NSUInteger aw=std::max<NSUInteger>(1,tex.width>>a.level);
        const NSUInteger ah=std::max<NSUInteger>(1,tex.height>>a.level);
        if (!w) w=aw;
        if (!h) h=ah;
        return w<=aw && h<=ah;
    };
    bool valid=accept(r.depthAttachment) && accept(r.stencilAttachment);
    for (NSUInteger i=0;i<8 && valid;++i) valid=accept(r.colorAttachments[i]);
    if (!valid || !w || !h || (w-1)/tw>=65535 || (h-1)/th>=65535) {
        fail(@"Invalid tile render extent or attachment");
        return;
    }
    auto color=r.colorAttachments[0];
    if (p->_implicitColor) {
        auto tex=color.texture;
        const auto rw=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
        if (!_colorMapIdentity || !tex || tex.textureType!=MTLTextureType2D ||
            tex.pixelFormat!=p->_implicitColor ||
            (tex.usage && !(tex.usage&MTLTextureUsageRenderTarget) && (tex.usage&rw)!=rw) ||
            color.level || color.slice || color.depthPlane ||
            ((w%tw || h%th) && (w!=tex.width || h!=tex.height)) ||
            t.width!=tw || t.height!=th) {
            fail(@"Implicit color(0) requires writable 2D tiles with a bounded edge");
            return;
        }
    }
    if (!nm_v2_mtl4_ensure_render_enc(self)) { fail(@"Cannot begin tile pass"); return; }
    [self _splitRenderPass];
    auto ce=[_underlyingCB computeCommandEncoder];
    if (!ce) { fail(@"Cannot open tile compute segment"); return; }
    [ce setComputePipelineState:p->_kernel];
    _tileDispatched=YES;
    if (r.imageblockSampleLength) [ce setImageblockWidth:tw height:th];
    if (_tileMemory) [ce setThreadgroupMemoryLength:_tileMemory atIndex:0];
    NMV2MTL4StageCache cache{};
    if (_tt) nm_v2_mtl4_flush_compute_args(ce,(NMV2ComputeCommandEncoder *)ce,_tt,&cache);
    if (p->_implicitColor) [ce setTexture:color.texture atIndex:0];
    // Fragment tiles have no barriers. Use the exact grid to suppress
    // all reads and writes outside the last partial tile.
    if (p->_fragmentTile) [ce dispatchThreads:MTLSizeMake(w,h,1) threadsPerThreadgroup:t];
    else [ce dispatchThreadgroups:MTLSizeMake(1+(w-1)/tw,1+(h-1)/th,1) threadsPerThreadgroup:t];
    [ce endEncoding];
}


// Only exact same-stage vertex or dispatch dependencies can skip cache work.
// Fragment fetch, unknown masks and cross-domain consumers require visibility.
static inline uint32_t nm_v2_mtl4_barrier_mode(MTLStages src, MTLStages dst,
                                                MTL4VisibilityOptions visibility, bool compute) {
    if (src != dst || src != (compute ? MTLStageDispatch : MTLStageVertex)) return 1u;
    if (visibility == MTL4VisibilityOptionNone) return 0u;
    return compute && visibility == MTL4VisibilityOptionDevice ? 4u : 1u;
}

- (void)_renderBarrierFrom:(MTLStages)src to:(MTLStages)dst visibility:(MTL4VisibilityOptions)visibility {
    if (_ended) return;
    id<MTLRenderCommandEncoder> enc = nm_v2_mtl4_ensure_render_enc(self);
    if (!enc) return;
    if (_rawEnc && nm_v2_mtl4_barrier_mode(src, dst, visibility, false) == 0) {
        if (![_rawEnc _flushPendingIndexedDraws]) return;
        NMV2CommandBuffer *cb = _rawEnc->_cmdBuf;
        const int32_t rc = nm_v2_batch_barrier(cb->_batch, 0u, 0u);
        if (rc != NM_V2_OK) nm_v2_mtl4_report_cb_error(cb, rc, @"Render execution barrier failed");
        else cb->_hasGpuCommands = YES;
    } else {
        constexpr MTLBarrierScope targets = (MTLBarrierScope)(1UL << 2);
        [enc memoryBarrierWithScope:(MTLBarrierScopeBuffers | MTLBarrierScopeTextures | targets)
                        afterStages:nm_v2_mtl4_to_render_stages(src)
                       beforeStages:nm_v2_mtl4_to_render_stages(dst)];
    }
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _renderBarrierFrom:afterQueueStages to:beforeStages visibility:visibilityOptions];
}

- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _renderBarrierFrom:afterStages to:beforeQueueStages visibility:visibilityOptions];
}

- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _renderBarrierFrom:afterEncoderStages to:beforeEncoderStages visibility:visibilityOptions];
}

- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)stages {
    [nm_v2_mtl4_ensure_render_enc(self) updateFence:fence afterStages:nm_v2_mtl4_to_render_stages(stages)];
}

- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)stages {
    [nm_v2_mtl4_ensure_render_enc(self) waitForFence:fence beforeStages:nm_v2_mtl4_to_render_stages(stages)];
}

- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                           afterStage:(MTLRenderStages)stage
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    if (_ended) return;
    // Completing the entire preceding pass covers both vertex and fragment.
    if ((granularity != MTL4TimestampGranularityRelaxed && granularity != MTL4TimestampGranularityPrecise) ||
        !stage || (stage & ~(MTLRenderStageVertex | MTLRenderStageFragment))) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid render timestamp request");
        return;
    }
    if (!nm_v2_mtl4_ensure_render_enc(self)) return;
    [self _splitRenderPass];
    nm4_sample(_underlyingCB, counterHeap, index);
}

- (void)insertDebugSignpost:(NSString *)string { [nm_v2_mtl4_ensure_render_enc(self) insertDebugSignpost:string]; }
- (void)pushDebugGroup:(NSString *)string { [nm_v2_mtl4_ensure_render_enc(self) pushDebugGroup:string]; }
- (void)popDebugGroup { [nm_v2_mtl4_ensure_render_enc(self) popDebugGroup]; }

- (void)endEncoding {
    if (_ended) return;
    id<MTLRenderCommandEncoder> enc = nm_v2_mtl4_ensure_render_enc(self);
    _ended = YES;
    _rawEnc = nil;
    _vCache.reset();
    _fCache.reset();
    _origRpd = nil;
    _underlyingCB = nil;
    if (_pendingState) [_pendingState removeAllObjects];
    [enc endEncoding];
    _enc = nil;
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4ComputeCommandEncoder (unified Compute + Blit)
// ---------------------------------------------------------------------------

@interface NMV2MTL4ComputeCommandEncoder : NMV2Object <MTL4ComputeCommandEncoder> {
@public
    __strong id<MTLDevice> _device;
    __weak NMV2MTL4CommandBuffer *_cmdBuf;
    __strong id<MTLCommandBuffer> _underlyingCB;
    __strong id<MTLComputeCommandEncoder> _computeEnc;
    __unsafe_unretained NMV2ComputeCommandEncoder *_rawComputeEnc;
    __strong id<MTLBlitCommandEncoder> _blitEnc;
    id<MTLComputePipelineState> _sparseTransfer;
    __strong id<MTLComputePipelineState> _pso;
    __strong NMV2MTL4ArgumentTable *_argTable;
    NSString *_label;
    std::vector<NSUInteger> _tgMem;
    std::shared_ptr<NMV2MTL4StageCache> _cCache;
    BOOL _ended;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                 commandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB;
- (void)_resetForCommandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB;
@end

@implementation NMV2MTL4ComputeCommandEncoder
- (instancetype)initWithDevice:(id<MTLDevice>)device
                 commandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB {
    self = [super init];
    if (!self) return nil;
    _device = device;
    [self _resetForCommandBuffer:cmdBuf underlyingCB:underlyingCB];
    return self;
}

- (void)_resetForCommandBuffer:(NMV2MTL4CommandBuffer *)cmdBuf
                  underlyingCB:(id<MTLCommandBuffer>)underlyingCB {
    _cmdBuf = cmdBuf;
    _underlyingCB = underlyingCB;
    _computeEnc = nil;
    _rawComputeEnc = nil;
    _blitEnc = nil;
    _pso = nil;
    _argTable = nil;
    _label = nil;
    _tgMem.clear();
    _cCache = nm4_arena(cmdBuf).make<NMV2MTL4StageCache>();
    _ended = NO;
}

- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    _label = [label copy];
    if (_label) {
        if (_computeEnc) _computeEnc.label = _label;
        if (_blitEnc) _blitEnc.label = _label;
    }
}
- (nullable id<MTL4CommandBuffer>)commandBuffer { return (id<MTL4CommandBuffer>)_cmdBuf; }
- (MTLStages)stages { return MTLStageDispatch | MTLStageBlit; }

- (id<MTLComputeCommandEncoder>)_ensureCompute {
    if (_ended) return nil;
    if (_blitEnc) {
        [_blitEnc endEncoding];
        _blitEnc = nil;
    }
    if (!_computeEnc) {
        _computeEnc = [_underlyingCB computeCommandEncoder];
        _rawComputeEnc = [_computeEnc isKindOfClass:[NMV2ComputeCommandEncoder class]]
            ? (NMV2ComputeCommandEncoder *)_computeEnc : nil;
        if (_cCache->table) _cCache->reset(); // Fresh encoder has no bindings.
        if (_label) _computeEnc.label = _label;
        if (_pso) [_computeEnc setComputePipelineState:_pso];
        for (NSUInteger i = 0u; i < _tgMem.size(); ++i) {
            if (_tgMem[i] > 0u) [_computeEnc setThreadgroupMemoryLength:_tgMem[i] atIndex:i];
        }
    }
    return _computeEnc;
}

- (id<MTLBlitCommandEncoder>)_ensureBlit {
    if (_ended) return nil;
    if (_computeEnc) {
        [_computeEnc endEncoding];
        _computeEnc = nil;
        _rawComputeEnc = nil;
    }
    if (!_blitEnc) {
        _blitEnc = [_underlyingCB blitCommandEncoder];
        if (_label) _blitEnc.label = _label;
    }
    return _blitEnc;
}

static inline void nm_v2_mtl4_flush_compute_args(id<MTLComputeCommandEncoder> ce,
                                                 NMV2ComputeCommandEncoder *rawCe,
                                                 NMV2MTL4ArgumentTable *table,
                                                 NMV2MTL4StageCache *cache) {
    if (!ce) return;
    // Standalone argument buffer plus a single direct index arena. Resolve
    // binding metadata only, never the command contents. The shader verifies
    // the pointer against the same immutable arena before exposing a lane.
    if (rawCe && table && table->_bufMask == 3u) {
        for (unsigned i = 0; i < 2; ++i) {
            auto &arg = table->_buffers[i];
            if (!arg.cachedBuf || arg.offset || !arg.cachedBuf->_isArgumentBuffer) continue;
            NMDrawRecords *records = arg.cachedBuf->_singleIcb;
            if (!records || !(records.inheritedTypes & MTLIndirectCommandTypeDrawIndexed)) continue;
            auto arena = table->_buffers[1-i].cachedBuf;
            if (!arena || arena->_isArgumentBuffer ||
                ![records nmv2BindIndexArena:(id<MTLBuffer>)arena]) {
                nm_v2_mtl4_report_cb_error(rawCe->_cmdBuf, NM_V2_ERR_INVALID_ARG,
                                           @"Indexed ICB requires a stable index arena");
                return;
            }
        }
    }
    // Validate both streaming slots before mutating either. Any change in
    // identity, inline storage, tensors or masks takes the full binding path.
    if (rawCe && cache->bufMask == 3u && cache->offsetsOnly(table)) {
        auto matches = [&](unsigned i) {
            const auto &b = table->_buffers[i];
            return !b.tensor && b.cachedBuf && b.cachedBuf == rawCe->_boundBuffers[i] &&
                   !rawCe->_boundTransientBuffers[i] && !rawCe->_boundInlineBytes[i] &&
                   b.offset <= b.cachedBuf->_length;
        };
        if (matches(0) && matches(1)) {
            for (unsigned i = 0; i < 2; ++i) {
                const auto &b = table->_buffers[i];
                rawCe->_boundOffsets[i] = b.offset;
                rawCe->_boundSizes[i] = b.cachedBuf->_length - b.offset;
                cache->bufAddr[i] = b.gpuAddress;
            }
            rawCe->_csBufMask |= 3u;
            rawCe->_csDirtyBufMask |= 3u;
            cache->gen = table->_gen;
            cache->bufGen = table->_bufGen;
            return;
        }
    }
    const BOOL sameTable = (cache->table == table);
    if (!table) {
        if (sameTable && cache->bufMask == 0u &&
            cache->texMask[0] == 0ULL && cache->texMask[1] == 0ULL && cache->smpMask == 0u) {
            return;
        }
    } else if (sameTable && cache->gen == table->_gen) {
        return;
    }
    const BOOL doBufs = !sameTable || !table || cache->bufGen != table->_bufGen;
    const BOOL doTexs = !sameTable || !table || cache->texGen != table->_texGen;
    const BOOL doSmps = !sameTable || !table || cache->smpGen != table->_smpGen;
    if (!sameTable) cache->table = table;
    cache->gen = table ? table->_gen : 0ULL;
    cache->bufGen = table ? table->_bufGen : 0ULL;
    cache->texGen = table ? table->_texGen : 0ULL;
    cache->smpGen = table ? table->_smpGen : 0ULL;

    NMV2CommandBuffer *ucb = rawCe ? rawCe->_cmdBuf : nil;

    if (doBufs) {
        const uint32_t targetBufMask = table ? table->_bufMask : 0u;
        uint32_t clearBufs = cache->bufMask & ~targetBufMask;
        while (clearBufs) {
            const unsigned i = (unsigned)__builtin_ctz(clearBufs);
            clearBufs &= clearBufs - 1u;
            cache->bufAddr[i] = 0ULL;
            cache->bufMask &= ~(1u << i);
            if (rawCe && i < kNMV2MaxComputeBufferSlots) {
                if (rawCe->_boundInlineBytes[i]) rawCe->_boundInlineBytes[i] = nil;
                rawCe->_boundTransientBuffers[i] = nil;
                rawCe->_boundBuffers[i] = nil;
                rawCe->_boundOffsets[i] = 0ULL;
                rawCe->_boundSizes[i] = 0ULL;
                rawCe->_csBufMask &= ~(1u << i);
                rawCe->_csDirtyBufMask |= (1u << i);
            } else {
                [ce setBuffer:nil offset:0u atIndex:i];
            }
        }
        uint32_t bm = targetBufMask;
        while (bm) {
            const unsigned i = (unsigned)__builtin_ctz(bm);
            bm &= bm - 1u;
            const NMV2MTL4BufBinding &b = table->_buffers[i];
            if (b.tensor) {
                nm_v2_cb_retain_fast(ucb, b.tensor->_backingBuffer);
                [ce useResource:b.tensor->_backingBuffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            }
            NMV2Buffer *buf = b.cachedBuf;
            if (!buf) {
                if (!b.tensor && b.gpuAddress) nm_v2_mtl4_report_cb_error(ucb, NM_V2_ERR_INVALID_ARG, @"Invalid buffer VA");
                if (cache->bufMask & (1u << i)) {
                    cache->bufAddr[i] = 0ULL;
                    cache->bufMask &= ~(1u << i);
                    if (rawCe && i < kNMV2MaxComputeBufferSlots) {
                        if (rawCe->_boundInlineBytes[i]) rawCe->_boundInlineBytes[i] = nil;
                        rawCe->_boundTransientBuffers[i] = nil;
                        rawCe->_boundBuffers[i] = nil;
                        rawCe->_boundOffsets[i] = 0ULL;
                        rawCe->_boundSizes[i] = 0ULL;
                        rawCe->_csBufMask &= ~(1u << i);
                        rawCe->_csDirtyBufMask |= (1u << i);
                    } else {
                        [ce setBuffer:nil offset:0u atIndex:i];
                    }
                }
                continue;
            }
            if ((cache->bufMask & (1u << i)) && cache->bufAddr[i] == b.gpuAddress) continue;
            cache->bufAddr[i] = b.gpuAddress;
            cache->bufMask |= (1u << i);
            if (rawCe && i < kNMV2MaxComputeBufferSlots && b.offset <= buf->_length) {
                const uint32_t bit = 1u << i;
                const uint64_t newSize = (uint64_t)(buf->_length - b.offset);
                if (rawCe->_boundBuffers[i] == buf &&
                    !rawCe->_boundTransientBuffers[i] &&
                    !rawCe->_boundInlineBytes[i]) {
                    rawCe->_boundOffsets[i] = (uint64_t)b.offset;
                    rawCe->_boundSizes[i] = newSize;
                    rawCe->_csBufMask |= bit;
                    rawCe->_csDirtyBufMask |= bit;
                } else {
                    if (rawCe->_boundInlineBytes[i]) rawCe->_boundInlineBytes[i] = nil;
                    rawCe->_boundTransientBuffers[i] = nil;
                    rawCe->_boundBuffers[i] = buf;
                    rawCe->_boundOffsets[i] = (uint64_t)b.offset;
                    rawCe->_boundSizes[i] = newSize;
                    rawCe->_csBufMask |= bit;
                    rawCe->_csDirtyBufMask |= bit;
                    if (ucb) nm_v2_cb_retain_fast(ucb, buf);
                }
            } else {
                [ce setBuffer:buf offset:b.offset atIndex:i];
            }
        }
    }

    if (doTexs) {
        for (unsigned w = 0u; w < 2u; ++w) {
            const uint64_t targetTexMask = table ? table->_texMask[w] : 0ULL;
            uint64_t clearTexs = cache->texMask[w] & ~targetTexMask;
            while (clearTexs) {
                const unsigned bit = (unsigned)__builtin_ctzll(clearTexs);
                clearTexs &= clearTexs - 1ULL;
                const unsigned i = (w << 6) | bit;
                const uint64_t maskBit = 1ULL << bit;
                cache->texRid[i] = 0ULL;
                cache->texMask[w] &= ~maskBit;
                if (rawCe && i < kNMV2MaxTextureSlots) {
                    rawCe->_boundTextures[i] = nil;
                    if (w == 0u) rawCe->_csTexMaskLo &= ~maskBit;
                    else rawCe->_csTexMaskHi &= ~maskBit;
                    rawCe->_csBindlessDirty = YES;
                } else {
                    [ce setTexture:nil atIndex:i];
                }
            }
            uint64_t tm = targetTexMask;
            while (tm) {
                const unsigned bit = (unsigned)__builtin_ctzll(tm);
                tm &= tm - 1ULL;
                const unsigned i = (w << 6) | bit;
                const uint64_t maskBit = 1ULL << bit;
                const NMV2MTL4TexBinding &t = table->_textures[i];
                NMV2Texture *tex = t.cachedTex;
                if (!tex) {
                    if (t.rid) nm_v2_mtl4_report_cb_error(ucb, NM_V2_ERR_INVALID_ARG, @"Invalid texture RID");
                    if (cache->texMask[w] & maskBit) {
                        cache->texRid[i] = 0ULL;
                        cache->texMask[w] &= ~maskBit;
                        if (rawCe && i < kNMV2MaxTextureSlots) {
                            rawCe->_boundTextures[i] = nil;
                            if (w == 0u) rawCe->_csTexMaskLo &= ~maskBit;
                            else rawCe->_csTexMaskHi &= ~maskBit;
                            rawCe->_csBindlessDirty = YES;
                        } else {
                            [ce setTexture:nil atIndex:i];
                        }
                    }
                    continue;
                }
                if ((cache->texMask[w] & maskBit) && cache->texRid[i] == t.rid) continue;
                cache->texRid[i] = t.rid;
                cache->texMask[w] |= maskBit;
                if (rawCe && i < kNMV2MaxTextureSlots &&
                    __builtin_expect(tex->_ycbcrSourceTex == nil &&
                                     !tex->_hasIosurfaceBacking &&
                                     !(tex->_wsUbwcCandidate && !tex->_gpuReadOnly) &&
                                     nm_v2_texture_gpu_rot_root(tex) == nil, 1)) {
                    if (rawCe->_boundTextures[i] != tex) {
                        rawCe->_boundTextures[i] = tex;
                        if (w == 0u) rawCe->_csTexMaskLo |= maskBit;
                        else rawCe->_csTexMaskHi |= maskBit;
                        rawCe->_csBindlessDirty = YES;
                        if (ucb) nm_v2_cb_retain_fast(ucb, tex);
                    }
                } else {
                    [ce setTexture:tex atIndex:i];
                }
            }
        }
    }

    if (doSmps) {
        const uint32_t targetSmpMask = table ? table->_smpMask : 0u;
        uint32_t clearSmps = cache->smpMask & ~targetSmpMask;
        while (clearSmps) {
            const unsigned i = (unsigned)__builtin_ctz(clearSmps);
            clearSmps &= clearSmps - 1u;
            cache->smpRid[i] = 0ULL;
            cache->smpMask &= ~(1u << i);
            if (rawCe && i < kNMV2MaxSamplerSlots) {
                rawCe->_boundSamplers[i] = nil;
                rawCe->_csSampMask &= (uint16_t)~(1u << i);
                rawCe->_csBindlessDirty = YES;
            } else {
                [ce setSamplerState:nil atIndex:i];
            }
        }
        uint32_t sm = targetSmpMask;
        while (sm) {
            const unsigned i = (unsigned)__builtin_ctz(sm);
            sm &= sm - 1u;
            const NMV2MTL4SmpBinding &s = table->_samplers[i];
            NMV2SamplerState *smp = s.cachedSmp;
            if (!smp) {
                if (s.rid) nm_v2_mtl4_report_cb_error(ucb, NM_V2_ERR_INVALID_ARG, @"Invalid sampler RID");
                if (cache->smpMask & (1u << i)) {
                    cache->smpRid[i] = 0ULL;
                    cache->smpMask &= ~(1u << i);
                    if (rawCe && i < kNMV2MaxSamplerSlots) {
                        rawCe->_boundSamplers[i] = nil;
                        rawCe->_csSampMask &= (uint16_t)~(1u << i);
                        rawCe->_csBindlessDirty = YES;
                    } else {
                        [ce setSamplerState:nil atIndex:i];
                    }
                }
                continue;
            }
            if ((cache->smpMask & (1u << i)) && cache->smpRid[i] == s.rid) continue;
            cache->smpRid[i] = s.rid;
            cache->smpMask |= (1u << i);
            if (rawCe && i < kNMV2MaxSamplerSlots) {
                if (rawCe->_boundSamplers[i] != smp) {
                    rawCe->_boundSamplers[i] = smp;
                    rawCe->_csSampMask |= (uint16_t)(1u << i);
                    rawCe->_csBindlessDirty = YES;
                    if (ucb) nm_v2_cb_retain_fast(ucb, smp);
                }
            } else {
                [ce setSamplerState:smp atIndex:i];
            }
        }
    }
}

- (void)_flushComputeArgs:(id<MTLComputeCommandEncoder>)ce {
    nm_v2_mtl4_flush_compute_args(ce, _rawComputeEnc, _argTable, _cCache.get());
}

- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (state && state == _pso) return;
    _pso = state;
    if (_computeEnc) [_computeEnc setComputePipelineState:state];
}

- (void)setArgumentTable:(nullable id<MTL4ArgumentTable>)argumentTable {
    if (_ended || argumentTable == _argTable) return;
    if (argumentTable && (![argumentTable isKindOfClass:NMV2MTL4ArgumentTable.class] ||
                          argumentTable.device != _device)) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid compute argument table");
        return;
    }
    _argTable = [argumentTable isKindOfClass:[NMV2MTL4ArgumentTable class]]
        ? (NMV2MTL4ArgumentTable *)argumentTable : nil;
}

- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_ended) return;
    if (index >= kNMV2MaxComputeBufferSlots || length > _device.maxThreadgroupMemoryLength) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid threadgroup slot or length");
        return;
    }
    if (index >= _tgMem.size()) _tgMem.resize(index + 1u, 0u);
    _tgMem[index] = length;
    if (_computeEnc) [_computeEnc setThreadgroupMemoryLength:length atIndex:index];
}

- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    id<MTLComputeCommandEncoder> ce = [self _ensureCompute];
    [ce setImageblockWidth:width height:height];
}

- (void)dispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_computeEnc) [self _ensureCompute];
    __unsafe_unretained id<MTLComputeCommandEncoder> ce = _computeEnc;
    if (__builtin_expect(!_cCache->current(_argTable), 0))
        nm_v2_mtl4_flush_compute_args(ce, _rawComputeEnc, _argTable, _cCache.get());
    if (__builtin_expect(_rawComputeEnc != nil, 1))
        return nm4_dispatch_threads(_rawComputeEnc, threadsPerGrid, threadsPerThreadgroup);
    [ce dispatchThreads:threadsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}

- (void)dispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_computeEnc) [self _ensureCompute];
    __unsafe_unretained id<MTLComputeCommandEncoder> ce = _computeEnc;
    if (__builtin_expect(!_cCache->current(_argTable), 0))
        nm_v2_mtl4_flush_compute_args(ce, _rawComputeEnc, _argTable, _cCache.get());
    if (__builtin_expect(_rawComputeEnc != nil, 1)) {
        [_rawComputeEnc _dispatchInternalWithGrid:threadgroupsPerGrid
                                nonUniformThreads:MTLSizeMake(0, 0, 0)
                                   indirectBuffer:nil indirectOffset:0
                            threadsPerThreadgroup:threadsPerThreadgroup];
        return;
    }
    [ce dispatchThreadgroups:threadgroupsPerGrid threadsPerThreadgroup:threadsPerThreadgroup];
}

- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer
                         threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_computeEnc) [self _ensureCompute];
    __unsafe_unretained id<MTLComputeCommandEncoder> ce = _computeEnc;
    if (__builtin_expect(!_cCache->current(_argTable), 0))
        nm_v2_mtl4_flush_compute_args(ce, _rawComputeEnc, _argTable, _cCache.get());
    NSUInteger off = 0u;
    NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va(nm_v2_state(_device), indirectBuffer, &off);
    if ((indirectBuffer & 3) || !nm_v2_mtl4_valid_span(buf, off, sizeof(MTLDispatchThreadgroupsIndirectArguments))) {
        [self _reportIndirectError:NM_V2_ERR_INVALID_ARG message:@"Unknown indirect threadgroup address"];
        return;
    }
    [ce dispatchThreadgroupsWithIndirectBuffer:buf
                              indirectBufferOffset:off
                         threadsPerThreadgroup:threadsPerThreadgroup];
}

- (void)_reportIndirectError:(int32_t)code message:(NSString *)message {
    if ([_underlyingCB isKindOfClass:[NMV2CommandBuffer class]]) {
        NMV2CommandBuffer *cb = (NMV2CommandBuffer *)_underlyingCB;
        NMV2_LOCK(cb) {
            if (!cb->_error) cb->_error = nm_make_error(code, message);
        }
    }
}

- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)indirectBuffer {
    // A740 requires immediate local dimensions. Snapshot the GPU argument
    // bytes in-order and encode the following batch only after its copy retires.
    if (_ended || ![_underlyingCB isKindOfClass:[NMV2CommandBuffer class]]) return;
    auto *parent = (NMV2CommandBuffer *)_underlyingCB;
    NSUInteger offset = 0;
    NMV2Buffer *source = nm_v2_mtl4_lookup_buf_va(nm_v2_state(_device), indirectBuffer, &offset);
    constexpr NSUInteger bytes = sizeof(MTLDispatchThreadsIndirectArguments);
    if (!_pso || (indirectBuffer & 3) || !nm_v2_mtl4_valid_span(source, offset, bytes)) {
        [self _reportIndirectError:NM_V2_ERR_INVALID_ARG message:@"Invalid indirect grid buffer or pipeline"];
        return;
    }
    auto pool = nm4_grid_owner(_cmdBuf);
    NMV2Buffer *copy = nil;
    if (pool) {
        NMV2_LOCK_RAW(pool->_gridLock) {
            if (pool->_gridCount) {
                copy = pool->_gridFree[--pool->_gridCount];
                pool->_gridFree[pool->_gridCount] = nil;
            }
        }
    }
    if (!copy) copy = (NMV2Buffer *)[_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    NMV2CommandBuffer *child = (NMV2CommandBuffer *)[parent->_queue commandBuffer];
    auto encoder = [child computeCommandEncoder];
    if (!copy || !copy->_res.cpu_ptr || !encoder) {
        [self _reportIndirectError:NM_V2_ERR_BACKEND message:@"Cannot allocate indirect grid state"];
        return;
    }
    // Snapshot bindings now. The caller may rewrite its argument table before commit.
    [encoder setComputePipelineState:_pso];
    NMV2MTL4StageCache cache{};
    nm_v2_mtl4_flush_compute_args(encoder, (NMV2ComputeCommandEncoder *)encoder, _argTable, &cache);
    for (NSUInteger i=0; i<_tgMem.size(); ++i)
        if (_tgMem[i]) [encoder setThreadgroupMemoryLength:_tgMem[i] atIndex:i];
    const NSUInteger maxThreads = _pso.maxTotalThreadsPerThreadgroup;
    [[self _ensureBlit] copyFromBuffer:source sourceOffset:offset toBuffer:copy destinationOffset:0 size:bytes];
    [_blitEnc endEncoding];
    _blitEnc = nil;
    __block NMV2CmdSegment *target = nil;
    BOOL ok = [parent _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *st, uint64_t, NSError **err) {
        auto &r = copy->_res;
        int32_t rc = nm_v2_resource_prepare_cpu_read(st->_dev,r.token_id,r.token_generation,r.token_kind,r.token_flags);
        if (rc != NM_V2_OK) {
            if (err) *err = nm_make_error(rc, @"Grid parameter readback failed");
            return NO;
        }
        MTLDispatchThreadsIndirectArguments dims;
        memcpy(&dims, r.cpu_ptr, sizeof(dims));
        const auto *g = dims.threadsPerGrid, *l = dims.threadsPerThreadgroup;
        if (!g[0] || !g[1] || !g[2]) return YES;
        if (!l[0] || !l[1] || !l[2] || l[0] > maxThreads / l[1] / l[2]) {
            if (err) *err = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid indirect local dimensions");
            return NO;
        }
        // Use the reserved batch, including the queue's commit-time residency.
        std::swap(child->_batch, target->_batch);
        [encoder dispatchThreads:MTLSizeMake(g[0],g[1],g[2]) threadsPerThreadgroup:MTLSizeMake(l[0],l[1],l[2])];
        [encoder endEncoding];
        std::swap(child->_batch, target->_batch);
        if (child->_error || child->_segments.count || !child->_hasGpuCommands) {
            if (err) *err = child->_error ?: nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Nested indirect grid split");
            return NO;
        }
        auto &dirty = child->_sharedArenaDirtyBos;
        if (!dirty.empty()) nm_v2_resources_mark_cpu_written_batch(st->_dev,dirty.data(),dirty.size());
        target->_directAccesses.swap(child->_curBatchDirectAccesses);
        target->_shadowSyncs = child->_curBatchShadowSyncs;
        target->_deferredUboCopies = child->_curBatchDeferredUboCopies;
        return YES;
    }];
    if (!ok || ![parent _sealCurrentBatchSegment]) {
        [self _reportIndirectError:NM_V2_ERR_BACKEND message:@"Cannot reserve indirect grid segment"];
        return;
    }
    target = parent->_segments.lastObject;
    [parent->_retainedObjects addObject:child];
    // Reset can precede retirement. Return only successful, fully retired slots.
    if (pool) [parent addCompletedHandler:^(id<MTLCommandBuffer> finished) {
        if (finished.error) return;
        NMV2_LOCK_RAW(pool->_gridLock) {
            if (pool->_gridCount < std::size(pool->_gridFree))
                pool->_gridFree[pool->_gridCount++] = copy;
        }
    }];
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    NMCPUICB *icb = nm4_icb(_underlyingCB, buffer, range);
    if (!icb) return;
    if (icb.type == MTLIndirectCommandTypeDraw) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Wrong ICB encoder type");
        return;
    }
    for (NSUInteger i = range.location; i < NSMaxRange(range); ++i) {
        const auto cmd = icb.commands[i];
        if (!cmd.kind) continue;
        if (cmd.kind != icb.type || !_pso) {
            nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid ICB command or missing pipeline");
            return;
        }
        if (cmd.kind == MTLIndirectCommandTypeConcurrentDispatch)
            [self dispatchThreadgroups:cmd.grid threadsPerThreadgroup:cmd.group];
        else
            [self dispatchThreads:cmd.grid threadsPerThreadgroup:cmd.group];
    }
}

- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer indirectBuffer:(MTLGPUAddress)va {
    NSRange range{};
    if (nm4_icb_range(_underlyingCB, va, &range)) [self executeCommandsInBuffer:buffer withRange:range];
}

// --- Blit / Copy operations unified onto MTL4ComputeCommandEncoder ---

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
              toTexture:(id<MTLTexture>)destinationTexture {
    [[self _ensureBlit] copyFromTexture:sourceTexture toTexture:destinationTexture];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount {
    [[self _ensureBlit] copyFromTexture:sourceTexture
                            sourceSlice:sourceSlice
                            sourceLevel:sourceLevel
                              toTexture:destinationTexture
                       destinationSlice:destinationSlice
                       destinationLevel:destinationLevel
                             sliceCount:sliceCount
                             levelCount:levelCount];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    [[self _ensureBlit] copyFromTexture:sourceTexture
                            sourceSlice:sourceSlice
                            sourceLevel:sourceLevel
                           sourceOrigin:sourceOrigin
                             sourceSize:sourceSize
                              toTexture:destinationTexture
                       destinationSlice:destinationSlice
                       destinationLevel:destinationLevel
                      destinationOrigin:destinationOrigin];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    [[self _ensureBlit] copyFromTexture:sourceTexture
                            sourceSlice:sourceSlice
                            sourceLevel:sourceLevel
                           sourceOrigin:sourceOrigin
                             sourceSize:sourceSize
                               toBuffer:destinationBuffer
                      destinationOffset:destinationOffset
                 destinationBytesPerRow:destinationBytesPerRow
               destinationBytesPerImage:destinationBytesPerImage];
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
               toBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset
 destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                options:(MTLBlitOption)options {
    [[self _ensureBlit] copyFromTexture:sourceTexture
                            sourceSlice:sourceSlice
                            sourceLevel:sourceLevel
                           sourceOrigin:sourceOrigin
                             sourceSize:sourceSize
                               toBuffer:destinationBuffer
                      destinationOffset:destinationOffset
                 destinationBytesPerRow:destinationBytesPerRow
               destinationBytesPerImage:destinationBytesPerImage
                                options:options];
}

// Placement pages can change between recording and submission. Use the
// existing guarded AIR load/store path so residency is read on the GPU.
- (void)_transferSparse:(id<MTLBuffer>)src from:(NSUInteger)from
                     to:(id<MTLBuffer>)dst offset:(NSUInteger)offset
                   size:(NSUInteger)size value:(uint8_t)value {
    if (_ended || !size) return;
    [_computeEnc endEncoding];
    _computeEnc = nil;
    _rawComputeEnc = nil;
    [_blitEnc endEncoding];
    _blitEnc = nil;
    nm_sparse_transfer(_underlyingCB, _sparseTransfer, src, from, dst, offset, size, 0x01010101u*value);
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    if (nm_placement_enabled() &&
        (([sourceBuffer isKindOfClass:NMV2Buffer.class] && ((NMV2Buffer *)sourceBuffer)->_placementMap) ||
         ([destinationBuffer isKindOfClass:NMV2Buffer.class] && ((NMV2Buffer *)destinationBuffer)->_placementMap))) {
        if (!sourceBuffer) {
            nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Missing sparse copy source");
            return;
        }
        [self _transferSparse:sourceBuffer from:sourceOffset to:destinationBuffer offset:destinationOffset size:size value:0];
        return;
    }
    [[self _ensureBlit] copyFromBuffer:sourceBuffer
                          sourceOffset:sourceOffset
                              toBuffer:destinationBuffer
                     destinationOffset:destinationOffset
                                  size:size];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin {
    [[self _ensureBlit] copyFromBuffer:sourceBuffer
                          sourceOffset:sourceOffset
                     sourceBytesPerRow:sourceBytesPerRow
                   sourceBytesPerImage:sourceBytesPerImage
                            sourceSize:sourceSize
                             toTexture:destinationTexture
                      destinationSlice:destinationSlice
                      destinationLevel:destinationLevel
                     destinationOrigin:destinationOrigin];
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
     sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
   sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
            sourceSize:(MTLSize)sourceSize
             toTexture:(id<MTLTexture>)destinationTexture
      destinationSlice:(NSUInteger)destinationSlice
      destinationLevel:(NSUInteger)destinationLevel
     destinationOrigin:(MTLOrigin)destinationOrigin
               options:(MTLBlitOption)options {
    [[self _ensureBlit] copyFromBuffer:sourceBuffer
                          sourceOffset:sourceOffset
                     sourceBytesPerRow:sourceBytesPerRow
                   sourceBytesPerImage:sourceBytesPerImage
                            sourceSize:sourceSize
                             toTexture:destinationTexture
                      destinationSlice:destinationSlice
                      destinationLevel:destinationLevel
                     destinationOrigin:destinationOrigin
                               options:options];
}

- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents *)sourceOrigin
      sourceDimensions:(MTLTensorExtents *)sourceDimensions
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents *)destinationOrigin
 destinationDimensions:(MTLTensorExtents *)destinationDimensions {
    id<MTLBlitCommandEncoder> be = [self _ensureBlit];
    nm_v2_mtl4_encode_copy_tensor(be, sourceTensor, sourceOrigin, sourceDimensions,
                                  destinationTensor, destinationOrigin, destinationDimensions);
}

- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents *)sourceOrigin
      sourceDimensions:(MTLTensorExtents *)sourceDimensions
           sourcePlane:(MTLTensorPlaneType)sourcePlane
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents *)destinationOrigin
 destinationDimensions:(MTLTensorExtents *)destinationDimensions
      destinationPlane:(MTLTensorPlaneType)destinationPlane {
    if (sourcePlane != MTLTensorPlaneTypeData || destinationPlane != MTLTensorPlaneTypeData) return;
    [self copyFromTensor:sourceTensor sourceOrigin:sourceOrigin sourceDimensions:sourceDimensions
                toTensor:destinationTensor destinationOrigin:destinationOrigin destinationDimensions:destinationDimensions];
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    [[self _ensureBlit] generateMipmapsForTexture:texture];
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    if (nm_placement_enabled() && [buffer isKindOfClass:NMV2Buffer.class] && ((NMV2Buffer *)buffer)->_placementMap) {
        [self _transferSparse:nil from:0 to:buffer offset:range.location size:range.length value:value];
        return;
    }
    // Serial native encoders share the command plan. Preserve the blit's
    // access tracking and discard cached compute bindings on a batch split.
    if (!_ended && _rawComputeEnc && _rawComputeEnc->_dispatchType == MTLDispatchTypeSerial &&
        [buffer isKindOfClass:NMV2Buffer.class]) {
        __unsafe_unretained NMV2Buffer *b = (NMV2Buffer *)buffer;
        __unsafe_unretained NMV2CommandBuffer *cb = _rawComputeEnc->_cmdBuf;
        if (cb && cb->_batch && !b->_isGpuRo && !b->_placementMap && range.length &&
            range.location <= b->_length && range.length <= b->_length - range.location) {
            BOOL split = NO;
            nm4_fill_buffer(cb, b, range, value, &split);
            if (split) {
                [_computeEnc endEncoding];
                _rawComputeEnc = nil;
                _computeEnc = nil;
            }
            return;
        }
    }
    [[self _ensureBlit] fillBuffer:buffer range:range value:value];
}

- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture {
    [[self _ensureBlit] optimizeContentsForGPUAccess:texture];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [[self _ensureBlit] optimizeContentsForGPUAccess:texture slice:slice level:level];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture {
    [[self _ensureBlit] optimizeContentsForCPUAccess:texture];
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level {
    [[self _ensureBlit] optimizeContentsForCPUAccess:texture slice:slice level:level];
}

- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (auto records = nm_gpu_records(buffer, NO)) {
        if (range.location > records.size || range.length > records.size - range.location) {
            nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid GPU ICB reset");
            return;
        }
        if (range.length) [self fillBuffer:records.storage
            range:NSMakeRange(kNMIcbHeaderBytes + range.location * kNMIcbRecordBytes,
                              range.length * kNMIcbRecordBytes) value:0];
        return;
    }
    [nm4_icb(_underlyingCB, buffer, range) resetWithRange:range];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex {
    if (auto gpu = nm_gpu_records(source, NO)) {
        auto target = nm_gpu_records(destination, YES);
        if (!target || gpu.storage.device != _device || target.storage.device != _device ||
            gpu.inheritedTypes != target.inheritedTypes || !gpu.inheritedTypes ||
            gpu.indexArena != target.indexArena || sourceRange.location > gpu.size ||
            sourceRange.length > gpu.size - sourceRange.location || destinationIndex > target.size ||
            sourceRange.length > target.size - destinationIndex ||
            (gpu == target && NSIntersectionRange(sourceRange,NSMakeRange(destinationIndex,sourceRange.length)).length)) {
            nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid GPU ICB copy");
            return;
        }
        if (sourceRange.length) [self copyFromBuffer:gpu.storage
            sourceOffset:kNMIcbHeaderBytes + sourceRange.location * kNMIcbRecordBytes
            toBuffer:target.storage destinationOffset:kNMIcbHeaderBytes + destinationIndex * kNMIcbRecordBytes
            size:sourceRange.length * kNMIcbRecordBytes];
        return;
    }
    auto src = nm4_icb(_underlyingCB, source, sourceRange);
    auto dst = nm4_icb(_underlyingCB, destination, NSMakeRange(destinationIndex, sourceRange.length));
    if (!src || !dst) return;
    if (src.type != dst.type) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"ICB type mismatch");
        return;
    }
    if (sourceRange.length) dst.cpuAuthored = YES;
    memmove(dst.commands + destinationIndex, src.commands + sourceRange.location,
            sourceRange.length * sizeof(NMCPUCommand));
}
- (void)copyCommandsInBuffer:(id<MTLIndirectCommandBuffer>)source sourceRange:(NSRange)range
                 destination:(id<MTLIndirectCommandBuffer>)destination destinationIndex:(NSUInteger)index {
    [self copyIndirectCommandBuffer:source sourceRange:range destination:destination destinationIndex:index];
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                            withRange:(NSRange)range {
    if (auto records = nm_gpu_records(indirectCommandBuffer, NO)) {
        if (range.location > records.size || range.length > records.size - range.location)
            nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid GPU ICB optimization range");
        return;
    }
    // CPU records are already compact and need no GPU preparation.
    (void)nm4_icb(_underlyingCB, indirectCommandBuffer, range);
}

// Translate MTL4 address ranges before invoking the shared CPU BVH builder.
// Validate the entire indexed extent before reading any vertex.
static bool nm_build_m4_as(NMV2AccelerationStructure *dst, MTL4AccelerationStructureDescriptor *desc, bool refit=false) {
    auto bytes=nm_rt_compute_sizes(desc).accelerationStructureSize;
    if (!bytes || bytes>dst->_storage.length) return false;
    auto st=nm_v2_state(dst.device);
    auto resolve=[&](MTL4BufferRange range, NSUInteger &offset) -> NMV2Buffer * {
        auto b=nm_v2_mtl4_lookup_buf_va(st,range.bufferAddress,&offset);
        if (!b || offset>b.length || range.length>b.length-offset) return nil;
        return b;
    };
    auto fits=[](MTL4BufferRange r, NSUInteger n, NSUInteger stride, NSUInteger width) {
        return n && stride>=width && r.length>=width && n-1<=(r.length-width)/stride;
    };
    if ([desc isKindOfClass:MTL4InstanceAccelerationStructureDescriptor.class] ||
        [desc isKindOfClass:MTL4IndirectInstanceAccelerationStructureDescriptor.class]) {
        using Entry=MTLIndirectAccelerationStructureInstanceDescriptor;
        MTL4BufferRange range;
        NSUInteger count, stride, off=0;
        if ([desc isKindOfClass:MTL4IndirectInstanceAccelerationStructureDescriptor.class]) {
            auto g=(MTL4IndirectInstanceAccelerationStructureDescriptor *)desc;
            if (g.instanceDescriptorType!=MTLAccelerationStructureInstanceDescriptorTypeIndirect) return false;
            auto b=resolve(g.instanceCountBuffer,off);
            if (!b.contents || g.instanceCountBuffer.length<4) return false;
            uint32_t n; memcpy(&n,(char *)b.contents+off,4);
            if (n>g.maxInstanceCount) return false;
            count=n; stride=g.instanceDescriptorStride; range=g.instanceDescriptorBuffer;
        } else {
            auto g=(MTL4InstanceAccelerationStructureDescriptor *)desc;
            if (g.instanceDescriptorType!=MTLAccelerationStructureInstanceDescriptorTypeIndirect) return false;
            count=g.instanceCount; stride=g.instanceDescriptorStride; range=g.instanceDescriptorBuffer;
        }
        if (!stride) stride=sizeof(Entry);
        auto src=resolve(range,off);
        if (!src.contents || !fits(range,count,stride,sizeof(Entry)) || count>UINT32_MAX) return false;
        auto refs=[NSMutableArray new];
        using Converted=MTLAccelerationStructureInstanceDescriptor;
        auto buf=[dst.device newBufferWithLength:count*sizeof(Converted) options:MTLResourceStorageModeShared];
        if (!buf.contents) return false;
        for (NSUInteger i=0;i<count;i++) {
            Entry e; memcpy(&e,(char *)src.contents+off+i*stride,sizeof(e));
            NMV2AccelerationStructure *obj=nmAccelerationIDs.lookup(e.accelerationStructureID._impl,dst.device);
            if (!obj || obj==dst || obj->_isTlas || e.userID) return false;
            [refs addObject:obj];
            auto &v=((Converted *)buf.contents)[i];
            v.transformationMatrix=e.transformationMatrix; v.options=e.options; v.mask=e.mask;
            v.intersectionFunctionTableOffset=e.intersectionFunctionTableOffset; v.accelerationStructureIndex=i;
        }
        auto t=[MTLInstanceAccelerationStructureDescriptor descriptor];
        t.instanceDescriptorBuffer=buf; t.instanceDescriptorStride=sizeof(Converted);
        t.instanceCount=count; t.instancedAccelerationStructures=refs;
        return nm_rt_build_as_from_descriptor(dst,t);
    }
    if (![desc isKindOfClass:MTL4PrimitiveAccelerationStructureDescriptor.class])
        return nm_rt_build_as_from_descriptor(dst,desc,refit);
    auto pd=(MTL4PrimitiveAccelerationStructureDescriptor *)desc;
    auto geoms=[NSMutableArray new];
    for (id raw in pd.geometryDescriptors) {
        NSUInteger off=0;
        if ([raw isKindOfClass:MTL4AccelerationStructureBoundingBoxGeometryDescriptor.class]) {
            auto g=(MTL4AccelerationStructureBoundingBoxGeometryDescriptor *)raw;
            auto t=[MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
            t.boundingBoxBuffer=resolve(g.boundingBoxBuffer,off); t.boundingBoxBufferOffset=off;
            t.boundingBoxStride=g.boundingBoxStride ?: 24; t.boundingBoxCount=g.boundingBoxCount;
            if (!t.boundingBoxBuffer || !fits(g.boundingBoxBuffer,t.boundingBoxCount,t.boundingBoxStride,24)) return false;
            t.intersectionFunctionTableOffset=g.intersectionFunctionTableOffset; t.opaque=g.opaque;
            [geoms addObject:t]; continue;
        }
        if ([raw isKindOfClass:MTL4AccelerationStructureCurveGeometryDescriptor.class]) {
            auto g=(MTL4AccelerationStructureCurveGeometryDescriptor *)raw;
            auto t=[MTLAccelerationStructureCurveGeometryDescriptor descriptor];
            t.controlPointBuffer=resolve(g.controlPointBuffer,off); t.controlPointBufferOffset=off;
            t.radiusBuffer=resolve(g.radiusBuffer,off); t.radiusBufferOffset=off;
            t.indexBuffer=resolve(g.indexBuffer,off); t.indexBufferOffset=off;
            t.controlPointStride=g.controlPointStride ?: 12; t.radiusStride=g.radiusStride ?: 4;
            t.controlPointCount=g.controlPointCount; t.indexType=g.indexType;
            t.segmentControlPointCount=g.segmentControlPointCount; t.segmentCount=g.segmentCount;
            t.curveBasis=g.curveBasis; t.curveType=g.curveType; t.curveEndCaps=g.curveEndCaps; t.opaque=g.opaque;
            NSUInteger width=g.indexType==MTLIndexTypeUInt32 ? 4 : 2;
            if (!t.controlPointBuffer.contents || !t.radiusBuffer.contents || !t.indexBuffer.contents ||
                g.controlPointFormat!=MTLAttributeFormatFloat3 || g.radiusFormat!=MTLAttributeFormatFloat ||
                !fits(g.controlPointBuffer,t.controlPointCount,t.controlPointStride,12) ||
                !fits(g.radiusBuffer,t.controlPointCount,t.radiusStride,4) ||
                !fits(g.indexBuffer,t.segmentCount,width,width) || off%width ||
                t.segmentControlPointCount<2 || t.segmentControlPointCount>4 ||
                t.controlPointCount<t.segmentControlPointCount) return false;
            for (NSUInteger i=0;i<t.segmentCount;i++)
                if (nm_rt_read_index((const uint8_t *)t.indexBuffer.contents+off,t.indexType,i)>
                    t.controlPointCount-t.segmentControlPointCount) return false;
            [geoms addObject:t]; continue;
        }
        if ([raw isKindOfClass:MTL4AccelerationStructureMotionTriangleGeometryDescriptor.class]) {
            auto g=(MTL4AccelerationStructureMotionTriangleGeometryDescriptor *)raw;
            auto t=[MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
            auto ranges=resolve(g.vertexBuffers,off);
            if (!ranges.contents || g.indexBuffer.bufferAddress || g.vertexFormat!=MTLAttributeFormatFloat3 ||
                g.vertexBuffers.length/sizeof(MTL4BufferRange)<pd.motionKeyframeCount) return false;
            t.vertexStride=g.vertexStride ?: 12; t.triangleCount=g.triangleCount;
            auto frames=[NSMutableArray new];
            for (NSUInteger i=0;i<pd.motionKeyframeCount;i++) {
                MTL4BufferRange range;
                memcpy(&range,(char *)ranges.contents+off+i*sizeof(range),sizeof(range));
                NSUInteger vo=0;
                auto k=[MTLMotionKeyframeData new]; k.buffer=resolve(range,vo); k.offset=vo;
                if (!k.buffer.contents || !fits(range,3*t.triangleCount,t.vertexStride,12)) return false;
                [frames addObject:k];
            }
            t.vertexBuffers=frames; t.opaque=g.opaque; [geoms addObject:t]; continue;
        }
        if (![raw isKindOfClass:MTL4AccelerationStructureTriangleGeometryDescriptor.class]) return false;
        MTL4AccelerationStructureTriangleGeometryDescriptor *g=raw;
        if (g.transformationMatrixBuffer.bufferAddress || g.primitiveDataBuffer.bufferAddress ||
            g.vertexFormat!=MTLAttributeFormatFloat3 || g.triangleCount>UINT32_MAX/3) return false;
        auto t=[MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        NSUInteger vo=0, io=0, stride=g.vertexStride ?: 12;
        t.vertexBuffer=resolve(g.vertexBuffer,vo);
        if (stride<12 || stride%4 || vo%4 || !t.vertexBuffer || !nm_rt_mapping(t.vertexBuffer) ||
            g.vertexBuffer.length<12) return false;
        t.vertexBufferOffset=vo; t.vertexStride=stride; t.triangleCount=g.triangleCount;
        t.opaque=g.opaque; t.intersectionFunctionTableOffset=g.intersectionFunctionTableOffset;
        auto last=(g.vertexBuffer.length-12)/stride;
        if (g.indexBuffer.bufferAddress) {
            t.indexBuffer=resolve(g.indexBuffer,io);
            t.indexType=g.indexType; t.indexBufferOffset=io;
            NSUInteger bytes=g.indexType==MTLIndexTypeUInt16 ? 2 : 4;
            if (!t.indexBuffer || io%bytes || g.triangleCount>g.indexBuffer.length/(3*bytes)) return false;
            auto data=(const uint8_t *)nm_rt_mapping(t.indexBuffer);
            if (!data) return false;
            const auto type=g.indexType;
            const NSUInteger count=g.triangleCount*3;
            for (NSUInteger i=0;i<count;i++)
                if (nm_rt_read_index(data+io,type,i)>last) return false;
        } else if (g.triangleCount*3>last+1) return false;
        [geoms addObject:t];
    }
    auto converted=[MTLPrimitiveAccelerationStructureDescriptor descriptor];
    converted.geometryDescriptors=geoms;
    converted.motionKeyframeCount=pd.motionKeyframeCount;
    converted.motionStartTime=pd.motionStartTime; converted.motionEndTime=pd.motionEndTime;
    converted.motionStartBorderMode=pd.motionStartBorderMode; converted.motionEndBorderMode=pd.motionEndBorderMode;
    return nm_rt_build_as_from_descriptor(dst,converted,refit);
}
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    (void)scratchBuffer;
    if (!nm_soft_rt_enabled()) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"MTL4 buildAccelerationStructure: is not implemented"];
        return;
    }
    if (![accelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] ||
        ![descriptor isKindOfClass:[MTLAccelerationStructureDescriptor class]]) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"Unsupported MTL4 acceleration structure or descriptor"];
        return;
    }
    if (!nm_build_m4_as((NMV2AccelerationStructure *)accelerationStructure, descriptor))
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"Invalid acceleration structure geometry or range"];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer {
    [self refitAccelerationStructure:sourceAccelerationStructure
                          descriptor:descriptor
                         destination:destinationAccelerationStructure
                       scratchBuffer:scratchBuffer
                             options:(MTLAccelerationStructureRefitOptions)0];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTL4AccelerationStructureDescriptor *)descriptor
                       destination:(nullable id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(MTL4BufferRange)scratchBuffer
                           options:(MTLAccelerationStructureRefitOptions)options {
    (void)scratchBuffer; (void)options;
    if (!nm_soft_rt_enabled()) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"MTL4 refitAccelerationStructure:options: is not implemented"];
        return;
    }
    id<MTLAccelerationStructure> target = destinationAccelerationStructure ?: sourceAccelerationStructure;
    if (![sourceAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] ||
        ![target isKindOfClass:[NMV2AccelerationStructure class]] ||
        ![descriptor isKindOfClass:[MTLAccelerationStructureDescriptor class]]) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"Unsupported MTL4 acceleration structure refit"];
        return;
    }
    if (!nm_build_m4_as((NMV2AccelerationStructure *)target, descriptor, target == sourceAccelerationStructure))
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"Invalid refit geometry or range"];
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    if (!nm_soft_rt_enabled()) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"MTL4 copyAccelerationStructure: is not implemented"];
        return;
    }
    if (![sourceAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] ||
        ![destinationAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]]) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"Unsupported MTL4 acceleration structure copy"];
        return;
    }
    auto *src = (NMV2AccelerationStructure *)sourceAccelerationStructure;
    auto *dst = (NMV2AccelerationStructure *)destinationAccelerationStructure;
    if (src == dst || src.device != dst.device || !src->_serializedBytes ||
        src->_serializedBytes > dst->_storage.length) {
        [self _reportIndirectError:NM_V2_ERR_INVALID_ARG message:@"Invalid MTL4 acceleration structure copy range"];
        return;
    }
    void *from = nm_rt_mapping(src->_storage);
    void *to = nm_rt_mapping(dst->_storage);
    if (!from || !to) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"MTL4 acceleration structure storage is unmapped"];
        return;
    }
    memmove(to, from, src->_serializedBytes);
    dst->_serializedBytes = src->_serializedBytes;
    dst->_isTlas = src->_isTlas;
    dst->_blas = src->_blas;
    dst->_tlas = src->_tlas;
    dst->_retainedBlas = src->_retainedBlas;
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(MTL4BufferRange)buffer {
    if (!nm_soft_rt_enabled()) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"MTL4 writeCompactedAccelerationStructureSize: is not implemented"];
        return;
    }
    if (![accelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] ||
        !buffer.bufferAddress || buffer.length < sizeof(uint64_t)) {
        [self _reportIndirectError:NM_V2_ERR_INVALID_ARG message:@"Invalid MTL4 compacted size destination"];
        return;
    }
    NSUInteger offset = 0u;
    NMV2Buffer *buf = nm_v2_mtl4_lookup_buf_va(nm_v2_state(_device), buffer.bufferAddress, &offset);
    if (!buf || offset > buf.length || buf.length - offset < sizeof(uint64_t)) {
        [self _reportIndirectError:NM_V2_ERR_INVALID_ARG message:@"Unresolved MTL4 compacted size buffer"];
        return;
    }
    void *mapping = nm_rt_mapping(buf);
    if (!mapping) {
        [self _reportIndirectError:NM_V2_ERR_UNSUPPORTED message:@"MTL4 compacted size buffer is unmapped"];
        return;
    }
    uint64_t sz = (uint64_t)accelerationStructure.size;
    memcpy((uint8_t *)mapping + offset, &sz, sizeof(sz));
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    [self copyAccelerationStructure:sourceAccelerationStructure
            toAccelerationStructure:destinationAccelerationStructure];
}

// --- Barriers, fences, timestamps ---
- (void)_emitBarrierAfterStages:(MTLStages)afterStages
                   beforeStages:(MTLStages)beforeStages
                     visibility:(MTL4VisibilityOptions)visibilityOptions {
    if (_ended) return;
    const uint32_t flushMode = nm_v2_mtl4_barrier_mode(afterStages, beforeStages, visibilityOptions, true);
    if ([_underlyingCB isKindOfClass:[NMV2CommandBuffer class]]) {
        NMV2CommandBuffer *cb = (NMV2CommandBuffer *)_underlyingCB;
        if (cb->_batch) {
            const int32_t rc = nm_v2_batch_barrier(cb->_batch, flushMode, flushMode != 0u);
            if (rc != NM_V2_OK) {
                NMV2_LOCK(cb) {
                    if (!cb->_error) cb->_error = nm_make_error(rc, @"MTL4 compute barrier failed");
                }
                return;
            }
            cb->_hasGpuCommands = YES;
        }
        return;
    }
    [[self _ensureCompute] memoryBarrierWithScope:(MTLBarrierScopeBuffers | MTLBarrierScopeTextures)];
}

- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages
                   beforeStages:(MTLStages)beforeStages
              visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _emitBarrierAfterStages:afterQueueStages
                     beforeStages:beforeStages
                       visibility:visibilityOptions];
}
- (void)barrierAfterStages:(MTLStages)afterStages
         beforeQueueStages:(MTLStages)beforeQueueStages
         visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _emitBarrierAfterStages:afterStages
                     beforeStages:beforeQueueStages
                       visibility:visibilityOptions];
}
- (void)barrierAfterEncoderStages:(MTLStages)afterEncoderStages
              beforeEncoderStages:(MTLStages)beforeEncoderStages
                visibilityOptions:(MTL4VisibilityOptions)visibilityOptions {
    [self _emitBarrierAfterStages:afterEncoderStages
                     beforeStages:beforeEncoderStages
                       visibility:visibilityOptions];
}

static inline uint32_t nm_v2_mtl4_to_nm_stage_mask(MTLStages stages, uint32_t defaultMask) {
    uint32_t mask = 0u;
    // ML may encode compute kernels and transfers in the same network.
    if (stages & MTLStageMachineLearning) mask |= NM_V2_STAGE_COMPUTE | NM_V2_STAGE_BLIT;
    if (stages & MTLStageDispatch) mask |= NM_V2_STAGE_COMPUTE;
    if (stages & MTLStageBlit) mask |= NM_V2_STAGE_BLIT;
    if (stages & (MTLStageVertex | MTLStageObject | MTLStageMesh)) mask |= NM_V2_STAGE_VERTEX;
    if (stages & (MTLStageFragment | MTLStageTile)) mask |= NM_V2_STAGE_FRAGMENT;
    return mask ? mask : defaultMask;
}

static inline BOOL nm_v2_mtl4_emit_fence_sync(id<MTLCommandBuffer> underlyingCB,
                                              id<MTLFence> fence,
                                              BOOL isUpdate,
                                              MTLStages stages,
                                              uint32_t defaultMask,
                                              int32_t *outRc = nullptr) {
    if (![underlyingCB isKindOfClass:[NMV2CommandBuffer class]] ||
        ![fence isKindOfClass:[NMV2Fence class]]) {
        return NO;
    }
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)underlyingCB;
    if (!cb->_batch) return NO;
    NMV2Fence *f = (NMV2Fence *)fence;
    const uint32_t stageMask = nm_v2_mtl4_to_nm_stage_mask(stages, defaultMask);
    nm_v2_note_sync_diag(g_nm_diag_fence_syncs);
    [cb->_retainedObjects addObject:fence];
    int32_t rc;
    if (isUpdate) {
        const BOOL pureCompute = (stageMask == NM_V2_STAGE_COMPUTE);
        const uint32_t hints = pureCompute ? (1u | 2u | 128u) : 0u;
        rc = nm_v2_batch_fence_sync_scoped(cb->_batch, 1u, stageMask,
                                      pureCompute ? NM_V2_STAGE_COMPUTE : 0u, hints);
    } else {
        const uint32_t src = f->_lastSignalStages.load(std::memory_order_acquire);
        const uint32_t spStages = NM_V2_STAGE_COMPUTE | NM_V2_STAGE_VERTEX | NM_V2_STAGE_FRAGMENT;
        const uint32_t hints = (stageMask == NM_V2_STAGE_COMPUTE && src != 0u &&
                                (src & ~spStages) == 0u) ? (1u | 2u | 128u) : 0u;
        rc = nm_v2_batch_fence_sync_scoped(cb->_batch, 0u, src, stageMask, hints);
    }
    if (outRc) *outRc = rc;
    if (rc != NM_V2_OK) {
        NMV2_LOCK(cb) {
            if (!cb->_error) cb->_error = nm_make_error(rc, @"Metal 4 fence encoding failed");
        }
        return YES; // handled here, don't append a second fence via fallback
    }
    if (isUpdate) f->_lastSignalStages.store(stageMask, std::memory_order_release);
    cb->_hasGpuCommands = YES;
    return YES;
}

- (void)updateFence:(id<MTLFence>)fence afterEncoderStages:(MTLStages)stages {
    if (_ended || !fence) return;
    if (nm_v2_mtl4_emit_fence_sync(_underlyingCB, fence, YES, stages,
                                   NM_V2_STAGE_COMPUTE | NM_V2_STAGE_BLIT)) {
        return;
    }
    if (_computeEnc) [_computeEnc updateFence:fence];
    else if (_blitEnc) [_blitEnc updateFence:fence];
    else if ((stages & MTLStageBlit) && !(stages & MTLStageDispatch)) [[self _ensureBlit] updateFence:fence];
    else [[self _ensureCompute] updateFence:fence];
}
- (void)waitForFence:(id<MTLFence>)fence beforeEncoderStages:(MTLStages)stages {
    if (_ended || !fence) return;
    if (nm_v2_mtl4_emit_fence_sync(_underlyingCB, fence, NO, stages,
                                   NM_V2_STAGE_COMPUTE | NM_V2_STAGE_BLIT)) {
        return;
    }
    if (_computeEnc) [_computeEnc waitForFence:fence];
    else if (_blitEnc) [_blitEnc waitForFence:fence];
    else if ((stages & MTLStageBlit) && !(stages & MTLStageDispatch)) [[self _ensureBlit] waitForFence:fence];
    else [[self _ensureCompute] waitForFence:fence];
}

- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    if (_ended) return;
    // A completed segment provides the same conservative boundary for both hints.
    if (granularity != MTL4TimestampGranularityRelaxed && granularity != MTL4TimestampGranularityPrecise) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid compute timestamp granularity");
        return;
    }
    [_computeEnc endEncoding];
    _computeEnc = nil;
    _rawComputeEnc = nil;
    [_blitEnc endEncoding];
    _blitEnc = nil;
    nm4_sample(_underlyingCB, counterHeap, index);
}

- (void)insertDebugSignpost:(NSString *)string {
    if (_computeEnc) [_computeEnc insertDebugSignpost:string];
    else if (_blitEnc) [_blitEnc insertDebugSignpost:string];
}
- (void)pushDebugGroup:(NSString *)string {
    if (_computeEnc) [_computeEnc pushDebugGroup:string];
    else if (_blitEnc) [_blitEnc pushDebugGroup:string];
}
- (void)popDebugGroup {
    if (_computeEnc) [_computeEnc popDebugGroup];
    else if (_blitEnc) [_blitEnc popDebugGroup];
}

- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    _rawComputeEnc = nil;
    if (_computeEnc) { [_computeEnc endEncoding]; _computeEnc = nil; }
    if (_blitEnc) { [_blitEnc endEncoding]; _blitEnc = nil; }
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4CommandBuffer
// ---------------------------------------------------------------------------

static void nm_v2_mtl4_fill_rpd(MTLRenderPassDescriptor *rpd,
                                MTL4RenderPassDescriptor *d4,
                                uint8_t *ioUsedColorMask,
                                BOOL *ioUsedDepth,
                                BOOL *ioUsedStencil,
                                BOOL *ioUsedSamplePositions, NSUInteger spCount) {
    // Clear previously-used slots so we can reuse a single MTLRenderPassDescriptor across passes.
    uint8_t prevColors = *ioUsedColorMask;
    uint8_t newColors = 0u;
    // The public API exposes no occupancy mask. Probe sparse MRT slots,
    // but copy only populated attachments and clear only removed ones.
    auto srcColors = d4.colorAttachments;
    auto dstColors = rpd.colorAttachments;
    for (NSUInteger i = 0; i < 8; ++i) {
        __unsafe_unretained MTLRenderPassColorAttachmentDescriptor *src = srcColors[i];
        if (src.texture || src.resolveTexture) {
            dstColors[i] = src; // Metal attachment arrays copy on assignment.
            newColors |= uint8_t(1u << i);
        } else if (prevColors & (1u << i)) {
            dstColors[i] = nil;
        }
    }
    *ioUsedColorMask = newColors;

    auto depth = d4.depthAttachment;
    if (depth.texture || depth.resolveTexture) {
        rpd.depthAttachment = depth;
        *ioUsedDepth = YES;
    } else if (*ioUsedDepth) {
        rpd.depthAttachment.texture = nil;
        rpd.depthAttachment.resolveTexture = nil;
        *ioUsedDepth = NO;
    }

    auto stencil = d4.stencilAttachment;
    if (stencil.texture || stencil.resolveTexture) {
        rpd.stencilAttachment = stencil;
        *ioUsedStencil = YES;
    } else if (*ioUsedStencil) {
        rpd.stencilAttachment.texture = nil;
        rpd.stencilAttachment.resolveTexture = nil;
        *ioUsedStencil = NO;
    }

    // Always replace the attachment, including mapped -> plain descriptor reuse.
    rpd.rasterizationRateMap = d4.rasterizationRateMap;
    if (d4) {
        rpd.visibilityResultBuffer = d4.visibilityResultBuffer;
        rpd.visibilityResultType = d4.visibilityResultType;
        rpd.renderTargetArrayLength = d4.renderTargetArrayLength;
        rpd.renderTargetWidth = d4.renderTargetWidth;
        rpd.renderTargetHeight = d4.renderTargetHeight;
        rpd.defaultRasterSampleCount = d4.defaultRasterSampleCount;
        rpd.imageblockSampleLength = d4.imageblockSampleLength;
        rpd.threadgroupMemoryLength = d4.threadgroupMemoryLength;
        rpd.tileWidth = d4.tileWidth;
        rpd.tileHeight = d4.tileHeight;
        if (spCount > 0u) {
            MTLSamplePosition spBuf[16];
            const NSUInteger n = std::min<NSUInteger>(spCount, 16u);
            [d4 getSamplePositions:spBuf count:n];
            [rpd setSamplePositions:spBuf count:n];
            *ioUsedSamplePositions = YES;
        }
    } else {
        rpd.visibilityResultBuffer = nil;
        rpd.visibilityResultType = MTLVisibilityResultTypeReset;
        rpd.renderTargetArrayLength = 0u;
        rpd.renderTargetWidth = 0u;
        rpd.renderTargetHeight = 0u;
        rpd.defaultRasterSampleCount = 0u;
        rpd.imageblockSampleLength = 0u;
        rpd.threadgroupMemoryLength = 0u;
        rpd.tileWidth = 0u;
        rpd.tileHeight = 0u;
    }
}

// Explicit opt-in adapter for system MetalFX encoders that require a classic command buffer.
// MetalFX owns the history and pipeline. No substitution of the framework's feature queries.
@protocol NMClassicFXEncoder <NSObject>
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)commandBuffer;
- (id<MTLTexture>)outputTexture;
@end

@interface NMV2MTL4CommandBuffer : NMV2Object <MTL4CommandBuffer> {
@public
    __strong id<MTLDevice> _device;
    __strong id<MTLCommandQueue> _backingQueue;
    __strong id<MTLCommandBuffer> _underlyingCB;
    __strong NMV2MTL4CommandAllocator *_allocator;
    // Last encoder stage drives presentation eligibility at commit.
    MTLStages _lastStage;
    __strong MTLRenderPassDescriptor *_reusedRpd;
    MTLRenderPassDescriptor *_parallelPass;
    MTL4RenderEncoderOptions _parallelFlags;
    BOOL _hasEncoder;
    __strong NMV2MTL4RenderCommandEncoder *_reusedRenderEnc;
    __strong NMV2MTL4ComputeCommandEncoder *_reusedComputeEnc;
    uint8_t _reusedColorMask;
    BOOL _reusedDepth;
    BOOL _reusedStencil;
    BOOL _reusedSamplePositions;
    NSString *_label;
    BOOL _ended;
    std::atomic<bool> _committed;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device backingQueue:(id<MTLCommandQueue>)backingQueue;
@end

static NMV2MTL4CommandAllocator *nm4_grid_owner(NMV2MTL4CommandBuffer *cb) {
    return cb ? cb->_allocator : nil;
}
static NM4Arena &nm4_arena(NMV2MTL4CommandBuffer *cb) { return cb->_allocator->_arena; }

// ML runs as an ordered CPU/DSP segment. Its completion is guaranteed by
// the segment executor. Flush the adjacent GPU batch, including non-SP caches.
// Use the transfer domain for ML fences to avoid compute-only shortcuts.
static void nm_v2_ml_sync(NMV2MTL4CommandBuffer *cb4, id<MTLFence> fence, BOOL update) {
    if (!cb4 || cb4->_ended || !cb4->_underlyingCB) return;
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)cb4->_underlyingCB;
    auto &htp = nm_v2_mtl4_htp_runtime();
    if (fence) {
        int32_t fenceRc = NM_V2_OK;
        if (nm_v2_mtl4_emit_fence_sync(cb, fence, update, MTLStageMachineLearning,
                                       NM_V2_STAGE_BLIT, &fenceRc)) {
            if (fenceRc != NM_V2_OK) {
                htp.mlSyncErrors.fetch_add(1ULL, std::memory_order_relaxed);
            } else if (update) {
                htp.mlFenceUpdates.fetch_add(1ULL, std::memory_order_relaxed);
            } else {
                htp.mlFenceWaits.fetch_add(1ULL, std::memory_order_relaxed);
            }
            return;
        }
    }
    const int32_t rc = (!fence && cb->_batch) ? nm_v2_batch_barrier(cb->_batch, 1u, 1u)
                                             : NM_V2_ERR_INVALID_ARG;
    if (rc == NM_V2_OK) {
        cb->_hasGpuCommands = YES;
        htp.mlBarrierSyncs.fetch_add(1ULL, std::memory_order_relaxed);
    } else {
        htp.mlSyncErrors.fetch_add(1ULL, std::memory_order_relaxed);
        NMV2_LOCK(cb) {
            if (!cb->_error) cb->_error = nm_make_error(rc, @"Metal 4 ML synchronization failed");
        }
    }
}

static bool nm4_gpu_unary(id<MTLDevice>, id<MTLCommandBuffer>, const NMV2MTL4MLDispatch &);
static bool nm_v2_mtl4_try_gpu_matmul(id<MTLDevice> dev, id<MTLCommandBuffer> ucb, const NMV2MTL4MLDispatch &d);

// MPSCommandBuffer forwards commitAndContinue when its backing object
// implements it. Split the recording without submitting ahead of queue waits.
@interface NMGraphRecording : NSObject
// The recording owns this proxy through _retainedObjects.
@property(nonatomic, weak) NMV2CommandBuffer *recording;
@end
@implementation NMGraphRecording
- (BOOL)respondsToSelector:(SEL)sel {
    return [super respondsToSelector:sel] || [_recording respondsToSelector:sel];
}
- (BOOL)conformsToProtocol:(Protocol *)proto {
    return [super conformsToProtocol:proto] || [_recording conformsToProtocol:proto];
}
- (id)forwardingTargetForSelector:(SEL)sel {
    NMV2CommandBuffer *cb = _recording;
    return [cb respondsToSelector:sel] ? cb : [super forwardingTargetForSelector:sel];
}
- (void)commitAndContinue {
    NMV2CommandBuffer *cb = _recording;
    if (!cb) return;
    if (cb->_activeEncoderTotalAtomic.load(std::memory_order_acquire)) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"Cannot split MPSGraph recording");
        return;
    }
    // Prefer an intra-batch GPU barrier so multi-pass MPSGraph networks stay pipelined
    // in a single submission instead of serializing every commitAndContinue on nm_v2_wait_fence.
    if (cb->_batch && nm_v2_batch_barrier(cb->_batch, 1u, 1u) == NM_V2_OK) {
        cb->_hasGpuCommands = YES;
        return;
    }
    if (![cb _sealCurrentBatchSegment])
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"Cannot split MPSGraph recording");
}
@end

static void nm_v2_mtl4_cb_append_ml_dispatch(NMV2MTL4CommandBuffer *cb4, NMV2MTL4MLDispatch &&d, id<MTLHeap> heap) {
    if (!cb4 || cb4->_ended || !cb4->_underlyingCB) return;
    auto cb = cb4->_underlyingCB;
    if (!d.pso || d.pso.device != cb4->_device || !nm_v2_mtl4_valid_bindings(d)) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Invalid ML pipeline or table");
        return;
    }
    for (auto *t : d.tensors) {
        if (t.device != cb4->_device) {
            nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Missing or foreign ML tensor");
            return;
        }
    }
    if (heap && (![heap isKindOfClass:NMV2Heap.class] || heap.device != cb4->_device ||
                 heap.type != MTLHeapTypeAutomatic || heap.size < d.pso.intermediatesHeapSize)) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Invalid ML intermediates heap");
        return;
    }
    if (d.pso->_graph) {
        auto adapter = [NMGraphRecording new];
        NMV2CommandBuffer *recording = (NMV2CommandBuffer *)cb;
        adapter.recording = recording;
        MPSGraphTensorData *input = [[NSClassFromString(@"MPSGraphTensorData") alloc] initWithMTLTensor:d.tensors[0]];
        MPSGraphTensorData *output = [[NSClassFromString(@"MPSGraphTensorData") alloc] initWithMTLTensor:d.tensors[1]];
        MPSCommandBuffer *commands = [NSClassFromString(@"MPSCommandBuffer") commandBufferWithCommandBuffer:(id<MTLCommandBuffer>)adapter];
        // Graph tensor data aliases the original strided buffers, and MPSAutoCache
        // retains/references the command buffer proxy until GPU completion. Keep the
        // proxy, MPSCommandBuffer, graph tensor wrappers, and tensors alive through
        // completion across all split command segments to prevent use-after-free.
        nm_v2_cb_retain_fast(recording, adapter);
        if (commands) nm_v2_cb_retain_fast(recording, commands);
        if (input) nm_v2_cb_retain_fast(recording, input);
        if (output) nm_v2_cb_retain_fast(recording, output);
        nm_v2_cb_retain_fast(recording, d.pso);
        nm_v2_cb_retain_fast(recording, d.tensors[0]);
        nm_v2_cb_retain_fast(recording, d.tensors[1]);
        if (!input || !output || !commands ||
            ![d.pso->_graph encodeToCommandBuffer:commands inputsArray:@[input]
                                      resultsArray:@[output] executionDescriptor:nil].count)
            nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"MPSGraph encoding failed");
        return;
    }
    if (heap) {
        d.scratch = (NMV2Buffer *)[heap newBufferWithLength:d.pso.intermediatesHeapSize options:heap.resourceOptions];
        if (!d.scratch || !d.scratch->_res.cpu_ptr) {
            nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Insufficient or unavailable ML intermediates heap");
            return;
        }
    }
    if (nm4_gpu_unary(cb4->_device, cb4->_underlyingCB, d)) return;
    if (nm_v2_mtl4_try_gpu_matmul(cb4->_device, cb4->_underlyingCB, d)) return;
    // Seal prior GPU work and retain the bindings in the command segment.
    // Subsequent GPU batches and queue feedback must follow ML completion.
    NMV2CommandBuffer *parent = (NMV2CommandBuffer *)cb4->_underlyingCB;
    const NMV2MTL4MLDispatch snapshot = std::move(d);
    if (![parent _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *, uint64_t, NSError **err) {
        if (nm_v2_mtl4_execute_ml_dispatch(snapshot)) return YES;
        if (err) *err = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid or unsupported ML tensor binding");
        return NO;
    }]) nm_v2_mtl4_report_cb_error(parent, NM_V2_ERR_BACKEND, @"Failed to record ML command segment");
}

@implementation NMV2MTL4CommandBuffer
- (NSDictionary *)nmBreadcrumbSnapshot {
    return [(NMV2CommandBuffer *)_underlyingCB nmBreadcrumbSnapshot];
}
- (instancetype)initWithDevice:(id<MTLDevice>)device backingQueue:(id<MTLCommandQueue>)backingQueue {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _backingQueue = backingQueue;
    _reusedColorMask = 0u;
    _reusedDepth = NO;
    _reusedStencil = NO;
    _reusedSamplePositions = NO;
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label {
    _label = [label copy];
    if (_label && _underlyingCB) _underlyingCB.label = _label;
}

- (void)_beginWithAllocator:(id<MTL4CommandAllocator>)allocator
                    options:(MTL4CommandBufferOptions * _Nullable)options {
    _allocator = [allocator isKindOfClass:[NMV2MTL4CommandAllocator class]]
        ? (NMV2MTL4CommandAllocator *)allocator : nil;
    _ended = NO;
    _committed = NO;
    _lastStage = (MTLStages)0;
    _parallelPass = nil;
    _parallelFlags = MTL4RenderEncoderOptionNone;
    _hasEncoder = NO;
    if ([options isKindOfClass:MTL4CommandBufferOptions.class] && options.logState) {
        auto desc=[MTLCommandBufferDescriptor new];
        if (![options.logState respondsToSelector:@selector(addLogHandler:)]) {
            _underlyingCB = [_backingQueue commandBuffer];
            nm_v2_mtl4_report_cb_error(_underlyingCB,NM_V2_ERR_UNSUPPORTED,@"Invalid shader log state");
            _ended=YES;
            return;
        }
        desc.logState=options.logState;
        _underlyingCB=[_backingQueue commandBufferWithDescriptor:desc];
    } else _underlyingCB = [_backingQueue commandBuffer];
    if (!_allocator || _allocator.device != _device ||
        (options && ![options isKindOfClass:[MTL4CommandBufferOptions class]])) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid allocator or command buffer options");
        _ended = YES;
        return;
    }
    if (_label) _underlyingCB.label = _label;
}

- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator {
    [self _beginWithAllocator:allocator options:nil];
}

- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator
                                options:(MTL4CommandBufferOptions *)options {
    [self _beginWithAllocator:allocator options:options];
}

- (BOOL)nm_encodeClassicFX:(id<NMClassicFXEncoder>)effect {
    if (!_underlyingCB || _ended || _committed.load(std::memory_order_acquire) ||
        (_parallelFlags & MTL4RenderEncoderOptionSuspending) ||
        ![effect respondsToSelector:@selector(encodeToCommandBuffer:)] ||
        ![effect respondsToSelector:@selector(outputTexture)] ||
        effect.outputTexture.device != _device) return NO;
    auto *cb = (NMV2CommandBuffer *)_underlyingCB;
    if (cb->_activeEncoderTotalAtomic.load(std::memory_order_acquire)) return NO;
    _hasEncoder = YES;
    _lastStage = MTLStageDispatch;
    nm_v2_cb_retain_fast(cb, effect);
    [effect encodeToCommandBuffer:_underlyingCB];
    return _underlyingCB.error == nil;
}

- (void)endCommandBuffer {
    _ended = YES;
}

- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor {
    return [self renderCommandEncoderWithDescriptor:descriptor options:0];
}

- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)descriptor
                                                                    options:(MTL4RenderEncoderOptions)options {
    if (!_underlyingCB || _ended) return nil;
    const bool resume = options & MTL4RenderEncoderOptionResuming;
    const bool suspend = options & MTL4RenderEncoderOptionSuspending;
    if ((options & ~(MTL4RenderEncoderOptionResuming | MTL4RenderEncoderOptionSuspending)) ||
        (resume && _hasEncoder) || (_parallelFlags & MTL4RenderEncoderOptionSuspending) ||
        (options && (!descriptor || _parallelPass))) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Invalid parallel render pass order");
        return nil;
    }
    _hasEncoder = YES;
    // MTLRenderPassDescriptor's setSamplePositions:nil count:0 does not clear the stored count
    // in Metal.framework; recreate _reusedRpd when transitioning from custom positions back to none.
    const NSUInteger spCount = descriptor ? [descriptor getSamplePositions:nullptr count:0u] : 0u;
    // Preserve an outstanding encoder's private descriptor even on overlapping recordings.
    if (!_reusedRpd || (_reusedRenderEnc && !_reusedRenderEnc->_ended) ||
        (_reusedSamplePositions && spCount == 0u)) {
        _reusedRpd = [MTLRenderPassDescriptor renderPassDescriptor];
        _reusedColorMask = 0u;
        _reusedDepth = NO;
        _reusedStencil = NO;
        _reusedSamplePositions = NO;
    }
    nm_v2_mtl4_fill_rpd(_reusedRpd, descriptor, &_reusedColorMask, &_reusedDepth, &_reusedStencil, &_reusedSamplePositions, spCount);
    if (options) {
        // Keep the original descriptor for batch validation. Each independent
        // A740 pass materializes intermediate attachments to device memory.
        _parallelFlags = options;
        _parallelPass = [_reusedRpd copy];
        auto prepare = [&](MTLRenderPassAttachmentDescriptor *a) {
            if (!a.texture) return !a.resolveTexture;
            if (a.resolveTexture && (a.texture.sampleCount <= 1 ||
                a.resolveTexture.sampleCount != 1 || a.resolveTexture.device != a.texture.device)) return false;
            if (a.texture.storageMode == MTLStorageModeMemoryless) {
                // Explicit NativeMetal transient attachments have private spill backing.
                // Only the internal segments may store/load it. Never export it
                // or advertise zero-DDR render targets to the compositor.
                const bool color = [a isKindOfClass:MTLRenderPassColorAttachmentDescriptor.class];
                if (!color && (a.texture.sampleCount != 1 || a.resolveTexture ||
                    a.storeAction != MTLStoreActionDontCare ||
                    (a.texture.pixelFormat != MTLPixelFormatDepth32Float &&
                     a.texture.pixelFormat != MTLPixelFormatStencil8 &&
                     !(a.texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 &&
                       _reusedRpd.depthAttachment.texture == a.texture &&
                       _reusedRpd.stencilAttachment.texture == a.texture)))) return false;
                if (![a.texture isKindOfClass:NMV2Texture.class] ||
                    a.loadAction == MTLLoadActionLoad ||
                    (a.storeAction != MTLStoreActionDontCare &&
                     a.storeAction != MTLStoreActionMultisampleResolve) ||
                    (a.storeAction == MTLStoreActionMultisampleResolve && !a.resolveTexture) ||
                    (a.resolveTexture && a.resolveTexture.storageMode == MTLStorageModeMemoryless))
                    return false;
            }
            if (resume) a.loadAction = MTLLoadActionLoad;
            if (suspend) {
                a.storeAction = MTLStoreActionStore;
                a.resolveTexture = nil;
            }
            return true;
        };
        BOOL ok = !descriptor.imageblockSampleLength && !descriptor.threadgroupMemoryLength &&
                  prepare(_reusedRpd.depthAttachment) && prepare(_reusedRpd.stencilAttachment);
        for (NSUInteger i = 0; ok && i < 8; ++i) ok = prepare(_reusedRpd.colorAttachments[i]);
        if (!ok) {
            nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_UNSUPPORTED, @"Parallel pass requires storable attachments");
            return nil;
        }
        if (resume && _reusedRpd.visibilityResultBuffer)
            _reusedRpd.visibilityResultType = MTLVisibilityResultTypeAccumulate;
    }
    _lastStage = MTLStageFragment;
    if (_reusedRenderEnc && _reusedRenderEnc->_ended &&
        CFGetRetainCount((__bridge CFTypeRef)_reusedRenderEnc) == 1) {
        [_reusedRenderEnc _resetForCommandBuffer:self underlyingCB:_underlyingCB origRpd:_reusedRpd];
        _reusedRenderEnc->_suspending = suspend;
        return _reusedRenderEnc;
    }
    NMV2MTL4RenderCommandEncoder *re4 = [[NMV2MTL4RenderCommandEncoder alloc] initWithDevice:_device
                                                                               commandBuffer:self
                                                                                underlyingCB:_underlyingCB
                                                                                     origRpd:_reusedRpd];
    if (re4) re4->_suspending = suspend;
    _reusedRenderEnc = re4;
    return re4;
}

- (nullable id<MTL4ComputeCommandEncoder>)computeCommandEncoder {
    if (!_underlyingCB || _ended) return nil;
    if (_parallelFlags & MTL4RenderEncoderOptionSuspending) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Encoder after suspended pass");
        return nil;
    }
    _hasEncoder = YES;
    _lastStage = MTLStageDispatch;
    if (_reusedComputeEnc && _reusedComputeEnc->_ended &&
        CFGetRetainCount((__bridge CFTypeRef)_reusedComputeEnc) == 1) {
        [_reusedComputeEnc _resetForCommandBuffer:self underlyingCB:_underlyingCB];
        return _reusedComputeEnc;
    }
    NMV2MTL4ComputeCommandEncoder *ce4 = [[NMV2MTL4ComputeCommandEncoder alloc] initWithDevice:_device
                                                                                 commandBuffer:self
                                                                                  underlyingCB:_underlyingCB];
    _reusedComputeEnc = ce4;
    return ce4;
}

- (nullable id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder {
    if (!_underlyingCB || _ended) return nil;
    if (_parallelFlags & MTL4RenderEncoderOptionSuspending) {
        nm_v2_mtl4_report_cb_error(_underlyingCB, NM_V2_ERR_INVALID_ARG, @"Encoder after suspended pass");
        return nil;
    }
    _hasEncoder = YES;
    _lastStage = MTLStageMachineLearning;
    return [[NMV2MTL4MachineLearningCommandEncoder alloc] initWithDevice:_device commandBuffer:self];
}

- (void)useResidencySet:(id<MTLResidencySet>)residencySet {
    if (residencySet) [_underlyingCB useResidencySet:residencySet];
}

- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0u; i < count; ++i) {
        [self useResidencySet:residencySets[i]];
    }
}

- (void)pushDebugGroup:(NSString *)string {
    [_underlyingCB pushDebugGroup:string];
}
- (void)popDebugGroup {
    [_underlyingCB popDebugGroup];
}

- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index {
    if (!_ended) nm4_sample(_underlyingCB, counterHeap, index);
}

// Recording-time diagnostics for paired probes. No resource mapping.
- (NSArray<NSNumber *> *)nmv2EncodingCounts {
    auto cb = (NMV2CommandBuffer *)_underlyingCB;
    return cb ? @[@(cb->_gpuIcbCount), @(cb->_icbReadbacks),
                  @(cb->_segments.count), @(cb->_gpuCounterCount)] : nil;
}

- (void)resolveCounterHeap:(id<MTL4CounterHeap>)counterHeap
                 withRange:(NSRange)range
                intoBuffer:(MTL4BufferRange)bufferRange
                 waitFence:(nullable id<MTLFence>)fenceToWait
               updateFence:(nullable id<MTLFence>)fenceToUpdate {
    if (_ended || !_underlyingCB) return;
    auto *cb = (NMV2CommandBuffer *)_underlyingCB;
    auto *heap = (NMV2MTL4CounterHeap *)counterHeap;
    NSUInteger off = 0;
    auto *dst = nm_v2_mtl4_lookup_buf_va(nm_v2_state(_device), bufferRange.bufferAddress, &off);
    if (![heap isKindOfClass:[NMV2MTL4CounterHeap class]] || heap->_device != _device ||
        range.location > heap.count || !range.length || range.length > heap.count - range.location ||
        range.length > bufferRange.length / 8 || (off & 7) ||
        !nm_v2_mtl4_valid_span(dst, off, range.length * 8) || dst->_isGpuRo ||
        (fenceToWait && (![fenceToWait isKindOfClass:[NMV2Fence class]] || fenceToWait.device != _device)) ||
        (fenceToUpdate && (![fenceToUpdate isKindOfClass:[NMV2Fence class]] || fenceToUpdate.device != _device))) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Invalid counter resolve range or fence");
        return;
    }
    const NSUInteger bytes = range.length * 8;
    int32_t rc = NM_V2_OK;
    if (fenceToWait && (!nm_v2_mtl4_emit_fence_sync(cb, fenceToWait, NO, MTLStageBlit, NM_V2_STAGE_BLIT, &rc)
                        || rc != NM_V2_OK)) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"Counter wait failed");
        return;
    }
#if NM_V2_HOST_TEST
    // Mock command streams retire NOPs. Emulate only the shader at retirement,
    // with a separate implementation from the CPU query oracle.
    if (![cb _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *, uint64_t, NSError **) {
        if (!dst->_res.cpu_ptr) return NO;
        auto src = (const uint64_t *)heap->_ticks->_res.cpu_ptr + range.location;
        auto out = (uint64_t *)((uint8_t *)dst->_res.cpu_ptr + off);
        for (NSUInteger i = 0; i < range.length; ++i)
            out[i] = nm4_mock_scale(src[i]);
        return YES;
    }]) nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"Counter mock failed");
    (void)bytes;
#else
    NSError *error = nil;
    id<MTLComputePipelineState> scale;
    { std::lock_guard guard(heap->_scaleLock);
        if (!heap->_scale) {
            auto lib = [_device newLibraryWithSource:@(nm4CounterSource) options:nil error:&error];
            auto fn = [lib newFunctionWithName:@"nm4_scale"];
            if (fn) heap->_scale = [_device newComputePipelineStateWithFunction:fn error:&error];
        }
        scale = heap->_scale;
    }
    // Keep the public blit fence scope. Full barriers bridge CP timestamp
    // writes to shader loads and publish shader stores to all later stages.
    if (!scale || !cb->_batch || nm_v2_batch_barrier(cb->_batch, 1u, 1u) != NM_V2_OK) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, error.localizedDescription ?: @"Counter pipeline unavailable");
        return;
    }
    id<MTLComputeCommandEncoder> enc = [(id<MTLCommandBuffer>)cb computeCommandEncoder];
    if (!enc) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"Counter dispatch unavailable");
        return;
    }
    [enc setComputePipelineState:scale];
    [enc setBuffer:(id<MTLBuffer>)heap->_ticks offset:range.location * 8 atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)dst offset:off atIndex:1];
    // Exact grid even on devices without nonuniform threadgroups.
    NSUInteger width = 1;
    while (width < 64 && width * 2 <= scale.maxTotalThreadsPerThreadgroup &&
           range.length % (width * 2) == 0) width *= 2;
    [enc dispatchThreadgroups:MTLSizeMake(bytes / 8 / width, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [enc endEncoding];
    cb->_gpuCounterCount += range.length;
    cb->_batchTimestampStorage = nil;
    if (nm_v2_batch_barrier(cb->_batch, 1u, 1u) != NM_V2_OK) {
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"Counter publication failed");
        return;
    }
#endif
    if (fenceToUpdate && !nm_v2_mtl4_emit_fence_sync(cb, fenceToUpdate, YES, MTLStageBlit, NM_V2_STAGE_BLIT))
        nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_BACKEND, @"Counter signal failed");
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4CommandQueue
// ---------------------------------------------------------------------------

// An external presenter must install the dependency synchronously, before
// signalDrawable returns. Each ticket belongs to exactly one acquisition.
// Present requests (including timed ones) remain owned by the application.
// The ticket may be released before or after the request, never before retirement.
typedef void (^NM4DrawableTicket)(NSError *error);
@protocol NM4DeferredDrawable <MTLDrawable>
- (NM4DrawableTicket)nmv2BeginPresentationDependency;
@end

// An opt-in, per-acquisition wrapper for a native texture presenter.
// Both signalDrawable and all present variants must use this same object.
// Merely recognizing an IOSurface never proves the consumer observes a fence.
@interface NM4ManagedDrawable : NSObject <NM4DeferredDrawable> {
@public
    id<MTLDrawable> _target;
    id<MTLTexture> _texture;
    dispatch_queue_t _presentQueue;
    dispatch_group_t _ready;
    std::atomic<bool> _failed;
}
@end
@implementation NM4ManagedDrawable
- (id<MTLTexture>)texture { return _texture; }
- (id)forwardingTargetForSelector:(SEL)sel { return _target; }
- (NM4DrawableTicket)nmv2BeginPresentationDependency {
    dispatch_group_enter(_ready);
    return ^(NSError *error) {
        if (error) self->_failed.store(true, std::memory_order_release);
        dispatch_group_leave(self->_ready);
    };
}
- (void)enqueue:(void (^)(id<MTLDrawable>))request {
    dispatch_group_notify(_ready, _presentQueue, ^{
        if (!self->_failed.load(std::memory_order_acquire)) request(self->_target);
    });
}
- (void)present { [self enqueue:^(id<MTLDrawable> d) { [d present]; }]; }
- (void)presentAtTime:(CFTimeInterval)t {
    [self enqueue:^(id<MTLDrawable> d) { [d presentAtTime:t]; }];
}
- (void)presentAfterMinimumDuration:(CFTimeInterval)t {
    [self enqueue:^(id<MTLDrawable> d) { [d presentAfterMinimumDuration:t]; }];
}
- (NSUInteger)drawableID { return _target.drawableID; }
- (CFTimeInterval)presentedTime { return _target.presentedTime; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block { [_target addPresentedHandler:block]; }
@end

struct NMV2MTL4PendingWait {
    __strong id<MTLEvent> event;
    uint64_t value = 0ULL;
};

@interface NMV2MTL4CommandQueue : NMV2Object <MTL4CommandQueue> {
@public
    __strong id<MTLDevice> _device;
    __strong id<MTLCommandQueue> _underlyingQueue;
    dispatch_queue_t _feedbackQueue;
    BOOL _hasCustomFeedbackQueue;
    NSString *_label;
    os_unfair_lock _lock;
    // Serialize draining waits through enqueue, never across GPU retirement.
    std::recursive_mutex _submitLock;
    BOOL _nativeResidency;
    __strong NSHashTable<id<MTLDrawable>> *_acquiredDrawables;
    __weak id<MTLDrawable> _preparedDrawable;
    __weak NMV2CommandBuffer *_preparedCB;
    uint64_t _handoffEpoch;
    BOOL _mergeHandoff;
    std::atomic<bool> _hasAcquired;
    std::atomic<bool> _hasPendingWaits;
    std::vector<NMV2MTL4PendingWait> _pendingWaits;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
               underlyingQueue:(id<MTLCommandQueue>)underlyingQueue;
@end

@implementation NMV2MTL4CommandQueue
- (instancetype)initWithDevice:(id<MTLDevice>)device
                    descriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
               underlyingQueue:(id<MTLCommandQueue>)underlyingQueue {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _underlyingQueue = underlyingQueue;
    const char *merge = getenv("NM_MTL4_MERGE_HANDOFF");
    _mergeHandoff = !merge || strcmp(merge,"1") == 0;
    _label = [descriptor.label copy];
    _feedbackQueue = descriptor.feedbackQueue;
    _hasCustomFeedbackQueue = (_feedbackQueue != nil);
    if (!_feedbackQueue) _feedbackQueue = dispatch_queue_create("org.unixnu.nativemetal.mtl4.feedback", DISPATCH_QUEUE_SERIAL);
    _lock = OS_UNFAIR_LOCK_INIT;
    _nativeResidency = [underlyingQueue isKindOfClass:[NMV2CommandQueue class]];
    _hasPendingWaits.store(false, std::memory_order_relaxed);
    return self;
}

- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }

- (void)_drainPendingWaitsIntoCB:(id<MTLCommandBuffer>)cb {
    if (__builtin_expect(!_hasPendingWaits.load(std::memory_order_acquire), 1)) return;
    std::vector<NMV2MTL4PendingWait> waits;
    os_unfair_lock_lock(&_lock);
    if (!_pendingWaits.empty()) {
        waits.swap(_pendingWaits);
        _hasPendingWaits.store(false, std::memory_order_release);
    }
    os_unfair_lock_unlock(&_lock);
    for (const auto &w : waits) {
        if (!w.event) continue;
        // encodeWaitForEvent appends to the recorded stream. Queue waits
        // belong to the pre-submit dependency list, before even segment 0.
        NMV2CommandBuffer *target = (NMV2CommandBuffer *)cb;
        if (![target isKindOfClass:[NMV2CommandBuffer class]] ||
            ![w.event isKindOfClass:[NMV2Event class]]) {
            [cb encodeWaitForEvent:w.event value:w.value];
            continue;
        }
        NMV2PendingEventOp *op = [NMV2PendingEventOp new];
        op->_event = (NMV2Event *)w.event;
        op->_value = w.value;
        NMV2_LOCK(target) {
            if (!target->_pendingEventWaits) target->_pendingEventWaits = [NSMutableArray new];
            [target->_pendingEventWaits addObject:op];
            [target->_retainedObjects addObject:w.event];
            target->_hasEventWaits = YES;
        }
    }
}

static bool nm4_same_pass(MTLRenderPassDescriptor *a, MTLRenderPassDescriptor *b) {
    auto same = [](MTLRenderPassAttachmentDescriptor *x, MTLRenderPassAttachmentDescriptor *y) {
        if (!x.texture && !y.texture) return !x.resolveTexture && !y.resolveTexture;
        return x.texture == y.texture && x.slice == y.slice && x.level == y.level &&
            x.depthPlane == y.depthPlane && x.resolveTexture == y.resolveTexture &&
            x.resolveSlice == y.resolveSlice && x.resolveLevel == y.resolveLevel &&
            x.resolveDepthPlane == y.resolveDepthPlane && x.loadAction == y.loadAction &&
            x.storeAction == y.storeAction && x.storeActionOptions == y.storeActionOptions;
    };
    for (NSUInteger i = 0; i < 8; ++i) {
        auto x = a.colorAttachments[i], y = b.colorAttachments[i];
        if (!same(x,y)) return false;
        if (x.texture && x.loadAction == MTLLoadActionClear) {
            auto c = x.clearColor, d = y.clearColor;
            if (memcmp(&c, &d, sizeof(c))) return false;
        }
    }
    MTLSamplePosition x[16], y[16];
    NSUInteger n = [a getSamplePositions:nullptr count:0];
    if (n > 16 || n != [b getSamplePositions:nullptr count:0]) return false;
    if (n) {
        [a getSamplePositions:x count:n];
        [b getSamplePositions:y count:n];
        if (memcmp(x,y,n*sizeof(*x))) return false;
    }
    return
        same(a.depthAttachment,b.depthAttachment) && same(a.stencilAttachment,b.stencilAttachment) &&
        a.depthAttachment.clearDepth == b.depthAttachment.clearDepth &&
        a.stencilAttachment.clearStencil == b.stencilAttachment.clearStencil &&
        a.depthAttachment.depthResolveFilter == b.depthAttachment.depthResolveFilter &&
        a.stencilAttachment.stencilResolveFilter == b.stencilAttachment.stencilResolveFilter &&
        a.visibilityResultBuffer == b.visibilityResultBuffer && a.visibilityResultType == b.visibilityResultType &&
        a.rasterizationRateMap == b.rasterizationRateMap && a.defaultRasterSampleCount == b.defaultRasterSampleCount &&
        a.renderTargetWidth == b.renderTargetWidth && a.renderTargetHeight == b.renderTargetHeight &&
        a.renderTargetArrayLength == b.renderTargetArrayLength && a.tileWidth == b.tileWidth && a.tileHeight == b.tileHeight;
}

- (void)_commitBuffers:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers
                 count:(NSUInteger)count
               options:(MTL4CommitOptions * _Nullable)options {
    std::unique_lock submit(_submitLock);
    static const SEL sGetDispSel = sel_registerName("commitFeedbackDispatch");
    static const SEL sExecSel = sel_registerName("executeBlocksWithCommitFeedback:");
    id fbDispatch = nil;
    if (options && [options respondsToSelector:sGetDispSel]) {
        fbDispatch = ((id (*)(id, SEL))objc_msgSend)(options, sGetDispSel);
    }

    // Collect valid underlying CBs first so we can attach the completion handler to the last one
    // BEFORE calling -commit on it.
    std::vector<__strong id<MTLCommandBuffer>> ucbs;
    // Avoid a vector allocation for the normal single-command submission.
    id<MTLCommandBuffer> single = nil;
    MTLRenderPassDescriptor *pending = nil;
    bool invalidPass = false, parallel = false;
    if (commandBuffers && count > 1) ucbs.reserve(count);
    for (NSUInteger i = 0u; commandBuffers && i < count; ++i) {
        __unsafe_unretained id<MTL4CommandBuffer> cb4 = commandBuffers[i];
        if (![cb4 isKindOfClass:[NMV2MTL4CommandBuffer class]]) continue;
        NMV2MTL4CommandBuffer *ncb = (NMV2MTL4CommandBuffer *)cb4;
        if (!ncb->_underlyingCB) continue;
        if (!ncb->_ended || ncb->_device != _device) continue;
        if (ncb->_committed.exchange(true, std::memory_order_acq_rel)) continue;
        NMV2CommandBuffer *recorded = (NMV2CommandBuffer *)ncb->_underlyingCB;
        if (pending || ncb->_parallelFlags) {
            parallel = true;
            const bool resume = ncb->_parallelFlags & MTL4RenderEncoderOptionResuming;
            if (resume != (pending != nil) || (pending && !nm4_same_pass(pending,ncb->_parallelPass)) ||
                recorded->_error) invalidPass = true;
            pending = ncb->_parallelFlags & MTL4RenderEncoderOptionSuspending ? ncb->_parallelPass : nil;
        }
        // No queue has enqueued this recording yet. Transfer it before
        // attaching waits, taking the residency snapshot or committing.
        auto *destination = (NMV2CommandQueue *)_underlyingQueue;
        if (recorded->_hasCpuBlitInFlight && recorded->_queue != destination) {
            destination->_pendingCpuBlitCount.fetch_add(1u, std::memory_order_release);
            if (recorded->_queue) recorded->_queue->_pendingCpuBlitCount.fetch_sub(1u, std::memory_order_release);
        }
        if (recorded->_queue != destination) {
            // This recording already owns an admission slot. Completion and
            // abandonment return it on the submit queue, not the backing queue.
            destination->_activeCommandBufferCount.fetch_add(1, std::memory_order_relaxed);
            [recorded->_queue _releaseCommandBufferSlot:NO];
            recorded->_queue = destination;
        }
        if (count == 1) single = ncb->_underlyingCB;
        else ucbs.push_back(ncb->_underlyingCB);
    }

    const NSUInteger accepted = single ? 1 : ucbs.size();
    if (invalidPass || pending || (parallel && accepted != count)) {
        auto reject = [](id<MTLCommandBuffer> cb) {
            nm_v2_mtl4_report_cb_error(cb, NM_V2_ERR_INVALID_ARG, @"Incomplete or mismatched parallel render pass");
        };
        if (single) reject(single);
        for (auto cb : ucbs) reject(cb);
    }
    NSError *submissionError = nil;
    if (accepted != count) {
        NSString *message = [NSString stringWithFormat:
            @"Metal 4 commit accepted %lu of %lu buffers (check recording end, device and reuse)",
            (unsigned long)accepted, (unsigned long)count];
        nm_v2_oslog_err("%s", message.UTF8String);
        submissionError = [NSError errorWithDomain:MTL4CommandQueueErrorDomain
            code:MTL4CommandQueueErrorInternal userInfo:@{NSLocalizedDescriptionKey:message}];
    }

    // Coalesce any preceding waitForEvent: calls directly onto the first CB (or a tiny CB if empty),
    // eliminating an extra empty kernel submission on every frame.
    id<MTLCommandBuffer> first = single ?: (ucbs.empty() ? nil : ucbs.front());
    if (first) {
        if (__builtin_expect(_hasPendingWaits.load(std::memory_order_acquire), 0)) {
            [self _drainPendingWaitsIntoCB:first];
        }
    } else if (_hasPendingWaits.load(std::memory_order_acquire) || fbDispatch) {
        // Empty commits with feedback must retire in queue order too.
        first = single = [_underlyingQueue commandBuffer];
        if (first) ((NMV2CommandBuffer *)first)->_mtl4InternalEventOnly = YES;
        [self _drainPendingWaitsIntoCB:first];
    }

    if (fbDispatch && [fbDispatch respondsToSelector:sExecSel]) {
        const CFTimeInterval startT = (CFTimeInterval)nm_v2_mtl4_now_ns() * 1e-9;
        if (first) {
            id<MTLCommandBuffer> last = single ?: ucbs.back();
            if (single && !_hasCustomFeedbackQueue && !submissionError) {
                // A single native completion already runs on the ordered drainer.
                // Snapshot error and host timings under one lock; call out unlocked.
                [single addCompletedHandler:^(id<MTLCommandBuffer> done) {
                    __unsafe_unretained NMV2CommandBuffer *raw = (NMV2CommandBuffer *)done;
                    auto fb = [NMV2MTL4CommitFeedback new];
                    NMV2_LOCK(raw) {
                        fb->_error = raw->_error;
                        fb->_gpuStartTime = raw->_gpuStartTime > 0 ? raw->_gpuStartTime : startT;
                        fb->_gpuEndTime = MAX(fb->_gpuStartTime, raw->_gpuEndTime);
                    }
                    ((void (*)(id, SEL, id))objc_msgSend)(fbDispatch, sExecSel, fb);
                }];
            } else {
            // Completion is ordered on this queue. Keep earlier buffers only
            // for batch feedback. Never capture last in its own handler.
            NSMutableArray<id<MTLCommandBuffer>> *prior = nil;
            if (ucbs.size() > 1) {
                prior = [NSMutableArray arrayWithCapacity:ucbs.size() - 1];
                for (size_t i = 0; i + 1 < ucbs.size(); ++i) [prior addObject:ucbs[i]];
            }
            dispatch_queue_t fbq = _hasCustomFeedbackQueue ? _feedbackQueue : nil;
            [last addCompletedHandler:^(id<MTLCommandBuffer> cb) {
                NMV2MTL4CommitFeedback *fb = [[NMV2MTL4CommitFeedback alloc] init];
                fb->_error = submissionError;
                for (id<MTLCommandBuffer> earlier in prior) {
                    if (fb->_error) break;
                    fb->_error = earlier.error;
                }
                if (!fb->_error) fb->_error = cb.error;
                // The callback may sit on a busy queue after retirement. Use the
                // underlying host submission/retirement estimates, not dispatch time.
                id<MTLCommandBuffer> firstBuffer = prior.firstObject ?: cb;
                const CFTimeInterval begin = firstBuffer.GPUStartTime;
                const CFTimeInterval end = cb.GPUEndTime;
                fb->_gpuStartTime = begin > 0.0 ? begin : startT;
                fb->_gpuEndTime = MAX(fb->_gpuStartTime, end);
                if (fbq) {
                    dispatch_async(fbq, ^{
                        ((void (*)(id, SEL, id))objc_msgSend)(fbDispatch, sExecSel, fb);
                    });
                } else {
                    ((void (*)(id, SEL, id))objc_msgSend)(fbDispatch, sExecSel, fb);
                }
            }];
            }
        } else {
            dispatch_queue_t fbq = _feedbackQueue;
            NMV2MTL4CommitFeedback *fb = [[NMV2MTL4CommitFeedback alloc] init];
            fb->_error = submissionError ?: [NSError errorWithDomain:MTL4CommandQueueErrorDomain
                code:MTL4CommandQueueErrorOutOfMemory userInfo:nil];
            fb->_gpuStartTime = startT;
            fb->_gpuEndTime = (CFTimeInterval)nm_v2_mtl4_now_ns() * 1e-9;
            dispatch_async(fbq, ^{
                ((void (*)(id, SEL, id))objc_msgSend)(fbDispatch, sExecSel, fb);
            });
        }
    }

    // Merge wait -> single render -> signal. Preserve GPU completion,
    // skip the second submit only when the drawable really is the last color target.
    id<MTLDrawable> acquired = nil;
    uint64_t epoch = 0;
    if (_mergeHandoff && _hasAcquired.load(std::memory_order_acquire)) {
        os_unfair_lock_lock(&_lock);
        epoch = ++_handoffEpoch;
        _preparedCB = nil;
        if (count == 1 && accepted == 1 && _acquiredDrawables.count == 1)
            acquired = _acquiredDrawables.anyObject;
        os_unfair_lock_unlock(&_lock);
        if (acquired && [acquired respondsToSelector:@selector(texture)]) {
            id tex = ((id (*)(id, SEL))objc_msgSend)(acquired, @selector(texture));
            auto recording = (NMV2MTL4CommandBuffer *)commandBuffers[0];
            if (tex && recording->_lastStage == MTLStageFragment && tex == recording->_reusedRpd.colorAttachments[0].texture && [tex isKindOfClass:[NMV2Texture class]] &&
                ((NMV2Texture *)tex)->_hasIosurfaceBacking && !((NMV2Texture *)tex)->_gpuRotMode) {
                auto *render = (NMV2CommandBuffer *)single;
                [render _enqueuePresentDrawable:acquired mode:kNMV2PrepareDrawableOnly param:0];
                render->_mtl4AsyncPrepare = [acquired respondsToSelector:@selector(nmv2BeginPresentationDependency)];
            } else acquired = nil;
        } else acquired = nil;
    }
    if (single) [single commit];
    if (acquired) {
        os_unfair_lock_lock(&_lock);
        if (_handoffEpoch == epoch) {
            _preparedDrawable = acquired;
            _preparedCB = (NMV2CommandBuffer *)single;
        }
        os_unfair_lock_unlock(&_lock);
    }
    for (id<MTLCommandBuffer> cb : ucbs) [cb commit];
}

- (void)commit:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers count:(NSUInteger)count {
    [self _commitBuffers:commandBuffers count:count options:nil];
}

- (void)commit:(const id<MTL4CommandBuffer> _Nonnull[_Nonnull])commandBuffers
         count:(NSUInteger)count
       options:(MTL4CommitOptions *)options {
    [self _commitBuffers:commandBuffers count:count options:options];
}

- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    std::unique_lock submit(_submitLock);
    if (!event) return;
    if (_mergeHandoff && _hasAcquired.load(std::memory_order_acquire)) {
        os_unfair_lock_lock(&_lock); ++_handoffEpoch; _preparedCB = nil; os_unfair_lock_unlock(&_lock);
    }
    id<MTLCommandBuffer> cb = [_underlyingQueue commandBuffer];
    if (!cb) { nm_v2_oslog_err("MTL4 signal allocation failed"); return; }
    ((NMV2CommandBuffer *)cb)->_mtl4InternalEventOnly = YES;
    [self _drainPendingWaitsIntoCB:cb];
    [cb encodeSignalEvent:event value:value];
    [cb commit];
}

- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    std::unique_lock submit(_submitLock);
    if (!event) return;
    os_unfair_lock_lock(&_lock);
    ++_handoffEpoch; _preparedCB = nil;
    // Only collapse identical adjacent dependencies before the next drain.
    // No completed-value shortcut: the GPU still needs its acquire operation.
    if (!_pendingWaits.empty() && _pendingWaits.back().event == event &&
        _pendingWaits.back().value == value) {
        os_unfair_lock_unlock(&_lock);
        return;
    }
    _pendingWaits.push_back(NMV2MTL4PendingWait{event, value});
    _hasPendingWaits.store(true, std::memory_order_release);
    os_unfair_lock_unlock(&_lock);
}

- (id<MTLDrawable>)nmv2ManagedDrawable:(id<MTLDrawable>)target {
    if (![target respondsToSelector:@selector(texture)]) return nil;
    id tex = ((id (*)(id, SEL))objc_msgSend)(target, @selector(texture));
    auto st = nm_v2_state(_device);
    if (![tex isKindOfClass:[NMV2Texture class]] || [tex device] != _device || !st || !st->_presentQueue)
        return nil;
    auto wrapper = [NM4ManagedDrawable new];
    wrapper->_target = target;
    wrapper->_texture = tex;
    wrapper->_presentQueue = st->_presentQueue;
    wrapper->_ready = dispatch_group_create();
    return wrapper;
}

- (void)waitForDrawable:(id<MTLDrawable>)drawable {
    std::unique_lock submit(_submitLock);
    if (!drawable) return;
    // A CAMetalLayer drawable has already been acquired by nextDrawable.
    // Keep each viewport separate. Abandoned draws must not pin a layer.
    os_unfair_lock_lock(&_lock);
    if (!_acquiredDrawables) {
        _acquiredDrawables = [NSHashTable hashTableWithOptions:
            NSPointerFunctionsWeakMemory | NSPointerFunctionsObjectPointerPersonality];
    }
    ++_handoffEpoch; _preparedCB = nil;
    [_acquiredDrawables addObject:drawable];
    _hasAcquired.store(true, std::memory_order_release);
    os_unfair_lock_unlock(&_lock);
}

- (void)signalDrawable:(id<MTLDrawable>)drawable {
    std::unique_lock submit(_submitLock);
    if (!drawable) return;
    os_unfair_lock_lock(&_lock);
    BOOL acquired = [_acquiredDrawables containsObject:drawable];
    NMV2CommandBuffer *prepared = (_mergeHandoff && _preparedDrawable == drawable) ? _preparedCB : nil;
    ++_handoffEpoch; _preparedCB = nil;
    [_acquiredDrawables removeObject:drawable];
    _hasAcquired.store(_acquiredDrawables.count != 0, std::memory_order_release);
    os_unfair_lock_unlock(&_lock);
    if (!acquired) return;
    NM4DrawableTicket ticket = nil;
    if ([drawable respondsToSelector:@selector(nmv2BeginPresentationDependency)])
        ticket = [(id<NM4DeferredDrawable>)drawable nmv2BeginPresentationDependency];

    NMV2CommandBuffer *cb = prepared ?: (NMV2CommandBuffer *)[_underlyingQueue commandBuffer];
    if (!cb) {
        NSError *failure = nm_make_error(NM_V2_ERR_BACKEND, @"Cannot allocate drawable handoff");
        nm_v2_oslog_err("%s", failure.description.UTF8String);
        if (ticket) ticket(failure);
        return;
    }
    if (!prepared) {
        [self _drainPendingWaitsIntoCB:cb];
        [cb _enqueuePresentDrawable:drawable mode:kNMV2PrepareDrawableOnly param:0];
        cb->_mtl4AsyncPrepare = ticket != nil;
    }
    if (ticket) {
        // The native drainer supports registration after a combined CB retires.
        // Do not capture cb in its own completion block.
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.error) nm_v2_oslog_err("MTL4 drawable failed: %s", done.error.description.UTF8String);
            ticket(done.error);
            (void)drawable; // Pin the external presenter through notification.
        }];
    }
    if (!prepared) [cb commit];
    submit.unlock();
    if (!ticket) {
        // Opaque presenters can immediately scan out on a different A740 ring.
        // A callback alone cannot order a third-party present without fence import.
        [cb waitUntilCompleted];
        if (cb.error) nm_v2_oslog_err("MTL4 drawable failed: %s", cb.error.description.UTF8String);
    }
}

- (void)addResidencySet:(id<MTLResidencySet>)residencySet {
    if (!residencySet) return;
    // The underlying queue owns the locked identity set and snapshots it
    // for submission. Mirroring it under another lock can reorder add/remove.
    if (_nativeResidency || [_underlyingQueue respondsToSelector:@selector(addResidencySet:)]) {
        [_underlyingQueue addResidencySet:residencySet];
    }
}

- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0u; i < count; ++i) [self addResidencySet:residencySets[i]];
}

- (void)removeResidencySet:(id<MTLResidencySet>)residencySet {
    if (!residencySet) return;
    if (_nativeResidency || [_underlyingQueue respondsToSelector:@selector(removeResidencySet:)]) {
        [_underlyingQueue removeResidencySet:residencySet];
    }
}

- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[_Nonnull])residencySets count:(NSUInteger)count {
    if (!residencySets || count == 0u) return;
    for (NSUInteger i = 0u; i < count; ++i) [self removeResidencySet:residencySets[i]];
}

static bool nm_sparse_region(id<MTLTexture> tex, MTLRegion r) {
    NSUInteger cols = tex.width / 256;
    auto page=((NMV2Buffer *)tex.buffer)->_placementBytes;
    if (!cols || !page) return false;
    NSUInteger rows = tex.buffer.length / page / cols;
    return !r.origin.z && r.size.depth == 1 && r.size.width && r.size.height &&
           r.origin.x < cols && r.size.width <= cols-r.origin.x &&
           r.origin.y < rows && r.size.height <= rows-r.origin.y;
}

- (void)updateTextureMappings:(id<MTLTexture>)texture
                         heap:(nullable id<MTLHeap>)heap
                   operations:(const MTL4UpdateSparseTextureMappingOperation *)operations
                        count:(NSUInteger)count {
    if (!count || !operations || ![texture isKindOfClass:NMV2Texture.class] || !texture.isSparse ||
        !((NMV2Texture *)texture)->_desc.placementSparsePageSize) return;
    std::vector<MTL4UpdateSparseBufferMappingOperation> batch;
    for (NSUInteger i = 0; i < count; ++i) {
        const auto &op = operations[i];
        auto r = op.textureRegion;
        if (op.textureLevel || op.textureSlice || !nm_sparse_region(texture,r)) return;
        for (NSUInteger y=0; y<r.size.height; ++y) {
            NSUInteger first = (r.origin.y+y)*(texture.width/256)+r.origin.x;
            NSUInteger offset = op.mode == MTLSparseTextureMappingModeMap ? op.heapOffset : 0;
            if (offset > NSUIntegerMax-y*r.size.width) return;
            batch.push_back({op.mode,{first,r.size.width},offset+y*r.size.width});
        }
    }
    [self updateBufferMappings:texture.buffer heap:heap operations:batch.data() count:batch.size()];
}

- (void)copyTextureMappingsFromTexture:(id<MTLTexture>)sourceTexture
                             toTexture:(id<MTLTexture>)destinationTexture
                            operations:(const MTL4CopySparseTextureMappingOperation *)operations
                                 count:(NSUInteger)count {
    if (!count || !operations || ![sourceTexture isKindOfClass:NMV2Texture.class] ||
        ![destinationTexture isKindOfClass:NMV2Texture.class] ||
        !((NMV2Texture *)sourceTexture)->_desc.placementSparsePageSize ||
        !((NMV2Texture *)destinationTexture)->_desc.placementSparsePageSize) return;
    std::vector<MTL4CopySparseBufferMappingOperation> batch;
    for (NSUInteger i = 0; i < count; ++i) {
        const auto &op = operations[i];
        auto r = op.sourceRegion;
        MTLRegion to = {op.destinationOrigin,r.size};
        if (op.sourceLevel || op.sourceSlice || op.destinationLevel || op.destinationSlice ||
            sourceTexture.pixelFormat != destinationTexture.pixelFormat ||
            !nm_sparse_region(sourceTexture,r) || !nm_sparse_region(destinationTexture,to)) return;
        for (NSUInteger y=0; y<r.size.height; ++y) {
            NSUInteger src = (r.origin.y+y)*(sourceTexture.width/256)+r.origin.x;
            NSUInteger dst = (to.origin.y+y)*(destinationTexture.width/256)+to.origin.x;
            batch.push_back({{src,r.size.width},dst});
        }
    }
    [self copyBufferMappingsFromBuffer:sourceTexture.buffer toBuffer:destinationTexture.buffer
                            operations:batch.data() count:batch.size()];
}

// Synchronous experimental path. Serialize the barrier with submissions;
// the backend also refuses to edit mappings with unretired GPU work.
- (BOOL)_placementBarrier {
    id<MTLCommandBuffer> cb = [_underlyingQueue commandBuffer];
    if (!cb) return NO;
    [self _drainPendingWaitsIntoCB:cb];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}

- (void)_applyPlacement:(NMV2Buffer *)b source:(const NmV2ResourceInfo *)source
                  batch:(const std::vector<std::array<uint64_t,4>> &)batch {
    auto *dev = b->_backendBox->_dev;
    auto *map = b->_placementMap;
    auto *flags = nm_sparse_flags(b);
    int rc = nm_v2_placement_update(dev, &b->_res, source,
        reinterpret_cast<const uint64_t (*)[4]>(batch.data()), batch.size(), flags, b->_length / 16384);
    // A different queue can still have work after our local barrier.
    // TIMEOUT is returned before any mutation. Wait without holding the
    // backend mutex and let the backend recheck idleness on the one retry.
    if (rc == NM_V2_ERR_TIMEOUT) {
        uint64_t fence=0;
        if (nm_v2_device_fence_state(dev,&fence,nullptr)==NM_V2_OK && fence &&
            nm_v2_wait_fence(dev,fence,nm_v2_fence_wait_timeout_ns())==NM_V2_OK)
            rc=nm_v2_placement_update(dev,&b->_res,source,
                reinterpret_cast<const uint64_t (*)[4]>(batch.data()),batch.size(),flags,b->_length/16384);
    }
    if (rc) { nm_v2_oslog_err("placement transaction failed rc=%d", rc); return; }
    auto &r = map->_res;
    nm_v2_resource_mark_cpu_written(dev, r.token_id, r.token_generation, r.token_kind, r.token_flags);

}

- (void)updateBufferMappings:(id<MTLBuffer>)buffer
                        heap:(nullable id<MTLHeap>)heap
                  operations:(const MTL4UpdateSparseBufferMappingOperation *)operations
                       count:(NSUInteger)count {
    if (!count) return;
    NMV2Buffer *b = (NMV2Buffer *)buffer;
    NMV2Heap *h = (NMV2Heap *)heap;
    if (!operations || ![b isKindOfClass:NMV2Buffer.class] || b.device != _device || !b->_placementBytes ||
        (h && (![h isKindOfClass:NMV2Heap.class] || h.device != _device || h->_placementBytes < b->_placementBytes))) {
        nm_v2_oslog_err("invalid placement buffer or heap"); return;
    }
    std::unique_lock submit(_submitLock);
    if (![self _placementBarrier]) { nm_v2_oslog_err("placement barrier failed"); return; }
    std::vector<std::array<uint64_t,4>> batch;
    for (NSUInteger i = 0; i < count; ++i) {
        const auto &op = operations[i];
        bool map = op.mode == MTLSparseTextureMappingModeMap;
        if ((map && !h) || (!map && op.mode != MTLSparseTextureMappingModeUnmap)) return;
        batch.push_back({op.bufferRange.location, op.bufferRange.length, map ? op.heapOffset : 0, map ? 1u : 0u});
    }
    [self _applyPlacement:b source:(h ? &h->_res : nullptr) batch:batch];
}

- (void)copyBufferMappingsFromBuffer:(id<MTLBuffer>)sourceBuffer
                            toBuffer:(id<MTLBuffer>)destinationBuffer
                          operations:(const MTL4CopySparseBufferMappingOperation *)operations
                               count:(NSUInteger)count {
    if (!count) return;
    NMV2Buffer *a = (NMV2Buffer *)sourceBuffer, *b = (NMV2Buffer *)destinationBuffer;
    if (!operations || ![a isKindOfClass:NMV2Buffer.class] || ![b isKindOfClass:NMV2Buffer.class] ||
        a.device != _device || b.device != _device || !a->_placementBytes || a->_placementBytes != b->_placementBytes) {
        nm_v2_oslog_err("incompatible placement buffers"); return;
    }
    std::unique_lock submit(_submitLock);
    if (![self _placementBarrier]) { nm_v2_oslog_err("placement barrier failed"); return; }
    std::vector<std::array<uint64_t,4>> batch;
    for (NSUInteger i = 0; i < count; ++i) {
        const auto &op = operations[i];
        batch.push_back({op.destinationOffset, op.sourceRange.length, op.sourceRange.location, 1});
    }
    [self _applyPlacement:b source:&a->_res batch:batch];
}
@end

// ---------------------------------------------------------------------------
// NMV2MTL4BinaryFunction
// ---------------------------------------------------------------------------

@interface NMV2MTL4BinaryFunction : NMV2Object <MTL4BinaryFunction> {
@public
    __strong id<MTLDevice> _device;
    NSString *_name;
    __strong id<MTLFunction> _function;
    MTLFunctionType _functionType;
    MTL4BinaryFunctionOptions _options;
    NSDictionary *_entry;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device
                          name:(nullable NSString *)name
                      function:(id<MTLFunction>)function
                       options:(MTL4BinaryFunctionOptions)options;
@end

@implementation NMV2MTL4BinaryFunction
- (instancetype)initWithDevice:(id<MTLDevice>)device
                          name:(nullable NSString *)name
                      function:(id<MTLFunction>)function
                       options:(MTL4BinaryFunctionOptions)options {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _function = function;
    _functionType = function ? function.functionType : MTLFunctionTypeKernel;
    _name = [(name.length > 0 ? name : function.name) copy];
    _options = options;
    return self;
}
- (nullable NSString *)name { return _name; }
- (MTLFunctionType)functionType { return _functionType; }
@end

// ---------------------------------------------------------------------------
// NMV2MTL4Compiler
// ---------------------------------------------------------------------------

static id<MTLFunction> nm_v2_mtl4_resolve_function(MTL4FunctionDescriptor *fd, NSError **error,
                                                       unsigned depth = 0) {
    if (depth > 16) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Nested function descriptor limit exceeded");
        return nil;
    }
    if ([fd isKindOfClass:MTL4StitchedFunctionDescriptor.class]) {
        auto stitched = (MTL4StitchedFunctionDescriptor *)fd;
        auto graph = stitched.functionGraph;
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid stitched graph, output or callee");
        if (![graph isKindOfClass:MTLFunctionStitchingGraph.class] || !graph.outputNode ||
            ![graph.nodes containsObject:graph.outputNode] || !stitched.functionDescriptors.count) return nil;
        for (id attribute in graph.attributes) {
            if (![attribute isKindOfClass:MTLFunctionStitchingAttributeAlwaysInline.class]) {
                if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Unsupported stitch graph attribute");
                return nil;
            }
        }
        NSMutableArray<NMV2Function *> *functions = [NSMutableArray new];
        NSMutableSet *names = [NSMutableSet new];
        for (MTL4FunctionDescriptor *child in stitched.functionDescriptors) {
            NSError *failure = nil;
            auto fn = (NMV2Function *)nm_v2_mtl4_resolve_function(child, &failure, depth + 1);
            if (![fn isKindOfClass:NMV2Function.class] || fn.functionType != MTLFunctionTypeVisible ||
                (functions.count && functions.firstObject.device != fn.device) ||
                [names containsObject:fn.name]) {
                if (failure && error) *error = failure;
                return nil;
            }
            [names addObject:fn.name];
            [functions addObject:fn];
        }
        for (MTLFunctionStitchingFunctionNode *node in graph.nodes) {
            if (![node isKindOfClass:MTLFunctionStitchingFunctionNode.class] ||
                ![names containsObject:node.name] || node.controlDependencies.count) {
                if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Unsupported stitch node, dependency or missing symbol");
                return nil;
            }
            for (id arg in node.arguments) {
                if ([arg isKindOfClass:MTLFunctionStitchingInputNode.class] &&
                    [(MTLFunctionStitchingInputNode *)arg argumentIndex] <= UINT32_MAX) continue;
                if ([graph.nodes containsObject:arg]) continue;
                if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Unsupported stitch argument node");
                return nil;
            }
        }
        // Use the same deterministic AIR DAG as newLibraryWithStitchedDescriptor:.
        NMV2Function *result = [NMV2Function new];
        result->_stitchData = nm_v2_flatten_stitch_graph(graph, functions, result->_bitCodeHash, error);
        if (!result->_stitchData) return nil;
        result->_isStitched = YES;
        result->_device = functions.firstObject.device;
        result->_name = [graph.functionName copy];
        result->_functionType = MTLFunctionTypeVisible;
        if (error) *error = nil;
        return result;
    }
    if (!fd) return nil;
    if ([fd isKindOfClass:[MTL4SpecializedFunctionDescriptor class]]) {
        MTL4SpecializedFunctionDescriptor *sfd = (MTL4SpecializedFunctionDescriptor *)fd;
        MTL4FunctionDescriptor *inner = sfd.functionDescriptor;
        if ([inner isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
            MTL4LibraryFunctionDescriptor *lfd = (MTL4LibraryFunctionDescriptor *)inner;
            if (!lfd.library || !lfd.name) return nil;
            if (sfd.constantValues) {
                return [lfd.library newFunctionWithName:lfd.name
                                         constantValues:sfd.constantValues
                                                  error:error];
            }
            return [lfd.library newFunctionWithName:lfd.name];
        }
        return nm_v2_mtl4_resolve_function(inner, error, depth + 1);
    }
    if ([fd isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
        MTL4LibraryFunctionDescriptor *lfd = (MTL4LibraryFunctionDescriptor *)fd;
        if (!lfd.library || !lfd.name) return nil;
        return [lfd.library newFunctionWithName:lfd.name];
    }
    return nil;
}

#include "NativeMetalArchive.inc"
static NSString *nm_classic_version(id<MTLDevice> dev) { return nm_archive_version(dev); }
static NSDictionary *nm_classic_read(id<MTLDevice> dev, NSURL *url, NSError **err) {
    auto archive=[[NMV2MTL4Archive alloc] initWithDevice:dev url:url error:err];
    return archive ? archive->_data : nil;
}

@interface NMV2MTL4CompilerTask : NMV2Object <MTL4CompilerTask> {
@public
    __strong id<MTL4Compiler> _compiler;
    std::atomic<MTL4CompilerTaskStatus> _status;
    dispatch_group_t _group;
}
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler
                           queue:(dispatch_queue_t)queue
                            work:(void (^)(void))work;
@end

@implementation NMV2MTL4CompilerTask
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler
                           queue:(dispatch_queue_t)queue
                            work:(void (^)(void))work {
    self = [super init];
    if (!self) return nil;
    _compiler = compiler;
    _status.store(MTL4CompilerTaskStatusScheduled, std::memory_order_release);
    _group = dispatch_group_create();
    dispatch_group_enter(_group);
    dispatch_async(queue, ^{
        self->_status.store(MTL4CompilerTaskStatusCompiling, std::memory_order_release);
        if (work) work();
        self->_status.store(MTL4CompilerTaskStatusFinished, std::memory_order_release);
        dispatch_group_leave(self->_group);
    });
    return self;
}
- (id<MTL4Compiler>)compiler { return _compiler; }
- (MTL4CompilerTaskStatus)status { return _status.load(std::memory_order_acquire); }
- (void)waitUntilCompleted {
    dispatch_group_wait(_group, DISPATCH_TIME_FOREVER);
}
@end

@interface NMV2MTL4Compiler : NMV2Object <MTL4Compiler> {
@public
    __strong id<MTLDevice> _device;
    NSString *_label;
    __strong id<MTL4PipelineDataSetSerializer> _serializer;
    dispatch_queue_t _compileQueue;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(nullable MTL4CompilerDescriptor *)descriptor;
@end

static bool nm_validate_stage_link(MTL4PipelineStageDynamicLinkingDescriptor *stage,
                                   id<MTLDevice> device, NSError **error) {
    for (NMV2MTL4BinaryFunction *binary in stage.binaryLinkedFunctions) {
        if (![binary isKindOfClass:NMV2MTL4BinaryFunction.class] || binary->_device != device ||
            ![binary->_function isKindOfClass:NMV2Function.class]) {
            if (error) *error = nm_v2_archive_unavailable(@"Foreign or incompatible Metal 4 binary linked function");
            return false;
        }
    }
    for (id library in stage.preloadedLibraries) {
        if (![library isKindOfClass:[NMV2DynamicLibrary class]] ||
            [(NMV2DynamicLibrary *)library device] != device ||
            ((NMV2DynamicLibrary *)library)->_library.device != device) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Incompatible preloaded library");
            return false;
        }
    }
    return true;
}

static MTLLinkedFunctions *nm_stage_functions(MTL4PipelineStageDynamicLinkingDescriptor *stage) {
    if (!stage.binaryLinkedFunctions.count) return nil;
    NSMutableArray *functions = [NSMutableArray new];
    for (NMV2MTL4BinaryFunction *binary in stage.binaryLinkedFunctions)
        [functions addObject:binary->_function];
    auto linked = [MTLLinkedFunctions new];
    linked.binaryFunctions = functions;
    return linked;
}

// The AIR backend already consumes all four MTLLinkedFunctions lists.
static bool nm4_static_link(MTL4StaticLinkingDescriptor *desc, id<MTLDevice> device,
                            MTLLinkedFunctions *__strong &linked, NSError **error) {
    if (!desc.functionDescriptors.count && !desc.privateFunctionDescriptors.count && !desc.groups.count)
        return true;
    auto resolve = [&](NSArray *items) -> NSArray * {
        NSMutableArray *out = [NSMutableArray new];
        for (MTL4FunctionDescriptor *item in items) {
            auto fn = nm_v2_mtl4_resolve_function(item, error);
            if (![fn isKindOfClass:NMV2Function.class] || fn.device != device ||
                (fn.functionType != MTLFunctionTypeVisible && fn.functionType != MTLFunctionTypeIntersection)) {
                if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid static link function");
                return nil;
            }
            [out addObject:fn];
        }
        return out;
    };
    auto functions = resolve(desc.functionDescriptors);
    if (!functions) return false;
    auto hidden = resolve(desc.privateFunctionDescriptors);
    if (!hidden) return false;
    NSMutableDictionary *groups = [NSMutableDictionary new];
    for (NSString *key in desc.groups) {
        auto group = resolve(desc.groups[key]);
        if (!group) return false;
        groups[key] = group;
    }
    if (!linked) linked = [MTLLinkedFunctions new];
    linked.functions = functions;
    linked.privateFunctions = hidden;
    linked.groups = groups;
    return true;
}

static char nm4LinkRecipeKey;
struct NM4PrivateStateScope {
    bool previous = nm4PrivateState;
    explicit NM4PrivateStateScope(bool linkable) { nm4PrivateState = linkable; }
    ~NM4PrivateStateScope() { nm4PrivateState = previous; }
};

static id<MTLFunctionHandle> nm4_handle(id state, id value, MTLRenderStages stage) {
    if (![value isKindOfClass:NMV2MTL4BinaryFunction.class]) return nil;
    auto binary = (NMV2MTL4BinaryFunction *)value;
    auto fn = (NMV2Function *)binary->_function;
    if (![fn isKindOfClass:NMV2Function.class]) return nil;
    auto cs = (NMV2ComputePipelineState *)state;
    auto rs = (NMV2RenderPipelineState *)state;
    if (binary->_device != (stage ? rs->_device : cs->_device)) return nil;
    NSArray *list = !stage ? cs->_linkedFunctions :
        (stage == MTLRenderStageVertex ? rs->_vertexLinkedFunctions : rs->_fragmentLinkedFunctions);
    for (NMV2Function *item in list) {
        if (item == fn || ([item.name isEqual:fn.name] && [item->_metallibData isEqual:fn->_metallibData])) {
            return stage ? [rs functionHandleWithFunction:item stage:stage] : [cs functionHandleWithFunction:item];
        }
    }
    return nil;
}

// Legacy visible functions can extend PSOs carrying a Metal 4 link recipe.
// Keep device and stage checks in the same path as binary handles.
static id nm4_extend_visible(id state, id request, NSError **error) {
    id<MTLDevice> device = [state device];
    auto wrap = [&](NSArray *list) -> NSArray * {
        NSMutableArray *out = [NSMutableArray new];
        for (id<MTLFunction> fn in list) {
            if (![fn isKindOfClass:NMV2Function.class] || fn.device != device ||
                fn.functionType != MTLFunctionTypeVisible) return nil;
            [out addObject:[[NMV2MTL4BinaryFunction alloc] initWithDevice:device name:fn.name
                function:fn options:MTL4BinaryFunctionOptionPipelineIndependent]];
        }
        return out;
    };
    if ([state isKindOfClass:NMV2ComputePipelineState.class] && [request isKindOfClass:NSArray.class]) {
        NSArray *items = wrap(request);
        if (items.count) return nm4_extend(state, items, error);
    } else if ([state isKindOfClass:NMV2RenderPipelineState.class] &&
               [request isKindOfClass:MTLRenderPipelineFunctionsDescriptor.class]) {
        MTLRenderPipelineFunctionsDescriptor *desc = request;
        auto vs = wrap(desc.vertexAdditionalBinaryFunctions);
        auto fs = wrap(desc.fragmentAdditionalBinaryFunctions);
        if (vs && fs && (vs.count || fs.count) && !desc.tileAdditionalBinaryFunctions.count) {
            auto extra = [MTL4RenderPipelineBinaryFunctionsDescriptor new];
            extra.vertexAdditionalBinaryFunctions = vs;
            extra.fragmentAdditionalBinaryFunctions = fs;
            return nm4_extend(state, extra, error);
        }
    }
    if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Expected compatible visible functions");
    return nil;
}

static id nm4_extend(id state, id request, NSError **error) {
    NSArray *recipe = objc_getAssociatedObject(state, &nm4LinkRecipeKey);
    auto unsupported = [&]() -> id {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Pipeline or stage not enabled for binary linking");
        return nil;
    };
    if (!recipe || !request) return unsupported();
    id<MTLDevice> device = [state device];
    auto compiler = [device newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:error];
    if (!compiler) return nil;
    auto append = [](MTL4PipelineStageDynamicLinkingDescriptor *stage, NSArray *items) {
        if (items.count) stage.binaryLinkedFunctions = [(stage.binaryLinkedFunctions ?: @[]) arrayByAddingObjectsFromArray:items];
    };
    if ([recipe[0] isKindOfClass:MTL4ComputePipelineDescriptor.class]) {
        if (![request isKindOfClass:NSArray.class]) return unsupported();
        MTL4PipelineStageDynamicLinkingDescriptor *link = [recipe[1] copy];
        append(link, request);
        return [compiler newComputePipelineStateWithDescriptor:recipe[0] dynamicLinkingDescriptor:link
                                          compilerTaskOptions:nil error:error];
    }
    if (![request isKindOfClass:MTL4RenderPipelineBinaryFunctionsDescriptor.class]) return unsupported();
    auto extra = (MTL4RenderPipelineBinaryFunctionsDescriptor *)request;
    MTL4RenderPipelineDescriptor *desc = recipe[0];
    if (extra.tileAdditionalBinaryFunctions.count || extra.meshAdditionalBinaryFunctions.count ||
        extra.objectAdditionalBinaryFunctions.count ||
        (extra.vertexAdditionalBinaryFunctions.count && !desc.supportVertexBinaryLinking) ||
        (extra.fragmentAdditionalBinaryFunctions.count && (!desc.supportFragmentBinaryLinking || !desc.fragmentFunctionDescriptor)))
        return unsupported();
    MTL4RenderPipelineDynamicLinkingDescriptor *link = [recipe[1] copy];
    append(link.vertexLinkingDescriptor, extra.vertexAdditionalBinaryFunctions);
    append(link.fragmentLinkingDescriptor, extra.fragmentAdditionalBinaryFunctions);
    return [compiler newRenderPipelineStateWithDescriptor:desc dynamicLinkingDescriptor:link
                                     compilerTaskOptions:nil error:error];
}

static bool nm4_pipeline_options(MTL4PipelineDescriptor *desc, NSError **error) {
    // Binding reflection is derived directly from AIR by the pipeline state.
    if (desc.options.shaderValidation == MTLShaderValidationEnabled ||
        (desc.options.shaderReflection & ~(MTL4ShaderReflectionBindingInfo | MTL4ShaderReflectionBufferTypeInfo))) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED,
            @"Shader instrumentation or extended reflection unavailable");
        return false;
    }
    return true;
}

static NSDictionary *nm_stage_script(MTL4PipelineStageDynamicLinkingDescriptor *stage) {
    NSMutableArray *names = [NSMutableArray new], *libraries = [NSMutableArray new];
    for (NMV2MTL4BinaryFunction *fn in stage.binaryLinkedFunctions)
        [names addObject:fn->_entry[@"descriptor"]];
    for (NMV2DynamicLibrary *library in stage.preloadedLibraries)
        [libraries addObject:@{@"installName":library.installName ?: @"",
                               @"sha256":nm_archive_digest(library->_library->_metallibData)}];
    return @{@"binaryLinkedFunctions":names, @"preloadedLibraries":libraries, @"maxCallStackDepth":@(stage.maxCallStackDepth)};
}

@interface NM4RenderTemplate : NSObject {
@public
    BOOL inheritMap;
    MTLRenderPipelineDescriptor *baseline;
    uint16_t fields[8];
    NSCache<NSData *, id<MTLRenderPipelineState>> *variants;
}
@end
@implementation NM4RenderTemplate
@end

// SDK specialization changes only fields explicitly left unspecialized.
// The bit positions also define the per-template key order.
#define NM4_ATTACHMENT_FIELDS(X) \
    X(0, pixelFormat, MTLPixelFormatUnspecialized, MTLPixelFormatBGRA8Unorm) \
    X(1, blendingState, MTL4BlendStateUnspecialized, MTL4BlendStateDisabled) \
    X(2, sourceRGBBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorOne) \
    X(3, destinationRGBBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorZero) \
    X(4, sourceAlphaBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorOne) \
    X(5, destinationAlphaBlendFactor, MTLBlendFactorUnspecialized, MTLBlendFactorZero) \
    X(6, rgbBlendOperation, MTLBlendOperationUnspecialized, MTLBlendOperationAdd) \
    X(7, alphaBlendOperation, MTLBlendOperationUnspecialized, MTLBlendOperationAdd) \
    X(8, writeMask, MTLColorWriteMaskUnspecialized, MTLColorWriteMaskAll)

#if NM_V2_HAS_AIR_COMPILER
static id<MTLRenderPipelineState> nm_build_mesh(id<MTLDevice> _device, MTL4MeshRenderPipelineDescriptor *m,
    id<MTLFunction> mesh, id<MTLFunction> obj, id<MTLFunction> fs, NSError **error) {
        NmMeshLayout layout{};
        auto fn=(NMV2Function *)mesh;
        if (nm_air_mesh_layout((const uint8_t *)fn->_metallibData.bytes,fn->_metallibData.length,
                               fn.name.UTF8String,&layout)!=NM_AIR_OK) {
            if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Unsupported mesh output layout");
            return nil;
        }
        auto p=[[NMV2MeshPipeline alloc] init];
        p->_device=_device;
        p->_meshKernel=[_device newComputePipelineStateWithFunction:mesh error:error];
        if (!p->_meshKernel) return nil;
        if (obj) {
            p->_objectKernel=[_device newComputePipelineStateWithFunction:obj error:error];
            if (!p->_objectKernel) return nil;
        }
        p->_objectSize=m.requiredThreadsPerObjectThreadgroup;
        p->_meshSize=m.requiredThreadsPerMeshThreadgroup;
        p->_objectLimit=p->_objectKernel.maxTotalThreadsPerThreadgroup;
        p->_meshLimit=p->_meshKernel.maxTotalThreadsPerThreadgroup;
        if (m.maxTotalThreadsPerObjectThreadgroup)
            p->_objectLimit=std::min(p->_objectLimit,m.maxTotalThreadsPerObjectThreadgroup);
        if (m.maxTotalThreadsPerMeshThreadgroup)
            p->_meshLimit=std::min(p->_meshLimit,m.maxTotalThreadsPerMeshThreadgroup);
        p->_stride=layout.stride;
        p->_indices=layout.primitives*layout.arity;
        p->_topology=layout.arity==1?MTLPrimitiveTypePoint:layout.arity==2?MTLPrimitiveTypeLine:MTLPrimitiveTypeTriangle;
        p->_children=obj?NM_MESH_CHILDREN:1;
        // Preserve generated varying names and explicit user semantics.
        // Only identifiers and numeric types validated by the AIR reader
        // can enter this source. Each slot holds four zero-extended words.
        auto source=[NSMutableString stringWithString:
            @"#include <metal_stdlib>\nusing namespace metal;\nstruct NMOut {float4 nm_position [[position]];"];
        if (layout.arity==1) [source appendString:@"float nm_size [[point_size]];"];
        for (unsigned i=0;i<layout.attributes;i++) {
            const auto &a=layout.fields[i];
            [source appendFormat:@"%s %s",a.type,a.name];
            if (*a.user) [source appendFormat:@" [[user(%s)]]",a.user];
            [source appendString:@";"];
        }
        [source appendFormat:@"}; vertex NMOut nm_mesh_pull(uint i [[vertex_id]],device const uint *r [[buffer(0)]]) {"
            "uint base=i/%uu*%uu, k=i%%%uu, idx=r[base+1+k];"
            "uint prim=k/%uu; bool live=prim<r[base] && idx<%uu;"
            "uint vertexSlot=min(idx,%uu)*4, v=base+%uu+vertexSlot; NMOut o;"
            "o.nm_position=live?as_type<float4>(uint4(r[v],r[v+1],r[v+2],r[v+3])):float4(4,4,2,1);",
            (unsigned)p->_indices,layout.stride/4,(unsigned)p->_indices,layout.arity,layout.vertices,
            layout.vertices-1,layout.position_offset/4];
        if (layout.point_size_offset)
            [source appendFormat:@"o.nm_size=as_type<float>(r[base+%u+vertexSlot]);",layout.point_size_offset/4];
        else if (layout.arity==1) [source appendString:@"o.nm_size=1.0;"];
        for (unsigned i=0;i<layout.attributes;i++) {
            const auto &a=layout.fields[i];
            [source appendFormat:@"o.%s=as_type<%s>(%s",a.name,a.type,a.bits==8?"uchar":a.bits==16?"ushort":"uint"];
            if (a.lanes>1) [source appendFormat:@"%u",a.lanes];
            [source appendString:@"("];
            for (unsigned c=0;c<a.lanes;c++)
                [source appendFormat:@"%sr[base+%u+%s]",c?",":"",a.offset/4+c,
                    i<layout.vertex_fields?"vertexSlot":"prim*4"];
            [source appendString:@"));"];
        }
        [source appendString:@"return o;}"];
        p->_capacity=std::min<NSUInteger>(obj?16:256,(64u<<20)/p->_stride/p->_children);
        [source appendFormat:@"kernel void nm_grid_guard(device const uint *a [[buffer(0)]],"
            "device uint *b [[buffer(1)]]) {constexpr uint cap=%uu;"
            "uint x=a[0],y=a[1],z=a[2];"
            "bool ok=min(x,cap+1)*min(y,cap+1)*min(z,cap+1)<=cap && x && y && z;"
            "b[0]=ok?x:0; b[1]=ok?y:0; b[2]=ok?z:0;}",(unsigned)p->_capacity];
        auto lib=[_device newLibraryWithSource:source options:nil error:error];
        if (!lib) return nil;
        auto render=[MTLRenderPipelineDescriptor new];
        p->_gridGuard=[_device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"nm_grid_guard"] error:error];
        if (!p->_gridGuard) return nil;
        render.vertexFunction=[lib newFunctionWithName:@"nm_mesh_pull"];
        render.fragmentFunction=fs;
        render.colorAttachments[0].pixelFormat=m.colorAttachments[0].pixelFormat;
        render.colorAttachments[0].writeMask=m.colorAttachments[0].writeMask;
        p->_raster=[_device newRenderPipelineStateWithDescriptor:render error:error];
        if (!p->_raster) return nil;
        return p;
}
#endif

static id<MTLRenderPipelineState> nm_classic_mesh(id<MTLDevice> device, MTLMeshRenderPipelineDescriptor *d, NSError **error) {
#if !NM_V2_HAS_AIR_COMPILER
    (void)device;
    (void)d;
#else
    if ([d.meshFunction isKindOfClass:NMV2Function.class] && d.meshFunction.device==device &&
        d.meshFunction.functionType==MTLFunctionTypeMesh && d.fragmentFunction.device==device &&
        d.fragmentFunction.functionType==MTLFunctionTypeFragment && (!d.objectFunction ||
        (d.objectFunction.device==device && d.objectFunction.functionType==MTLFunctionTypeObject)) &&
        !d.colorAttachments[0].blendingEnabled && d.colorAttachments[0].pixelFormat &&
        d.rasterSampleCount<=1 && d.rasterizationEnabled && d.payloadMemoryLength<=16384 &&
        !d.depthAttachmentPixelFormat && !d.stencilAttachmentPixelFormat) {
        for (NSUInteger i=1;i<8;i++) if (d.colorAttachments[i].pixelFormat) {
            if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Mesh MRT unavailable");
            return nil;
        }
        auto cfg=[MTL4MeshRenderPipelineDescriptor new];
        cfg.colorAttachments[0].pixelFormat=d.colorAttachments[0].pixelFormat;
        cfg.colorAttachments[0].writeMask=d.colorAttachments[0].writeMask;
        cfg.maxTotalThreadsPerObjectThreadgroup=d.maxTotalThreadsPerObjectThreadgroup;
        cfg.maxTotalThreadsPerMeshThreadgroup=d.maxTotalThreadsPerMeshThreadgroup;
        cfg.requiredThreadsPerObjectThreadgroup=d.requiredThreadsPerObjectThreadgroup;
        cfg.requiredThreadsPerMeshThreadgroup=d.requiredThreadsPerMeshThreadgroup;
        return nm_build_mesh(device,cfg,d.meshFunction,d.objectFunction,d.fragmentFunction,error);
    }
#endif
    if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Unsupported classic mesh stages or attachments");
    return nil;
}
static id<MTLRenderPipelineState> nm_build_tile(id<MTLDevice> _device, MTL4TileRenderPipelineDescriptor *tile,
        id<MTLFunction> fn, NSError **error) {
#if NM_V2_HAS_AIR_COMPILER
        // Tile pipelines can also use a fragment function. Give the
        // compute variant its own compilation and cache identity.
        if (fn.functionType == MTLFunctionTypeFragment && fn.device == _device &&
            [fn isKindOfClass:NMV2Function.class]) {
            auto copy = nm_v2_clone_function_for_compile((NMV2Function *)fn);
            copy->_functionType = MTLFunctionTypeKernel;
            copy->_fragmentTile = YES;
            copy->_hasAirCacheKey = NO;
            fn = copy;
        }
#endif
        if (fn.functionType!=MTLFunctionTypeKernel || fn.device!=_device) {
            if (error) *error=nm_make_error(NM_V2_ERR_INVALID_ARG,@"Expected a tile kernel from this device");
            return nil;
        }
        auto kernel=[_device newComputePipelineStateWithFunction:fn error:error];
        if (!kernel) return nil;
        auto state=[[NMV2TilePipeline alloc] init];
        state->_device=_device;
        state->_kernel=kernel;
#if NM_V2_HAS_AIR_COMPILER
        auto tileFn=(NMV2Function *)fn;
        uint32_t implicit=0;
        if (nm_air_tile_color0((const uint8_t *)tileFn->_metallibData.bytes,tileFn->_metallibData.length,
                               tileFn.name.UTF8String,&implicit)!=NM_AIR_OK) {
            if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Cannot inspect tile layout");
            return nil;
        }
        state->_fragmentTile = tileFn->_fragmentTile;
        if (implicit || state->_fragmentTile) {
            const auto format = tile.colorAttachments[0].pixelFormat;
            if (format != MTLPixelFormatRGBA8Unorm && format != MTLPixelFormatBGRA8Unorm &&
                format != MTLPixelFormatRGBA16Float) {
                if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Unsupported implicit tile color(0) format");
                return nil;
            }
            state->_implicitColor=tile.colorAttachments[0].pixelFormat;
        }
#endif
        state->_matches=tile.threadgroupSizeMatchesTileSize;
        state->_required=tile.requiredThreadsPerThreadgroup;
        state->_limit=kernel.maxTotalThreadsPerThreadgroup;
        if (tile.maxTotalThreadsPerThreadgroup)
            state->_limit=std::min(state->_limit,tile.maxTotalThreadsPerThreadgroup);
        return state;
}
static id<MTLRenderPipelineState> nm_classic_tile(id<MTLDevice> device, MTLTileRenderPipelineDescriptor *d, NSError **error) {
    if (d.rasterSampleCount>1 || ![d.tileFunction isKindOfClass:NMV2Function.class]) {
        if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Expected single-sample tile function");
        return nil;
    }
    auto t=[MTL4TileRenderPipelineDescriptor new];
    t.colorAttachments[0].pixelFormat=d.colorAttachments[0].pixelFormat;
    t.threadgroupSizeMatchesTileSize=d.threadgroupSizeMatchesTileSize;
    t.maxTotalThreadsPerThreadgroup=d.maxTotalThreadsPerThreadgroup;
    t.requiredThreadsPerThreadgroup=d.requiredThreadsPerThreadgroup;
    return nm_build_tile(device,t,d.tileFunction,error);
}
static BOOL nm_is_mesh_or_tile(id p) { return object_getClass(p)==NMV2MeshPipeline.class || object_getClass(p)==NMV2TilePipeline.class; }
static void nm_mesh_or_tile_dispatch(NMV2RenderCommandEncoder *e, MTLSize grid, MTLSize os, MTLSize ms) {
    NMV2MTL4RenderCommandEncoder *wrapper=(NMV2MTL4RenderCommandEncoder *)e->_specialDelegate;
    if (!wrapper) {
        if (e->_ended || !e->_passDesc || !e->_classicSpecialPSO || e->_ownsSlots) {
            [e _recordError:NM_V2_ERR_UNSUPPORTED message:@"Invalid classic mesh draw"];
            return;
        }
        wrapper=[[NMV2MTL4RenderCommandEncoder alloc] initWithDevice:e->_cmdBuf.device commandBuffer:nil
            underlyingCB:e->_cmdBuf origRpd:e->_passDesc];
        wrapper->_enc=e;
        wrapper->_rawEnc=e;
        [wrapper setRenderPipelineState:e->_classicSpecialPSO];
    }
    if (wrapper->_tilePipeline) [wrapper dispatchThreadsPerTile:grid];
    else [wrapper drawMeshThreadgroups:grid threadsPerObjectThreadgroup:os threadsPerMeshThreadgroup:ms];
    if (wrapper->_enc!=e) e->_specialDelegate=wrapper;
    else { wrapper->_enc=nil; wrapper->_rawEnc=nil; }
}

@implementation NMV2MTL4Compiler
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(nullable MTL4CompilerDescriptor *)descriptor {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _label = [descriptor.label copy];
    _serializer = descriptor.pipelineDataSetSerializer;
    _compileQueue = dispatch_queue_create("org.unixnu.nativemetal.mtl4.compiler", DISPATCH_QUEUE_CONCURRENT);
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (id<MTL4PipelineDataSetSerializer>)pipelineDataSetSerializer { return _serializer; }

- (nullable id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                                              error:(NSError **)error {
    if (!descriptor || !descriptor.source) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure userInfo:nil];
        return nil;
    }
    id<MTLLibrary> lib = [_device newLibraryWithSource:descriptor.source options:descriptor.options error:error];
    if (lib && descriptor.name) lib.label = descriptor.name;
    return lib;
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError **)error {
    return [_device newDynamicLibrary:library error:error];
}

- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError **)error {
    return [_device newDynamicLibraryWithURL:url error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                        error:(NSError **)error {
    return [self newComputePipelineStateWithDescriptor:descriptor
                         dynamicLinkingDescriptor:nil compilerTaskOptions:compilerTaskOptions error:error];
}

- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                        error:(NSError **)error {
    if (!descriptor || !nm4_pipeline_options(descriptor, error)) return nil;
#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
    if (@available(macOS 27.0, iOS 27.0, *)) {
        if (descriptor.forwardProgressUsage != MTLForwardProgressUsageAutomatic ||
            descriptor.contentionRelief != MTLContentionReliefAutomatic) {
            if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Explicit scheduling or persistent compute unavailable");
            return nil;
        }
    }
#endif
    auto serializer = [_serializer isKindOfClass:[NMV2MTL4PipelineDataSetSerializer class]]
        ? (NMV2MTL4PipelineDataSetSerializer *)_serializer : nil;
    NMArchiveScope recording(serializer && (serializer->_binaries || serializer->_descriptors), nil,
                             nm_task_tables(compilerTaskOptions, _device));
    id<MTLFunction> fn = nm_v2_mtl4_resolve_function(descriptor.computeFunctionDescriptor, error);
    if (!fn) return nil;
    MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
    if (descriptor.label) cpd.label = descriptor.label;
    cpd.computeFunction = fn;
    cpd.threadGroupSizeIsMultipleOfThreadExecutionWidth = descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    if (descriptor.maxTotalThreadsPerThreadgroup > 0u) {
        cpd.maxTotalThreadsPerThreadgroup = descriptor.maxTotalThreadsPerThreadgroup;
    }
    const MTLSize reqTg = descriptor.requiredThreadsPerThreadgroup;
    if (reqTg.width > 0u && reqTg.height > 0u && reqTg.depth > 0u) {
        cpd.requiredThreadsPerThreadgroup = reqTg;
    }
    cpd.supportIndirectCommandBuffers = (descriptor.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);
    if (!nm_validate_stage_link(dynamicLinkingDescriptor, _device, error)) return nil;
    auto linked = nm_stage_functions(dynamicLinkingDescriptor);
    if (!nm4_static_link(descriptor.staticLinkingDescriptor, _device, linked, error)) return nil;
    cpd.linkedFunctions = linked;
    cpd.preloadedLibraries = dynamicLinkingDescriptor.preloadedLibraries;
    if (dynamicLinkingDescriptor.maxCallStackDepth)
        cpd.maxCallStackDepth = dynamicLinkingDescriptor.maxCallStackDepth;
    if (nmArchive && (cpd.linkedFunctions.binaryFunctions.count || cpd.preloadedLibraries.count))
        nmArchive->linkage = nm_stage_script(dynamicLinkingDescriptor);
    BOOL persistent=NO;
#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
    if (@available(macOS 27.0,iOS 27.0,*)) persistent=descriptor.optimizeForPersistentKernel;
#endif
    NM4PrivateStateScope privateState(descriptor.supportBinaryLinking || persistent);
    auto built = [_device newComputePipelineStateWithDescriptor:cpd options:0 reflection:nil error:error];
    if (built && persistent) ((NMV2ComputePipelineState *)built)->_persistent=YES;
    if (built && descriptor.supportBinaryLinking) {
        id link = [dynamicLinkingDescriptor copy] ?: [MTL4PipelineStageDynamicLinkingDescriptor new];
        objc_setAssociatedObject(built, &nm4LinkRecipeKey, @[[descriptor copy], link], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    if (built && recording.records) [serializer record:&recording descriptor:@{
        @"kind":@"compute", @"function":fn.name, @"link":nm_stage_script(dynamicLinkingDescriptor),
        @"maxThreads":@(cpd.maxTotalThreadsPerThreadgroup)}];
    return built;
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                      error:(NSError **)error {
    return [self newRenderPipelineStateWithDescriptor:descriptor
                         dynamicLinkingDescriptor:nil compilerTaskOptions:compilerTaskOptions error:error];
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                   dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                                        compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                                      error:(NSError **)error {
    if ([descriptor isKindOfClass:[MTL4MeshRenderPipelineDescriptor class]]) {
#if NM_V2_HAS_AIR_COMPILER
        auto m=(MTL4MeshRenderPipelineDescriptor *)descriptor;
        if (dynamicLinkingDescriptor || !m.isRasterizationEnabled || m.rasterSampleCount>1 ||
            m.payloadMemoryLength>16384 || m.maxTotalThreadgroupsPerMeshGrid>NM_MESH_CHILDREN ||
            m.maxVertexAmplificationCount>1 || m.colorAttachments[0].blendingState==MTL4BlendStateEnabled ||
            m.colorAttachments[0].pixelFormat==MTLPixelFormatInvalid) {
            if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Unsupported mesh pipeline configuration");
            return nil;
        }
        for (NSUInteger i=1;i<8;i++) if (m.colorAttachments[i].pixelFormat!=MTLPixelFormatInvalid) {
            if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Mesh MRT is unavailable");
            return nil;
        }
        auto mesh=nm_v2_mtl4_resolve_function(m.meshFunctionDescriptor,error);
        if (!mesh) return nil;
        auto fs=nm_v2_mtl4_resolve_function(m.fragmentFunctionDescriptor,error);
        if (!fs) return nil;
        id<MTLFunction> obj=m.objectFunctionDescriptor ?
            nm_v2_mtl4_resolve_function(m.objectFunctionDescriptor,error) : nil;
        if (mesh.functionType!=MTLFunctionTypeMesh || mesh.device!=_device ||
            fs.functionType!=MTLFunctionTypeFragment || fs.device!=_device ||
            (m.objectFunctionDescriptor && (!obj || obj.functionType!=MTLFunctionTypeObject || obj.device!=_device))) {
            if (error) *error=nm_make_error(NM_V2_ERR_INVALID_ARG,@"Invalid mesh function stages or devices");
            return nil;
        }
        return nm_build_mesh(_device,m,mesh,obj,fs,error);
#else
        if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Mesh requires the AIR compiler");
        return nil;
#endif
    }
    if ([descriptor isKindOfClass:[MTL4TileRenderPipelineDescriptor class]]) {
        auto tile=(MTL4TileRenderPipelineDescriptor *)descriptor;
        if (tile.rasterSampleCount>1 || dynamicLinkingDescriptor || tile.supportBinaryLinking) {
            if (error) *error=nm_make_error(NM_V2_ERR_UNSUPPORTED,@"Unsupported tile linking or MSAA");
            return nil;
        }
        auto fn=nm_v2_mtl4_resolve_function(tile.tileFunctionDescriptor,error);
        if (!fn) return nil;
        return nm_build_tile(_device, tile, fn, error);
    }
    if (![descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        if (error) *error = [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorUnsupported userInfo:nil];
        return nil;
    }
    auto serializer = [_serializer isKindOfClass:[NMV2MTL4PipelineDataSetSerializer class]]
        ? (NMV2MTL4PipelineDataSetSerializer *)_serializer : nil;
    NMArchiveScope recording(serializer && (serializer->_binaries || serializer->_descriptors), nil,
                             nm_task_tables(compilerTaskOptions, _device));
    MTL4RenderPipelineDescriptor *d4 = (MTL4RenderPipelineDescriptor *)descriptor;
    if (!nm4_pipeline_options(d4, error)) return nil;
    id<MTLFunction> vs = nm_v2_mtl4_resolve_function(d4.vertexFunctionDescriptor, error);
    if (!vs) return nil;
    id<MTLFunction> fs = d4.fragmentFunctionDescriptor
        ? nm_v2_mtl4_resolve_function(d4.fragmentFunctionDescriptor, error) : nil;

    if (d4.fragmentFunctionDescriptor && !fs) return nil;
    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    if (d4.label) rpd.label = d4.label;
    rpd.vertexFunction = vs;
    rpd.fragmentFunction = fs;
    if (d4.vertexDescriptor) rpd.vertexDescriptor = d4.vertexDescriptor;
    rpd.rasterSampleCount = d4.rasterSampleCount > 0u ? d4.rasterSampleCount : 1u;
    rpd.alphaToCoverageEnabled = (d4.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled);
    rpd.alphaToOneEnabled = (d4.alphaToOneState == MTL4AlphaToOneStateEnabled);
    rpd.rasterizationEnabled = d4.isRasterizationEnabled;
    if (d4.maxVertexAmplificationCount > 0u) {
        rpd.maxVertexAmplificationCount = d4.maxVertexAmplificationCount;
    }
    rpd.inputPrimitiveTopology = d4.inputPrimitiveTopology;
    rpd.supportIndirectCommandBuffers = (d4.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);

    NM4RenderTemplate *base = nil;
    for (NSUInteger i = 0u; i < 8u; ++i) {
        MTL4RenderPipelineColorAttachmentDescriptor *src = d4.colorAttachments[i];
        if (!src || src.pixelFormat == MTLPixelFormatInvalid) continue;
        MTLRenderPipelineColorAttachmentDescriptor *dst = rpd.colorAttachments[i];
        uint16_t mask = 0;
#define NM4_CHECK(n, field, unset, fallback) if (src.field == unset) mask |= 1u << n;
        NM4_ATTACHMENT_FIELDS(NM4_CHECK)
#undef NM4_CHECK
        if (mask) {
            if (!base) base = [NM4RenderTemplate new];
            base->fields[i] = mask;
            src = [src copy];
#define NM4_DEFAULT(n, field, unset, fallback) if (mask & (1u << n)) src.field = fallback;
            NM4_ATTACHMENT_FIELDS(NM4_DEFAULT)
#undef NM4_DEFAULT
        }
        dst.pixelFormat = src.pixelFormat;
        dst.blendingEnabled = (src.blendingState == MTL4BlendStateEnabled);
        dst.sourceRGBBlendFactor = src.sourceRGBBlendFactor;
        dst.destinationRGBBlendFactor = src.destinationRGBBlendFactor;
        dst.rgbBlendOperation = src.rgbBlendOperation;
        dst.sourceAlphaBlendFactor = src.sourceAlphaBlendFactor;
        dst.destinationAlphaBlendFactor = src.destinationAlphaBlendFactor;
        dst.alphaBlendOperation = src.alphaBlendOperation;
        dst.writeMask = src.writeMask;
    }
    if (dynamicLinkingDescriptor) {
        auto vertex = dynamicLinkingDescriptor.vertexLinkingDescriptor;
        auto fragment = dynamicLinkingDescriptor.fragmentLinkingDescriptor;
        if (!nm_validate_stage_link(vertex, _device, error) ||
            !nm_validate_stage_link(fragment, _device, error)) return nil;
        for (MTL4PipelineStageDynamicLinkingDescriptor *stage in @[dynamicLinkingDescriptor.tileLinkingDescriptor,
                dynamicLinkingDescriptor.meshLinkingDescriptor, dynamicLinkingDescriptor.objectLinkingDescriptor]) {
            if (stage.binaryLinkedFunctions.count || stage.preloadedLibraries.count) {
                if (error) *error = nm_v2_archive_unavailable(@"Tile, mesh and object linkage unavailable for traditional render pipelines");
                return nil;
            }
        }

        rpd.vertexPreloadedLibraries = vertex.preloadedLibraries;
        rpd.fragmentPreloadedLibraries = fragment.preloadedLibraries;
        if (vertex.maxCallStackDepth) rpd.maxVertexCallStackDepth = vertex.maxCallStackDepth;
        if (fragment.maxCallStackDepth) rpd.maxFragmentCallStackDepth = fragment.maxCallStackDepth;
    }
    auto vl = nm_stage_functions(dynamicLinkingDescriptor.vertexLinkingDescriptor);
    auto fl = nm_stage_functions(dynamicLinkingDescriptor.fragmentLinkingDescriptor);
    if (!nm4_static_link(d4.vertexStaticLinkingDescriptor, _device, vl, error) ||
        !nm4_static_link(d4.fragmentStaticLinkingDescriptor, _device, fl, error)) return nil;
    rpd.vertexLinkedFunctions = vl;
    rpd.fragmentLinkedFunctions = fl;
    if (base) {
        base->inheritMap = d4.colorAttachmentMappingState == MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
        base->baseline = [rpd copy];
        base->variants = [NSCache new];
        base->variants.countLimit = 32;
        NSString *suffix = [[NSData dataWithBytes:base->fields length:sizeof(base->fields)]
                                base64EncodedStringWithOptions:0];
        objc_setAssociatedObject(rpd, &nm4TemplateKey, suffix, OBJC_ASSOCIATION_COPY_NONATOMIC);
    }
    if (nmArchive && (rpd.vertexLinkedFunctions.binaryFunctions.count || rpd.fragmentLinkedFunctions.binaryFunctions.count ||
                      rpd.vertexPreloadedLibraries.count || rpd.fragmentPreloadedLibraries.count))
        nmArchive->linkage = @{@"vertex":nm_stage_script(dynamicLinkingDescriptor.vertexLinkingDescriptor),
                               @"fragment":nm_stage_script(dynamicLinkingDescriptor.fragmentLinkingDescriptor)};
    if (d4.colorAttachmentMappingState == MTL4LogicalToPhysicalColorAttachmentMappingStateInherited)
        objc_setAssociatedObject(rpd, &nm4InheritedMapKey, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    NM4PrivateStateScope privateState(d4.supportVertexBinaryLinking || d4.supportFragmentBinaryLinking);
    auto built = [_device newRenderPipelineStateWithDescriptor:rpd error:error];
    if (built && nm4PrivateState) {
        id link = [dynamicLinkingDescriptor copy] ?: [MTL4RenderPipelineDynamicLinkingDescriptor new];
        objc_setAssociatedObject(built, &nm4LinkRecipeKey, @[[d4 copy], link], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    if (built && base) {
        static std::mutex templateLock;
        {
            std::lock_guard guard(templateLock);
            if (!objc_getAssociatedObject(built, &nm4TemplateKey))
                objc_setAssociatedObject(built, &nm4TemplateKey, base, OBJC_ASSOCIATION_RETAIN);
        }
    }
    if (built && recording.records) [serializer record:&recording descriptor:@{
        @"kind":@"render", @"vertex":vs.name, @"fragment":fs.name ?: @"", @"samples":@(rpd.rasterSampleCount),
        @"vertexLink":nm_stage_script(dynamicLinkingDescriptor.vertexLinkingDescriptor),
        @"fragmentLink":nm_stage_script(dynamicLinkingDescriptor.fragmentLinkingDescriptor)}];
    return built;
}

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                                   pipeline:(id<MTLRenderPipelineState>)pipeline
                                                                                      error:(NSError **)error {
    NM4RenderTemplate *base = objc_getAssociatedObject(pipeline, &nm4TemplateKey);
    if (!base || ![pipeline isKindOfClass:[NMV2RenderPipelineState class]] ||
        pipeline.device != _device || ![descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Expected an unspecialized render pipeline on this device");
        return nil;
    }
    auto d = (MTL4RenderPipelineDescriptor *)descriptor;
    uint32_t values[8][9] = {};
    for (NSUInteger i = 0; i < 8; ++i) {
        if (!base->fields[i]) continue;
        auto src = d.colorAttachments[i];
#define NM4_VALUE(n, field, unset, fallback) \
        if (base->fields[i] & (1u << n)) values[i][n] = src.field == unset ? fallback : src.field;
        NM4_ATTACHMENT_FIELDS(NM4_VALUE)
#undef NM4_VALUE
    }
    auto key = [NSData dataWithBytes:values length:sizeof(values)];
    if (auto hit = [base->variants objectForKey:key]) return hit;
    // Reuse the resolved functions (including constant snapshots), linked
    // libraries and immutable vertex/sample state. The normal device cache
    // remains authoritative for shader lowering and the final PSO.
    MTLRenderPipelineDescriptor *rpd = [base->baseline copy];
    if (base->inheritMap)
        objc_setAssociatedObject(rpd, &nm4InheritedMapKey, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    for (NSUInteger i = 0; i < 8; ++i) {
        const auto mask = base->fields[i];
        if (!mask) continue;
        auto dst = rpd.colorAttachments[i];
        auto v = values[i];
        if (mask & 1) dst.pixelFormat = (MTLPixelFormat)v[0];
        if (mask & 2) dst.blendingEnabled = v[1] == MTL4BlendStateEnabled;
        if (mask & 4) dst.sourceRGBBlendFactor = (MTLBlendFactor)v[2];
        if (mask & 8) dst.destinationRGBBlendFactor = (MTLBlendFactor)v[3];
        if (mask & 16) dst.sourceAlphaBlendFactor = (MTLBlendFactor)v[4];
        if (mask & 32) dst.destinationAlphaBlendFactor = (MTLBlendFactor)v[5];
        if (mask & 64) dst.rgbBlendOperation = (MTLBlendOperation)v[6];
        if (mask & 128) dst.alphaBlendOperation = (MTLBlendOperation)v[7];
        if (mask & 256) dst.writeMask = (MTLColorWriteMask)v[8];
    }
    auto state = [_device newRenderPipelineStateWithDescriptor:rpd error:error];
    if (state) [base->variants setObject:state forKey:key];
    return state;
#undef NM4_ATTACHMENT_FIELDS
}

- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                               compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                                             error:(NSError **)error {
    auto serializer = [_serializer isKindOfClass:NMV2MTL4PipelineDataSetSerializer.class]
        ? (NMV2MTL4PipelineDataSetSerializer *)_serializer : nil;
    NSUInteger index = 0;
    for (id archive in compilerTaskOptions.lookupArchives) {
        if ([archive isKindOfClass:NMV2MTL4Archive.class] &&
            [(NMV2MTL4Archive *)archive shaderTableForDevice:_device]) {
            auto hit = (NMV2MTL4BinaryFunction *)[archive newBinaryFunctionWithDescriptor:descriptor error:NULL];
            if (hit) {
                if (nm_v2_log_cache_enabled())
                    fprintf(stderr, "NM binary archive hit index=%lu\n", (unsigned long)index);
                [serializer recordBinary:hit];
                if (error) *error = nil;
                return hit;
            }
        }
        ++index;
    }
    auto result = nm_binary_function(_device, descriptor, nil, error);
    if (result) [serializer recordBinary:result];
    return result;
}

- (nullable id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                                                         error:(NSError **)error {
    return [[NMV2MTL4MachineLearningPipelineState alloc] initWithDevice:_device
                                                             descriptor:descriptor
                                                                  error:error];
}

- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)descriptor
                               completionHandler:(MTLNewLibraryCompletionHandler)completionHandler {
    MTL4LibraryDescriptor *descCopy = [descriptor copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLLibrary> lib = [self newLibraryWithDescriptor:descCopy error:&err];
        if (completionHandler) completionHandler(lib, err);
    }];
}

- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)library
                        completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLDynamicLibrary> dlib = [self newDynamicLibrary:library error:&err];
        if (completionHandler) completionHandler(dlib, err);
    }];
}

- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL *)url
                               completionHandler:(MTLNewDynamicLibraryCompletionHandler)completionHandler {
    NSURL *urlCopy = [url copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLDynamicLibrary> dlib = [self newDynamicLibraryWithURL:urlCopy error:&err];
        if (completionHandler) completionHandler(dlib, err);
    }];
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTL4ComputePipelineDescriptor *descCopy = [descriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy
                                                                  compilerTaskOptions:optsCopy
                                                                                error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)descriptor
                                     dynamicLinkingDescriptor:(nullable MTL4PipelineStageDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                          compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)completionHandler {
    MTL4ComputePipelineDescriptor *descCopy = [descriptor copy];
    MTL4PipelineStageDynamicLinkingDescriptor *linkCopy = [dynamicLinkingDescriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [self newComputePipelineStateWithDescriptor:descCopy
                                                             dynamicLinkingDescriptor:linkCopy
                                                                  compilerTaskOptions:optsCopy
                                                                                error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTL4PipelineDescriptor *descCopy = [descriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy
                                                                compilerTaskOptions:optsCopy
                                                                              error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                    dynamicLinkingDescriptor:(nullable MTL4RenderPipelineDynamicLinkingDescriptor *)dynamicLinkingDescriptor
                                         compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTL4PipelineDescriptor *descCopy = [descriptor copy];
    MTL4RenderPipelineDynamicLinkingDescriptor *linkCopy = [dynamicLinkingDescriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateWithDescriptor:descCopy
                                                           dynamicLinkingDescriptor:linkCopy
                                                                compilerTaskOptions:optsCopy
                                                                              error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor *)descriptor
                                                                    pipeline:(id<MTLRenderPipelineState>)pipeline
                                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)completionHandler {
    MTL4PipelineDescriptor *descCopy = [descriptor copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [self newRenderPipelineStateBySpecializationWithDescriptor:descCopy
                                                                                           pipeline:pipeline
                                                                                              error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}

- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)descriptor
                                    compilerTaskOptions:(nullable MTL4CompilerTaskOptions *)compilerTaskOptions
                                      completionHandler:(MTL4NewBinaryFunctionCompletionHandler)completionHandler {
    MTL4BinaryFunctionDescriptor *descCopy = [descriptor copy];
    MTL4CompilerTaskOptions *optsCopy = [compilerTaskOptions copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTL4BinaryFunction> fn = [self newBinaryFunctionWithDescriptor:descCopy
                                                      compilerTaskOptions:optsCopy
                                                                    error:&err];
        if (completionHandler) completionHandler(fn, err);
    }];
}

- (id<MTL4CompilerTask>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                                    completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)completionHandler {
    MTL4MachineLearningPipelineDescriptor *descCopy = [descriptor copy];
    return [[NMV2MTL4CompilerTask alloc] initWithCompiler:self queue:_compileQueue work:^{
        NSError *err = nil;
        id<MTL4MachineLearningPipelineState> pso = [self newMachineLearningPipelineStateWithDescriptor:descCopy
                                                                                                 error:&err];
        if (completionHandler) completionHandler(pso, err);
    }];
}
@end

// ---------------------------------------------------------------------------
// NMV2Device Metal 4 factory category
// ---------------------------------------------------------------------------

#include "TextureViewPool.inc"

#include "ClassicSparse.inc"
@interface NMTimestampCounter:NSObject<MTLCounter>
@end
@implementation NMTimestampCounter
- (NSString *)name { return MTLCommonCounterTimestamp; }
@end
@interface NMTimestampSet:NSObject<MTLCounterSet>
@end
@implementation NMTimestampSet
- (NSString *)name { return MTLCommonCounterSetTimestamp; }
- (NSArray *)counters { return @[[NMTimestampCounter new]]; }
@end
@interface NMTimestampSamples:NSObject<MTLCounterSampleBuffer>
@property(strong) NMV2MTL4CounterHeap *heap;
@end
@implementation NMTimestampSamples
- (id<MTLDevice>)device { return _heap->_device; }
- (NSString *)label { return _heap.label; }
- (NSUInteger)sampleCount { return _heap.count; }
- (NSData *)resolveCounterRange:(NSRange)range { return [_heap resolveCounterRange:range]; }
@end
static void nm_classic_sample(id cb,id sample,NSUInteger index) {
    if (![sample isKindOfClass:NMTimestampSamples.class]) {
        nm_v2_mtl4_report_cb_error(cb,NM_V2_ERR_INVALID_ARG,@"Invalid timestamp buffer"); return;
    }
    nm4_sample(cb,((NMTimestampSamples *)sample).heap,index);
}
@implementation NMV2DeviceMethods (NMV2Metal4)
- (NSArray *)counterSets { return @[[NMTimestampSet new]]; }
- (id<MTLCounterSampleBuffer>)newCounterSampleBufferWithDescriptor:(MTLCounterSampleBufferDescriptor *)d error:(NSError **)err {
    if ([d.counterSet isKindOfClass:NMTimestampSet.class] && d.storageMode==MTLStorageModeShared) {
        auto desc=[MTL4CounterHeapDescriptor new];
        desc.type=MTL4CounterHeapTypeTimestamp;
        desc.count=d.sampleCount;
        auto sample=[NMTimestampSamples new];
        sample.heap=[[NMV2MTL4CounterHeap alloc] initWithDevice:(id<MTLDevice>)self descriptor:desc];
        if (sample.heap) { sample.heap.label=d.label; return sample; }
    }
    if (err) *err=nm_make_error(NM_V2_ERR_INVALID_ARG,@"Expected a shared timestamp sample buffer");
    return nil;
}


- (id<MTLTextureViewPool>)newTextureViewPoolWithDescriptor:(MTLResourceViewPoolDescriptor *)d
                                                     error:(NSError **)error {
    if (!nm_v2_metal4_enabled() || !d.resourceViewCount) {
        if (error) *error=nm_make_error(NM_V2_ERR_INVALID_ARG,@"Expected a non-empty texture view pool");
        return nil;
    }
    NMTextureViewPool *pool=[NMTextureViewPool new];
    pool.device=(id<MTLDevice>)self;
    pool.resourceViewCount=d.resourceViewCount;
    pool.label=[d.label copy];
    pool->_slots=[NSMutableDictionary new];
    return pool;
}


- (id<MTLCommandQueue>)_nmv2SharedMtl4BackingQueue {
    static os_unfair_lock sQueueLock = OS_UNFAIR_LOCK_INIT;
    static auto *sQueues = new std::unordered_map<const void *, __strong id<MTLCommandQueue>>();
    id<MTLCommandQueue> q = nil;
    os_unfair_lock_lock(&sQueueLock);
    auto it = sQueues->find((__bridge const void *)self);
    if (it != sQueues->end()) {
        q = it->second;
    } else {
        q = [(id<MTLDevice>)self newCommandQueue];
        if (q) (*sQueues)[(__bridge const void *)self] = q;
    }
    os_unfair_lock_unlock(&sQueueLock);
    return q;
}

- (nullable id<MTLLibrary>)_nmv2NewMLLibraryWithURL:(NSURL *)url error:(NSError **)error {
    return nm_v2_mtl4_new_ml_library_from_package((id<MTLDevice>)self, url, error);
}

- (nullable id<MTL4CommandQueue>)newMTL4CommandQueue {
    return [self newMTL4CommandQueueWithDescriptor:nil error:nil];
}

- (nullable id<MTL4CommandQueue>)newMTL4CommandQueueWithDescriptor:(nullable MTL4CommandQueueDescriptor *)descriptor
                                                             error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        NM_V2_NOTE_UNSUPPORTED("");
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    // Recording is device-scoped. Submission must be queue-scoped: a blocked
    // consumer must not prevent another queue from signaling its dependency.
    id<MTLCommandQueue> uq = [(id<MTLDevice>)self newCommandQueue];
    if (!uq) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    return [[NMV2MTL4CommandQueue alloc] initWithDevice:(id<MTLDevice>)self
                                            descriptor:descriptor
                                       underlyingQueue:uq];
}

- (nullable id<MTL4CommandAllocator>)newCommandAllocator {
    return [self newCommandAllocatorWithDescriptor:nil error:nil];
}

- (nullable id<MTL4CommandAllocator>)newCommandAllocatorWithDescriptor:(nullable MTL4CommandAllocatorDescriptor *)descriptor
                                                                 error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        NM_V2_NOTE_UNSUPPORTED("");
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    return [[NMV2MTL4CommandAllocator alloc] initWithDevice:(id<MTLDevice>)self descriptor:descriptor];
}

- (nullable id<MTL4CommandBuffer>)newCommandBuffer {
    if (!nm_v2_metal4_enabled()) return nil;
    id<MTLCommandQueue> bq = [self _nmv2SharedMtl4BackingQueue];
    if (!bq) return nil;
    return [[NMV2MTL4CommandBuffer alloc] initWithDevice:(id<MTLDevice>)self backingQueue:bq];
}

- (nullable id<MTL4ArgumentTable>)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor *)descriptor
                                                           error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    auto table = [[NMV2MTL4ArgumentTable alloc] initWithDevice:(id<MTLDevice>)self descriptor:descriptor];
    if (!table && error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG,
        @"Argument table exceeds buffer/texture/sampler limits (32/128/16)");
    return table;
}

- (nullable id<MTL4Compiler>)newCompilerWithDescriptor:(MTL4CompilerDescriptor *)descriptor
                                                 error:(NSError **)error {
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    return [[NMV2MTL4Compiler alloc] initWithDevice:(id<MTLDevice>)self descriptor:descriptor];
}

- (nullable id<MTL4CounterHeap>)newCounterHeapWithDescriptor:(MTL4CounterHeapDescriptor *)descriptor
                                                       error:(NSError **)error {
    if (![self supportsMTL4Counters]) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    auto heap = [[NMV2MTL4CounterHeap alloc] initWithDevice:(id<MTLDevice>)self descriptor:descriptor];
    if (!heap && error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Invalid or unavailable timestamp heap");
    return heap;
}

- (NSUInteger)sizeOfCounterHeapEntry:(MTL4CounterHeapType)type {
    if (type == MTL4CounterHeapTypeTimestamp) {
        return sizeof(MTL4TimestampHeapEntry);
    }
    return 0u;
}

- (nullable id<MTL4Archive>)newArchiveWithURL:(NSURL *)url error:(NSError **)error {
    (void)url;
    if (!nm_v2_metal4_enabled()) {
        if (error) *error = [NSError errorWithDomain:MTL4CommandQueueErrorDomain code:1 userInfo:nil];
        return nil;
    }
    return [[NMV2MTL4Archive alloc] initWithDevice:(id<MTLDevice>)self url:url error:error];
}

- (nullable id<MTL4PipelineDataSetSerializer>)newPipelineDataSetSerializerWithDescriptor:(MTL4PipelineDataSetSerializerDescriptor *)descriptor {
    if (!nm_v2_metal4_enabled()) return nil;
    auto result = [[NMV2MTL4PipelineDataSetSerializer alloc] initWithDevice:(id<MTLDevice>)self];
    if (result) result->_descriptors = (descriptor.configuration & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors) != 0;
    if (result) result->_binaries = (descriptor.configuration & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) != 0;
    return result;
}

- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function {
    if (!nm_v2_metal4_enabled() || ![function isKindOfClass:NMV2MTL4BinaryFunction.class] ||
        ((NMV2MTL4BinaryFunction *)function)->_device != (id<MTLDevice>)self) return nil;
    NMV2FunctionHandle *h = [[NMV2FunctionHandle alloc] init];
    h->_device = (id<MTLDevice>)self;
    h->_functionType = function.functionType;
    h->_name = [function.name copy];
    if ([function isKindOfClass:[NMV2MTL4BinaryFunction class]]) {
        id<MTLFunction> inner = ((NMV2MTL4BinaryFunction *)function)->_function;
        if ([inner isKindOfClass:[NMV2Function class]]) {
            h->_function = (NMV2Function *)inner;
        }
    }
    return h;
}

@end

#if defined(NM_V2_HOST_TEST)
extern "C" id<MTLBuffer> nm4_test_vft_storage(id table) {
    return ((NMV2VisibleFunctionTable *)table)->_storage;
}

extern "C" bool nm4_test_matches_private(id<MTLBuffer> dst, NSUInteger offset, NSData *expected) {
    auto *buffer = (NMV2Buffer *)dst;
    return nm_v2_mtl4_valid_span(buffer, offset, expected.length) && buffer->_res.cpu_ptr &&
           !memcmp((uint8_t *)buffer->_res.cpu_ptr + offset, expected.bytes, expected.length);
}

extern "C" uint32_t nm_v2_test_mtl4_barrier_mode(MTLStages src, MTLStages dst,
                                                   MTL4VisibilityOptions visibility, bool compute) {
    return nm_v2_mtl4_barrier_mode(src, dst, visibility, compute);
}

extern "C" int nm_test_resolve_filter(id enc, unsigned slot) {
    auto e = (NMV2RenderCommandEncoder *)enc;
    for (unsigned i=0; i<e->_singleSampleResolveCount; ++i) {
        auto &c = e->_singleSampleResolveCopies[i];
        if (c.slot==slot && c.active) return (int)c.filter;
    }
    return -1;
}

extern "C" bool nm_v2_test_mtl4_index_range(id buffer, NSUInteger offset, NSUInteger length,
                                              MTLIndexType type, NSUInteger count) {
    return nm_v2_mtl4_valid_indices((NMV2Buffer *)buffer, offset, length, type, count);
}

extern "C" void nm_v2_test_mtl4_flush_render_args(id encObj) {
    if ([encObj isKindOfClass:[NMV2MTL4RenderCommandEncoder class]]) {
        [(NMV2MTL4RenderCommandEncoder *)encObj _flushArgumentTables];
    }
}

extern "C" BOOL nm_v2_test_mtl4_fragment_bindings(id encObj, unsigned slot, id buffer,
                                                  NSUInteger offset, id texture, id sampler) {
    auto *re = ((NMV2MTL4RenderCommandEncoder *)encObj)->_rawEnc;
    if (!re || !re->_slots || slot >= kNMV2MaxComputeBufferSlots) return NO;
    auto *slots = re->_slots;
    return slots->fragmentBuffers[slot] == buffer && slots->fragmentOffsets[slot] == offset &&
           slots->fragmentTextures[1] == texture && slots->fragmentSamplers[0] == sampler;
}

extern "C" BOOL nm_v2_test_mtl4_render_slot_state(id encObj,
                                                  uint32_t *outVsBufMask,
                                                  uint32_t *outFsBufMask,
                                                  uint64_t *outVsTexMaskLo,
                                                  uint16_t *outVsSampMask,
                                                  uint32_t strideSlot,
                                                  uint32_t *outStride) {
    if (![encObj isKindOfClass:[NMV2MTL4RenderCommandEncoder class]]) return NO;
    NMV2MTL4RenderCommandEncoder *re4 = (NMV2MTL4RenderCommandEncoder *)encObj;
    NMV2RenderCommandEncoder *re = re4->_rawEnc;
    if (!re || !re->_slots) return NO;
    if (outVsBufMask) *outVsBufMask = re->_vsBufMask;
    if (outFsBufMask) *outFsBufMask = re->_fsBufMask;
    if (outVsTexMaskLo) *outVsTexMaskLo = re->_vsTexMaskLo;
    if (outVsSampMask) *outVsSampMask = re->_vsSampMask;
    if (outStride && strideSlot < kNMV2MaxComputeBufferSlots) {
        *outStride = re->_slots->vertexAttributeStrides[strideSlot];
    }
    return YES;
}

extern "C" BOOL nm_v2_test_mtl4_flush_compute_args(id encObj,
                                                   uint32_t *outBufMask,
                                                   uint64_t *outTexMaskLo,
                                                   uint32_t *outSmpMask) {
    if (![encObj isKindOfClass:[NMV2MTL4ComputeCommandEncoder class]]) return NO;
    NMV2MTL4ComputeCommandEncoder *ce4 = (NMV2MTL4ComputeCommandEncoder *)encObj;
    id<MTLComputeCommandEncoder> ce = [ce4 _ensureCompute];
    if (!ce) return NO;
    [ce4 _flushComputeArgs:ce];
    if (outBufMask) *outBufMask = ce4->_cCache->bufMask;
    if (outTexMaskLo) *outTexMaskLo = ce4->_cCache->texMask[0];
    if (outSmpMask) *outSmpMask = ce4->_cCache->smpMask;
    return YES;
}

extern "C" uint32_t nm_v2_test_mtl4_fence_last_signal_stages(id fenceObj) {
    if (![fenceObj isKindOfClass:[NMV2Fence class]]) return 0u;
    return ((NMV2Fence *)fenceObj)->_lastSignalStages.load(std::memory_order_acquire);
}

extern "C" uint32_t nm_v2_test_draw_count(id cb) {
    if ([cb isKindOfClass:NMV2MTL4CommandBuffer.class])
        cb = ((NMV2MTL4CommandBuffer *)cb)->_underlyingCB;
    return ((NMV2CommandBuffer *)cb)->_diagDrawCount;
}

// Exercise mesh command recording independently of the host MSL compiler.
extern "C" id<MTLRenderPipelineState> nm_v2_test_mesh_pipeline(
    id<MTLComputePipelineState> mesh, id<MTLRenderPipelineState> raster) {
    auto p = [NMV2MeshPipeline new];
    p->_device = raster.device;
    p->_meshKernel = mesh;
    p->_raster = raster;
    p->_meshLimit = 32;
    p->_stride = 256;
    p->_indices = 3;
    p->_children = 1;
    p->_topology = MTLPrimitiveTypeTriangle;
    return p;
}

extern "C" uint32_t nm_v2_test_mtl4_dispatch_count(id cb4) {
    auto cb = (NMV2CommandBuffer *)((NMV2MTL4CommandBuffer *)cb4)->_underlyingCB;
    return cb->_diagDispatchCount;
}

extern "C" uint32_t nm_v2_test_mtl4_op_count(id cb4) {
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)((NMV2MTL4CommandBuffer *)cb4)->_underlyingCB;
    return nm_v2_batch_op_count(cb->_batch);
}

extern "C" BOOL nm_v2_test_mtl4_cb_has_gpu_commands(id cb4Obj) {
    if (![cb4Obj isKindOfClass:[NMV2MTL4CommandBuffer class]]) return NO;
    id<MTLCommandBuffer> ucb = ((NMV2MTL4CommandBuffer *)cb4Obj)->_underlyingCB;
    if (![ucb isKindOfClass:[NMV2CommandBuffer class]]) return NO;
    return ((NMV2CommandBuffer *)ucb)->_hasGpuCommands;
}

extern "C" int64_t nm_v2_test_mtl4_cb_error_code(id cb4Obj) {
    if (![cb4Obj isKindOfClass:[NMV2MTL4CommandBuffer class]]) return 0;
    id<MTLCommandBuffer> ucb = ((NMV2MTL4CommandBuffer *)cb4Obj)->_underlyingCB;
    if (![ucb isKindOfClass:[NMV2CommandBuffer class]]) return 0;
    NMV2CommandBuffer *cb = (NMV2CommandBuffer *)ucb;
    NSError *err = nil;
    NMV2_LOCK(cb) { err = cb->_error; }
    return err ? (int64_t)err.code : 0;
}

extern "C" NSUInteger nm_v2_test_mtl4_cb_reused_rpd_sample_positions(id cb4Obj,
                                                                     MTLSamplePosition *outPos,
                                                                     NSUInteger cap) {
    if (![cb4Obj isKindOfClass:[NMV2MTL4CommandBuffer class]]) return 0u;
    MTLRenderPassDescriptor *rpd = ((NMV2MTL4CommandBuffer *)cb4Obj)->_reusedRpd;
    if (!rpd) return 0u;
    return [rpd getSamplePositions:outPos count:cap];
}
#endif

#pragma clang diagnostic pop

#endif // defined(__MAC_26_0) || defined(__IPHONE_26_0)
