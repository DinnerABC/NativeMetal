// SoftRayTracing.inc
// Static triangle hardware leaves, software traversal and motion/curve fallback.
// Included inside NativeAdrenoMetalV2.mm right after RateAndDraw.inc.

#include "SoftRayTracing.h"

static bool nm_soft_rt_enabled() {
    const char *flag = getenv("NM_V2_TEST_RAYTRACING");
    return !flag || strcmp(flag, "1") == 0;
}

@interface NMV2AccelerationStructure : NMV2Object <MTLAccelerationStructure> {
@public
    __weak id<MTLDevice> _device;
    NSString *_label;
    __strong id<MTLBuffer> _storage;
    NSUInteger _size;
    NSUInteger _serializedBytes;
    BOOL _isTlas;
    nm::rt::Blas _blas;
    nm::rt::Tlas _tlas;
    __strong NSArray<id<MTLAccelerationStructure>> *_retainedBlas;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device size:(NSUInteger)size;
@end

// A weak load promotes atomically with respect to dealloc. The numeric
// identity is only for unregister (weak references may already be zero).
struct NMWeakRIDRegistry {
    struct Key {
        uintptr_t device;
        uint64_t rid;
        bool operator==(const Key &k) const { return device == k.device && rid == k.rid; }
    };
    struct Hash {
        size_t operator()(Key k) const { return (k.device >> 4) ^ k.rid; }
    };
    struct Entry { __weak id object; uintptr_t identity; };
    NMV2Lock lock{};
    std::unordered_map<Key, Entry, Hash> entries;
    std::unordered_map<uintptr_t, Key> owners;
    std::atomic<uint64_t> epoch{1};

    void bind(uint64_t rid, id object) {
        if (!rid || !object) return;
        id dev = [object device];
        if (!dev) return;
        Key key{(uintptr_t)(__bridge void *)dev, rid};
        uintptr_t owner = (uintptr_t)(__bridge void *)object;
        NMV2_LOCK_RAW(lock) {
            auto old = owners.find(owner);
            if (old != owners.end()) {
                if (old->second == key) return;
                entries.erase(old->second);
            }
            auto &entry = entries[key];
            owners.erase(entry.identity);
            entry.identity = owner;
            entry.object = object;
            owners[owner] = key;
            epoch.fetch_add(1, std::memory_order_release);
        }
    }
    void remove(__unsafe_unretained id object) {
        uintptr_t owner = (uintptr_t)(__bridge void *)object;
        NMV2_LOCK_RAW(lock) {
            auto it = owners.find(owner);
            if (it == owners.end()) return;
            entries.erase(it->second);
            owners.erase(it);
            epoch.fetch_add(1, std::memory_order_release);
        }
    }
    id lookup(uint64_t rid, id dev) {
        if (!rid || !dev) return nil;
        id result = nil;
        NMV2_LOCK_RAW(lock) {
            auto it = entries.find({(uintptr_t)(__bridge void *)dev, rid});
            if (it != entries.end()) result = it->second.object;
        }
        return [result device] == dev ? result : nil;
    }
};

static auto &nmAccelerationIDs = *new NMWeakRIDRegistry;
@implementation NMV2AccelerationStructure
- (void)dealloc { nmAccelerationIDs.remove(self); }
- (instancetype)initWithDevice:(id<MTLDevice>)device size:(NSUInteger)size {
    self = [super init];
    if (!self) return nil;
    _device = device;
    _size = std::max<NSUInteger>(size, 256u);
    _storage = [device newBufferWithLength:_size options:MTLResourceStorageModeShared];
    if (!_storage) return nil;
    nmAccelerationIDs.bind(_storage.gpuAddress,self);
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSUInteger)size { return _size; }
- (NSUInteger)allocatedSize { return _storage ? _storage.allocatedSize : _size; }
- (MTLCPUCacheMode)cpuCacheMode { return _storage ? _storage.cpuCacheMode : MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return _storage ? _storage.storageMode : MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _storage ? _storage.hazardTrackingMode : MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return _storage ? _storage.resourceOptions : MTLResourceStorageModeShared; }
- (id<MTLHeap>)heap { return _storage.heap; }
- (NSUInteger)heapOffset { return _storage.heapOffset; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return _storage ? [_storage setPurgeableState:state] : MTLPurgeableStateNonVolatile;
}
- (void)makeAliasable { [_storage makeAliasable]; }
- (BOOL)isAliasable { return _storage.isAliasable; }
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid{};
    rid._impl = _storage ? _storage.gpuAddress : 0ULL;
    return rid;
}
- (uint64_t)gpuAddress { return _storage ? _storage.gpuAddress : 0ULL; }
@end

// Private heap resources have no public contents. The software builder uses
// the driver mapping without exposing private storage through MTLBuffer.
static void *nm_rt_mapping(id<MTLBuffer> buffer) {
    if (buffer.storageMode != MTLStorageModePrivate) return buffer.contents;
    if (![buffer isKindOfClass:[NMV2Buffer class]]) return nullptr;
    NMV2Buffer *buf = (NMV2Buffer *)buffer;
    NMV2_LOCK_RAW(buf->_purgeLock) {
        if (!buf->_backingPurged && buf->_res.token_id) return buf->_res.cpu_ptr;
    }
    return nullptr;
}

static id<MTLAccelerationStructure> nm_rt_heap_as(id<MTLHeap> heap, NSUInteger size,
                                                  NSUInteger offset, bool placed) {
    if (!nm_soft_rt_enabled() || !size) return nil;
    MTLSizeAndAlign sa = [heap.device heapAccelerationStructureSizeAndAlignWithSize:size];
    if (!sa.size || offset % sa.align || sa.size > heap.size || offset > heap.size - sa.size) return nil;
    id<MTLBuffer> buf = placed ? [heap newBufferWithLength:sa.size options:heap.resourceOptions offset:offset]
                               : [heap newBufferWithLength:sa.size options:heap.resourceOptions];
    if (!buf || !nm_rt_mapping(buf)) return nil;
    NMV2AccelerationStructure *as = [NMV2AccelerationStructure new];
    as->_device = heap.device;
    as->_size = size;
    as->_storage = buf;
    return as;
}

static bool nm_rt_store(NMV2AccelerationStructure *as, const std::vector<uint8_t>& bytes) {
    if (bytes.empty()) return false;
    if (bytes.size() > as->_storage.length) {
        if (as->_storage.heap) return false;
        id<MTLBuffer> bigger = [as->_device newBufferWithLength:bytes.size() options:MTLResourceStorageModeShared];
        if (!bigger) return false;
        as->_storage = bigger;
        as->_size = bytes.size();
    }
    void *dst = nm_rt_mapping(as->_storage);
    if (!dst) return false;
    memcpy(dst, bytes.data(), bytes.size());
    as->_serializedBytes = bytes.size();
    return true;
}

@interface NMV2IntersectionFunctionTable : NMV2Object <MTLIntersectionFunctionTable> {
@public
    __weak id<MTLDevice> _device;
    NSString *_label;
    __strong id<MTLBuffer> _storage;
    std::vector<uint64_t> _functionHandles;
    std::vector<__strong id<MTLBuffer>> _buffers;
    std::vector<NSUInteger> _bufferOffsets;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device count:(NSUInteger)count;
@end

@implementation NMV2IntersectionFunctionTable
- (instancetype)initWithDevice:(id<MTLDevice>)device count:(NSUInteger)count {
    self = [super init];
    if (!self) return nil;
    _device = device;
    const NSUInteger n = std::max<NSUInteger>(count, 1u);
    if (n > (UINT32_MAX - 512u) / 16u) return nil;
    _functionHandles.assign(n, 0ULL);
    _buffers.resize(31u, nil);
    _bufferOffsets.assign(31u, 0u);
    // One 16-byte header, 31 resource records, then one 16-byte record per slot.
    _storage = [device newBufferWithLength:512u + n * 16u options:MTLResourceStorageModeShared];
    if (!_storage.contents) return nil;
    memset(_storage.contents, 0, _storage.length);
    ((uint32_t *)_storage.contents)[0] = (uint32_t)n;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (NSUInteger)allocatedSize { return _storage ? _storage.allocatedSize : 0u; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModeShared; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { (void)state; return MTLPurgeableStateNonVolatile; }
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (MTLResourceID)gpuResourceID {
    MTLResourceID rid{};
    rid._impl = _storage ? _storage.gpuAddress : 0ULL;
    return rid;
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (index >= _buffers.size() || (buffer && (buffer.device != _device || offset >= buffer.length))) return;
    _buffers[index] = buffer;
    _bufferOffsets[index] = offset;
    uint64_t *record = (uint64_t *)_storage.contents + 2 * (index + 1);
    record[0] = buffer ? buffer.gpuAddress + offset : 0;
    record[1] = buffer ? buffer.length - offset : 0;
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained *)buffers
           offsets:(const NSUInteger *)offsets
         withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setBuffer:(buffers ? buffers[i] : nil) offset:(offsets ? offsets[i] : 0) atIndex:range.location + i];
}
- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    if (index >= _functionHandles.size()) return;
    const char *name = function.name.UTF8String;
    uint64_t tag = name ? 14695981039346656037ULL : 0;
    if (name) for (; *name; ++name) tag = (tag ^ (uint8_t)*name) * 1099511628211ULL;
    _functionHandles[index] = tag;
    ((uint64_t *)_storage.contents)[64 + 2 * index] = tag;
}
- (void)setFunctions:(const id<MTLFunctionHandle> __unsafe_unretained *)functions withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setFunction:(functions ? functions[i] : nil) atIndex:range.location + i];
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature atIndex:(NSUInteger)index {
    (void)signature;
    if (index < _functionHandles.size()) _functionHandles[index] = 1ULL;
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setOpaqueTriangleIntersectionFunctionWithSignature:signature atIndex:range.location + i];
}
- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature atIndex:(NSUInteger)index {
    (void)signature;
    if (index < _functionHandles.size()) _functionHandles[index] = 2ULL;
}
- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)signature withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setOpaqueCurveIntersectionFunctionWithSignature:signature atIndex:range.location + i];
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable atBufferIndex:(NSUInteger)bufferIndex {
    (void)functionTable; (void)bufferIndex;
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained *)functionTables
                 withBufferRange:(NSRange)bufferRange {
    (void)functionTables; (void)bufferRange;
}
@end

static nm::rt::Vec3 nm_rt_read_vec3(const uint8_t *base, NSUInteger stride, NSUInteger idx) {
    const float *p = reinterpret_cast<const float *>(base + idx * stride);
    return {p[0], p[1], p[2]};
}

static uint32_t nm_rt_read_index(const uint8_t *base, MTLIndexType idxType, NSUInteger idx) {
    if (!base) return (uint32_t)idx;
    if (idxType == MTLIndexTypeUInt16)
        return reinterpret_cast<const uint16_t *>(base)[idx];
    return reinterpret_cast<const uint32_t *>(base)[idx];
}

static nm::rt::Mat4x3 nm_rt_from_mtl4x3(const MTLPackedFloat4x3 &m) {
    nm::rt::Mat4x3 r{};
    for (int c = 0; c < 4; ++c) {
        r.col[c][0] = m.columns[c][0];
        r.col[c][1] = m.columns[c][1];
        r.col[c][2] = m.columns[c][2];
    }
    return r;
}

static bool nm_rt_build_as_from_descriptor(NMV2AccelerationStructure *as,
                                           MTLAccelerationStructureDescriptor *descriptor, bool refit = false) {
    if (!as || !descriptor) return false;
    if ([descriptor isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]]) {
        auto *pdesc = (MTLPrimitiveAccelerationStructureDescriptor *)descriptor;
        as->_isTlas = NO;
        auto old = std::move(as->_blas);
        as->_blas = nm::rt::Blas{};
        if (refit && old.kind == nm::rt::PrimKind::Triangle) {
            as->_blas.triangles.swap(old.triangles);
            as->_blas.triangles.clear();
        }
        bool sawMotion = false, sawCurve = false;
        NSArray<MTLAccelerationStructureGeometryDescriptor *> *geoms = pdesc.geometryDescriptors;
        if ([geoms.firstObject isKindOfClass:MTLAccelerationStructureBoundingBoxGeometryDescriptor.class]) {
            const char *opt=getenv("NM_A740_HW_LEAF");
            const bool hw=!opt || !strcmp(opt,"1");
            if (hw && (as->_storage.gpuAddress & 63u)) return false;
            const size_t prefix=hw?64:32, record=hw?64:48;
            std::vector<uint8_t> bytes(prefix,0);
            for (NSUInteger gi=0;gi<geoms.count;++gi) {
                if (![geoms[gi] isKindOfClass:MTLAccelerationStructureBoundingBoxGeometryDescriptor.class]) return false;
                auto g=(MTLAccelerationStructureBoundingBoxGeometryDescriptor *)geoms[gi];
                auto *data=(const uint8_t *)nm_rt_mapping(g.boundingBoxBuffer);
                NSUInteger stride=g.boundingBoxStride ?: 24, off=g.boundingBoxBufferOffset;
                if (!data || stride<24 || off>g.boundingBoxBuffer.length ||
                    g.intersectionFunctionTableOffset>UINT32_MAX) return false;
                auto left=g.boundingBoxBuffer.length-off;
                if (g.boundingBoxCount && (left<24 || g.boundingBoxCount-1>(left-24)/stride ||
                    g.boundingBoxCount>(UINT32_MAX-bytes.size())/record)) return false;
                for (NSUInteger i=0;i<g.boundingBoxCount;++i) {
                    size_t base=bytes.size();
                    bytes.resize(base+record,0);
                    if (hw) {
                        // A7xx uncompressed procedural leaf. Metadata lives outside the bound coordinates.
                        nm::rt::A740Leaf leaf{};
                        leaf.primitive=uint32_t(i);
                        memcpy(leaf.vertices,data+off+i*stride,24);
                        leaf.geometry=uint32_t(gi);
                        leaf.reserved[0]=uint32_t(g.intersectionFunctionTableOffset);
                        leaf.flags=(1u<<25)|(1u<<27)|(g.opaque?0u:1u<<26);
                        memcpy(bytes.data()+base,&leaf,sizeof(leaf));
                        continue;
                    }
                    memcpy(bytes.data()+base,data+off+i*stride,12);
                    memcpy(bytes.data()+base+16,data+off+i*stride+12,12);
                    uint32_t ids[]={uint32_t(i),uint32_t(gi),uint32_t(g.intersectionFunctionTableOffset)};
                    memcpy(bytes.data()+base+32,ids,sizeof(ids));
                }
            }
            uint32_t header[]={hw?0x58423741u:0x584f4241u,uint32_t((bytes.size()-prefix)/record)};
            if (hw && getenv("NM_A740_LOG_LEAVES")) fprintf(stderr,"A740 procedural hardware leaves=%u\n",header[1]);
            memcpy(bytes.data(),header,sizeof(header));
            return nm_rt_store(as,bytes);
        }
        for (NSUInteger gi = 0; gi < geoms.count; ++gi) {
            MTLAccelerationStructureGeometryDescriptor *gd = geoms[gi];
            if ([gd isKindOfClass:[MTLAccelerationStructureTriangleGeometryDescriptor class]]) {
                auto *tg = (MTLAccelerationStructureTriangleGeometryDescriptor *)gd;
                const uint8_t *vb = (const uint8_t *)nm_rt_mapping(tg.vertexBuffer);
                if (!vb) continue;
                vb += tg.vertexBufferOffset;
                const NSUInteger stride = tg.vertexStride ? tg.vertexStride : 12u;
                const uint8_t *ib = (const uint8_t *)nm_rt_mapping(tg.indexBuffer);
                if (tg.indexBuffer && !ib) return false;
                if (ib) ib += tg.indexBufferOffset;
                const NSUInteger count = tg.triangleCount;
                const auto type = tg.indexType;
                const bool opaque = tg.opaque;
                for (NSUInteger ti = 0; ti < count; ++ti) {
                    const uint32_t i0 = nm_rt_read_index(ib, type, ti * 3u + 0u);
                    const uint32_t i1 = nm_rt_read_index(ib, type, ti * 3u + 1u);
                    const uint32_t i2 = nm_rt_read_index(ib, type, ti * 3u + 2u);
                    nm::rt::TriPrim tri{};
                    tri.v0 = nm_rt_read_vec3(vb, stride, i0);
                    tri.v1 = nm_rt_read_vec3(vb, stride, i1);
                    tri.v2 = nm_rt_read_vec3(vb, stride, i2);
                    tri.geomIndex = (uint32_t)gi;
                    tri.primIndex = (uint32_t)ti;
                    tri.opaque = opaque ? 1u : 0u;
                    as->_blas.triangles.push_back(tri);
                }
            } else if ([gd isKindOfClass:[MTLAccelerationStructureMotionTriangleGeometryDescriptor class]]) {
                auto *mg = (MTLAccelerationStructureMotionTriangleGeometryDescriptor *)gd;
                sawMotion = true;
                NSArray<MTLMotionKeyframeData *> *kfs = mg.vertexBuffers;
                if (kfs.count == 0) continue;
                const NSUInteger stride = mg.vertexStride ? mg.vertexStride : 12u;
                const uint8_t *ib = mg.indexBuffer ? ((const uint8_t *)mg.indexBuffer.contents + mg.indexBufferOffset) : nullptr;
                for (NSUInteger ti = 0; ti < mg.triangleCount; ++ti) {
                    const uint32_t i0 = nm_rt_read_index(ib, mg.indexType, ti * 3u + 0u);
                    const uint32_t i1 = nm_rt_read_index(ib, mg.indexType, ti * 3u + 1u);
                    const uint32_t i2 = nm_rt_read_index(ib, mg.indexType, ti * 3u + 2u);
                    nm::rt::MotionTriPrim mt{};
                    mt.firstKeyframeOffset = (uint32_t)(as->_blas.motionVerts.size() / 3u);
                    mt.keyframeCount = (uint32_t)kfs.count;
                    mt.geomIndex = (uint32_t)gi;
                    mt.primIndex = (uint32_t)ti;
                    mt.motionStartTime = pdesc.motionStartTime;
                    mt.motionEndTime = pdesc.motionEndTime;
                    mt.startBorderMode = (pdesc.motionStartBorderMode == MTLMotionBorderModeVanish) ? 1u : 0u;
                    mt.endBorderMode = (pdesc.motionEndBorderMode == MTLMotionBorderModeVanish) ? 1u : 0u;
                    for (MTLMotionKeyframeData *kf in kfs) {
                        const uint8_t *vb = (const uint8_t *)kf.buffer.contents + kf.offset;
                        as->_blas.motionVerts.push_back(nm_rt_read_vec3(vb, stride, i0));
                        as->_blas.motionVerts.push_back(nm_rt_read_vec3(vb, stride, i1));
                        as->_blas.motionVerts.push_back(nm_rt_read_vec3(vb, stride, i2));
                    }
                    as->_blas.motionTriangles.push_back(mt);
                }
            } else if ([gd isKindOfClass:[MTLAccelerationStructureCurveGeometryDescriptor class]]) {
                auto *cg = (MTLAccelerationStructureCurveGeometryDescriptor *)gd;
                sawCurve = true;
                const uint8_t *cpb = (const uint8_t *)cg.controlPointBuffer.contents;
                const uint8_t *rb = (const uint8_t *)cg.radiusBuffer.contents;
                if (!cpb || !rb) continue;
                cpb += cg.controlPointBufferOffset;
                rb += cg.radiusBufferOffset;
                const NSUInteger cpStride = cg.controlPointStride ? cg.controlPointStride : 12u;
                const NSUInteger rStride = cg.radiusStride ? cg.radiusStride : 4u;
                const uint8_t *ib = cg.indexBuffer ? ((const uint8_t *)cg.indexBuffer.contents + cg.indexBufferOffset) : nullptr;
                const uint32_t cpPerSeg = std::clamp<uint32_t>((uint32_t)cg.segmentControlPointCount, 2u, 4u);
                uint32_t basis = static_cast<uint32_t>(nm::rt::CurveBasis::CatmullRom);
                if (cg.curveBasis == MTLCurveBasisBSpline) basis = static_cast<uint32_t>(nm::rt::CurveBasis::BSpline);
                else if (cg.curveBasis == MTLCurveBasisLinear) basis = static_cast<uint32_t>(nm::rt::CurveBasis::Linear);
                else if (cg.curveBasis == MTLCurveBasisBezier) basis = static_cast<uint32_t>(nm::rt::CurveBasis::Bezier);
                for (NSUInteger si = 0; si < cg.segmentCount; ++si) {
                    const uint32_t baseCp = ib ? nm_rt_read_index(ib, cg.indexType, si) : (uint32_t)(si * cpPerSeg);
                    nm::rt::CurvePrim cv{};
                    cv.cpCount = cpPerSeg;
                    cv.basis = basis;
                    cv.geomIndex = (uint32_t)gi;
                    cv.primIndex = (uint32_t)si;
                    cv.opaque = cg.opaque ? 1u : 0u;
                    for (uint32_t k = 0; k < cpPerSeg; ++k) {
                        cv.cp[k] = nm_rt_read_vec3(cpb, cpStride, baseCp + k);
                        cv.rad[k] = *reinterpret_cast<const float *>(rb + (baseCp + k) * rStride);
                    }
                    as->_blas.curves.push_back(cv);
                }
            }
        }
        std::vector<uint8_t> gpuBytes;
        if (sawCurve) {
            nm::rt::build_curve_blas(as->_blas);
            nm::rt::serialize_curve_blas_gpu(as->_blas, gpuBytes);
        } else if (sawMotion) {
            nm::rt::build_motion_triangle_blas(as->_blas);
            nm::rt::serialize_motion_triangle_blas_gpu(as->_blas, gpuBytes);
        } else {
            const char *opt=getenv("NM_A740_HW_LEAF");
            const bool hw=!opt || !strcmp(opt,"1");
            if (refit && old.kind == nm::rt::PrimKind::Triangle) {
                as->_blas.nodes.swap(old.nodes);
                as->_blas.primIndices.swap(old.primIndices);
            }
            if (!refit || !nm::rt::refit_triangle_blas(as->_blas))
                nm::rt::build_triangle_blas(as->_blas,hw);
            if (hw && (as->_storage.gpuAddress & 63u)) return false;
            nm::rt::serialize_triangle_blas_gpu(as->_blas, gpuBytes, hw);
            if (hw && getenv("NM_A740_LOG_LEAVES")) fprintf(stderr,"A740 static hardware leaves=%zu\n",as->_blas.primIndices.size());
        }
        // Header word 6 gives the byte offset of a per-geometry IFT index table.
        if (gpuBytes.size() < 64 || gpuBytes.size() > UINT32_MAX - 15) return false;
        const uint32_t offset = (uint32_t(gpuBytes.size()) + 15u) & ~15u;
        gpuBytes.resize(offset + geoms.count * 16u, 0);
        memcpy(gpuBytes.data() + 24, &offset, 4);
        for (NSUInteger i = 0; i < geoms.count; ++i) {
            const uint32_t slot = (uint32_t)geoms[i].intersectionFunctionTableOffset;
            memcpy(gpuBytes.data() + offset + i * 16, &slot, 4);
        }
        return nm_rt_store(as, gpuBytes);
    }

    if ([descriptor isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]]) {
        auto *idesc = (MTLInstanceAccelerationStructureDescriptor *)descriptor;
        as->_isTlas = YES;
        as->_tlas = nm::rt::Tlas{};
        as->_retainedBlas = [idesc.instancedAccelerationStructures copy];
        as->_tlas.blasList.reserve(as->_retainedBlas.count);
        for (id<MTLAccelerationStructure> item in as->_retainedBlas) {
            if ([item isKindOfClass:[NMV2AccelerationStructure class]]) {
                auto *bas = (NMV2AccelerationStructure *)item;
                as->_tlas.blasList.push_back(&bas->_blas);
            } else {
                as->_tlas.blasList.push_back(nullptr);
            }
        }
        const uint8_t *ibuf = (const uint8_t *)idesc.instanceDescriptorBuffer.contents;
        if (!ibuf) return false;
        ibuf += idesc.instanceDescriptorBufferOffset;
        const bool isMotion = (idesc.instanceDescriptorType == MTLAccelerationStructureInstanceDescriptorTypeMotion);
        const NSUInteger stride = idesc.instanceDescriptorStride ? idesc.instanceDescriptorStride :
            (isMotion ? sizeof(MTLAccelerationStructureMotionInstanceDescriptor)
                      : sizeof(MTLAccelerationStructureInstanceDescriptor));
        const MTLPackedFloat4x3 *motionXf = isMotion && idesc.motionTransformBuffer
            ? reinterpret_cast<const MTLPackedFloat4x3 *>((const uint8_t *)idesc.motionTransformBuffer.contents +
                                                          idesc.motionTransformBufferOffset)
            : nullptr;

        for (NSUInteger i = 0; i < idesc.instanceCount; ++i) {
            nm::rt::InstanceEntry ie{};
            ie.instanceId = (uint32_t)i;
            if (isMotion) {
                const auto *md = reinterpret_cast<const MTLAccelerationStructureMotionInstanceDescriptor *>(ibuf + i * stride);
                ie.blasIndex = md->accelerationStructureIndex;
                ie.mask = md->mask;
                ie.iftOffset = md->intersectionFunctionTableOffset;
                ie.options = md->options;
                ie.firstTransform = (uint32_t)as->_tlas.transforms.size();
                ie.transformCount = std::max<uint32_t>(1u, md->motionTransformsCount);
                ie.motionStartTime = md->motionStartTime;
                ie.motionEndTime = md->motionEndTime;
                ie.startBorderMode = (md->motionStartBorderMode == MTLMotionBorderModeVanish) ? 1u : 0u;
                ie.endBorderMode = (md->motionEndBorderMode == MTLMotionBorderModeVanish) ? 1u : 0u;
                for (uint32_t k = 0; k < ie.transformCount; ++k) {
                    as->_tlas.transforms.push_back(motionXf
                        ? nm_rt_from_mtl4x3(motionXf[md->motionTransformsStartIndex + k])
                        : nm::rt::Mat4x3{});
                }
            } else {
                const auto *sd = reinterpret_cast<const MTLAccelerationStructureInstanceDescriptor *>(ibuf + i * stride);
                ie.blasIndex = sd->accelerationStructureIndex;
                ie.mask = sd->mask;
                ie.iftOffset = sd->intersectionFunctionTableOffset;
                ie.options = sd->options;
                ie.firstTransform = (uint32_t)as->_tlas.transforms.size();
                ie.transformCount = 1u;
                as->_tlas.transforms.push_back(nm_rt_from_mtl4x3(sd->transformationMatrix));
            }
            as->_tlas.instances.push_back(ie);
        }
        nm::rt::build_tlas(as->_tlas);
        std::vector<uint64_t> blasVas;
        blasVas.reserve(as->_retainedBlas.count);
        for (id<MTLAccelerationStructure> item in as->_retainedBlas) {
            if ([item isKindOfClass:[NMV2AccelerationStructure class]]) {
                auto *bas = (NMV2AccelerationStructure *)item;
                blasVas.push_back(bas->_storage ? bas->_storage.gpuAddress : 0ULL);
            } else {
                blasVas.push_back(0ULL);
            }
        }
        std::vector<uint8_t> gpuBytes;
        nm::rt::serialize_tlas_gpu(as->_tlas, blasVas, gpuBytes);
        return nm_rt_store(as, gpuBytes);
    }
    return false;
}

static MTLAccelerationStructureSizes nm_rt_compute_sizes(MTLAccelerationStructureDescriptor *descriptor) {
    NSUInteger prims = 16u;
    if ([descriptor isKindOfClass:MTL4PrimitiveAccelerationStructureDescriptor.class]) {
        for (id g in ((MTL4PrimitiveAccelerationStructureDescriptor *)descriptor).geometryDescriptors) {
            NSUInteger count;
            if ([g isKindOfClass:MTL4AccelerationStructureTriangleGeometryDescriptor.class])
                count=((MTL4AccelerationStructureTriangleGeometryDescriptor *)g).triangleCount;
            else if ([g isKindOfClass:MTL4AccelerationStructureBoundingBoxGeometryDescriptor.class])
                count=((MTL4AccelerationStructureBoundingBoxGeometryDescriptor *)g).boundingBoxCount;
            else if ([g isKindOfClass:MTL4AccelerationStructureCurveGeometryDescriptor.class]) {
                count=((MTL4AccelerationStructureCurveGeometryDescriptor *)g).segmentCount;
                if (count>UINT32_MAX) return {};
                count*=2;
            } else if ([g isKindOfClass:MTL4AccelerationStructureMotionTriangleGeometryDescriptor.class]) {
                count=((MTL4AccelerationStructureMotionTriangleGeometryDescriptor *)g).triangleCount;
                auto frames=((MTL4PrimitiveAccelerationStructureDescriptor *)descriptor).motionKeyframeCount;
                if (count>UINT32_MAX || !frames || frames>256) return {};
                count*=frames;
            } else return {};
            if (count > (NSUIntegerMax-255)/192-prims) return {};
            prims+=count;
        }
    }
    if ([descriptor isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]]) {
        auto *pd = (MTLPrimitiveAccelerationStructureDescriptor *)descriptor;
        for (MTLAccelerationStructureGeometryDescriptor *gd in pd.geometryDescriptors) {
            if ([gd isKindOfClass:MTLAccelerationStructureBoundingBoxGeometryDescriptor.class])
                prims += ((MTLAccelerationStructureBoundingBoxGeometryDescriptor *)gd).boundingBoxCount;
            else if ([gd isKindOfClass:[MTLAccelerationStructureTriangleGeometryDescriptor class]])
                prims += ((MTLAccelerationStructureTriangleGeometryDescriptor *)gd).triangleCount;
            else if ([gd isKindOfClass:[MTLAccelerationStructureMotionTriangleGeometryDescriptor class]])
                prims += ((MTLAccelerationStructureMotionTriangleGeometryDescriptor *)gd).triangleCount * 2u;
            else if ([gd isKindOfClass:[MTLAccelerationStructureCurveGeometryDescriptor class]])
                prims += ((MTLAccelerationStructureCurveGeometryDescriptor *)gd).segmentCount * 2u;
        }
    } else if ([descriptor isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]]) {
        prims += ((MTLInstanceAccelerationStructureDescriptor *)descriptor).instanceCount * 2u;
    }
    if ([descriptor isKindOfClass:MTL4InstanceAccelerationStructureDescriptor.class])
        prims+=2*((MTL4InstanceAccelerationStructureDescriptor *)descriptor).instanceCount;
    if ([descriptor isKindOfClass:MTL4IndirectInstanceAccelerationStructureDescriptor.class])
        prims+=2*((MTL4IndirectInstanceAccelerationStructureDescriptor *)descriptor).maxInstanceCount;
    const NSUInteger asBytes = std::max<NSUInteger>(4096u, ((prims * 192u) + 255u) & ~(NSUInteger)255u);
    return MTLAccelerationStructureSizes{asBytes, asBytes, asBytes / 2u};
}

@interface NMV2AccelerationStructureCommandEncoder : NMV2Object <MTLAccelerationStructureCommandEncoder> {
@public
    __weak id<MTLDevice> _device;
    NSString *_label;
    BOOL _ended;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device;
@end

@implementation NMV2AccelerationStructureCommandEncoder
- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (!self) return nil;
    _device = device;
    return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (void)setLabel:(NSString *)label { _label = [label copy]; }
- (void)endEncoding { _ended = YES; }
- (void)insertDebugSignpost:(NSString *)string { (void)string; }
- (void)pushDebugGroup:(NSString *)string { (void)string; }
- (void)popDebugGroup {}
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    (void)scratchBuffer; (void)scratchBufferOffset;
    if (_ended || ![accelerationStructure isKindOfClass:[NMV2AccelerationStructure class]]) return;
    nm_rt_build_as_from_descriptor((NMV2AccelerationStructure *)accelerationStructure, descriptor);
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor *)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    id<MTLAccelerationStructure> dst = destinationAccelerationStructure ?: sourceAccelerationStructure;
    if (dst == sourceAccelerationStructure && !_ended && [dst isKindOfClass:NMV2AccelerationStructure.class]) {
        nm_rt_build_as_from_descriptor((NMV2AccelerationStructure *)dst, descriptor, true);
        return;
    }
    [self buildAccelerationStructure:dst descriptor:descriptor
                       scratchBuffer:scratchBuffer scratchBufferOffset:scratchBufferOffset];
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    if (![sourceAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]] ||
        ![destinationAccelerationStructure isKindOfClass:[NMV2AccelerationStructure class]]) return;
    auto *src = (NMV2AccelerationStructure *)sourceAccelerationStructure;
    auto *dst = (NMV2AccelerationStructure *)destinationAccelerationStructure;
    if (_ended || src == dst || src.device != dst.device || !src->_serializedBytes ||
        src->_serializedBytes > dst->_storage.length) return;
    void *from = nm_rt_mapping(src->_storage);
    void *to = nm_rt_mapping(dst->_storage);
    if (!from || !to) return;
    memmove(to, from, src->_serializedBytes);
    dst->_serializedBytes = src->_serializedBytes;
    dst->_isTlas = src->_isTlas;
    dst->_blas = src->_blas;
    dst->_tlas = src->_tlas;
    dst->_retainedBlas = src->_retainedBlas;
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset {
    if (buffer.contents && offset + 4u <= buffer.length) {
        uint32_t sz = (uint32_t)accelerationStructure.size;
        memcpy((uint8_t *)buffer.contents + offset, &sz, sizeof(sz));
    }
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset
                                   sizeDataType:(MTLDataType)sizeDataType {
    if (!buffer.contents) return;
    if (sizeDataType == MTLDataTypeULong && offset + 8u <= buffer.length) {
        uint64_t sz = (uint64_t)accelerationStructure.size;
        memcpy((uint8_t *)buffer.contents + offset, &sz, sizeof(sz));
    } else {
        [self writeCompactedAccelerationStructureSize:accelerationStructure toBuffer:buffer offset:offset];
    }
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    [self copyAccelerationStructure:sourceAccelerationStructure toAccelerationStructure:destinationAccelerationStructure];
}
- (void)updateFence:(id<MTLFence>)fence { (void)fence; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage { (void)resource; (void)usage; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained *)resources count:(NSUInteger)count usage:(MTLResourceUsage)usage {
    (void)resources; (void)count; (void)usage;
}
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained *)heaps count:(NSUInteger)count { (void)heaps; (void)count; }
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer atSampleIndex:(NSUInteger)sampleIndex withBarrier:(BOOL)barrier {
    (void)sampleBuffer; (void)sampleIndex; (void)barrier;
}
@end

extern "C" bool nm_v2_soft_rt_trace_tlas(id<MTLAccelerationStructure> tlas,
                                         const nm::rt::Ray *ray,
                                         nm::rt::Hit *outHit,
                                         bool (*acceptFn)(const nm::rt::Hit *, void *),
                                         void *ctx) {
    if (!ray || !outHit || ![tlas isKindOfClass:[NMV2AccelerationStructure class]]) return false;
    auto *impl = (NMV2AccelerationStructure *)tlas;
    if (!impl->_isTlas) return false;
    nm::rt::IftCallback cb;
    if (acceptFn) cb = [acceptFn, ctx](const nm::rt::Hit &h) { return acceptFn(&h, ctx); };
    *outHit = nm::rt::trace_tlas(impl->_tlas, *ray, cb);
    return true;
}
