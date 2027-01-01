// Keep actual resource handles alive. IDs are the texture's native slots,
// so callers must use each returned ID, not arithmetic on the base ID.
@interface NMTextureViewPool : NSObject <MTLTextureViewPool> {
@public
    NMV2Lock _lock;
    NSMutableDictionary<NSNumber *,id<MTLTexture>> *_slots;
}
@property(nonatomic,strong) id<MTLDevice> device;
@property(nonatomic,strong) NSString *label;
@property(nonatomic) NSUInteger resourceViewCount;
@end
@implementation NMTextureViewPool
- (MTLResourceID)baseResourceID {
    NMV2_LOCK(self) { return _slots[@0].gpuResourceID; }
    return {};
}
- (MTLResourceID)setTextureView:(id<MTLTexture>)tex atIndex:(NSUInteger)i {
    if (i>=_resourceViewCount || !tex || tex.device!=_device) return {};
    MTLResourceID rid=tex.gpuResourceID;
    if (rid._impl) { NMV2_LOCK(self) { _slots[@(i)]=tex; } }
    return rid;
}
- (MTLResourceID)setTextureView:(id<MTLTexture>)tex descriptor:(MTLTextureViewDescriptor *)d atIndex:(NSUInteger)i {
    if (!tex || tex.device!=_device || !d || i>=_resourceViewCount) return {};
#if defined(__MAC_27_0)
    if (@available(macOS 27.0,*)) { if (d.minLOD!=0) return {}; }
#endif
    NSRange levels=d.levelRange, slices=d.sliceRange;
    NSUInteger count=tex.arrayLength;
    if (tex.textureType==MTLTextureTypeCube || tex.textureType==MTLTextureTypeCubeArray) count*=6;
    if (levels.location>=tex.mipmapLevelCount || slices.location>=count) return {};
    if (levels.length==NSUIntegerMax || !levels.length) levels.length=tex.mipmapLevelCount-levels.location;
    if (slices.length==NSUIntegerMax || !slices.length) slices.length=count-slices.location;
    if (levels.length>tex.mipmapLevelCount-levels.location || slices.length>count-slices.location) return {};
    return [self setTextureView:[tex newTextureViewWithPixelFormat:d.pixelFormat textureType:d.textureType
                      levels:levels slices:slices swizzle:d.swizzle] atIndex:i];
}
- (MTLResourceID)setTextureViewFromBuffer:(id<MTLBuffer>)buf descriptor:(MTLTextureDescriptor *)d
     offset:(NSUInteger)o bytesPerRow:(NSUInteger)b atIndex:(NSUInteger)i {
    if (buf.device!=_device || !d || i>=_resourceViewCount) return {};
    return [self setTextureView:[buf newTextureWithDescriptor:d offset:o bytesPerRow:b] atIndex:i];
}
- (MTLResourceID)copyResourceViewsFromPool:(id<MTLResourceViewPool>)pool sourceRange:(NSRange)r destinationIndex:(NSUInteger)i {
    if (![pool isKindOfClass:NMTextureViewPool.class] || pool.device!=_device || !r.length ||
        i>=_resourceViewCount || r.length>_resourceViewCount-i ||
        r.location>=pool.resourceViewCount || r.length>pool.resourceViewCount-r.location) return {};
    NMTextureViewPool *src=(NMTextureViewPool *)pool;
    NSDictionary *snapshot;
    NMV2_LOCK(src) { snapshot=[src->_slots copy]; }
    NMV2_LOCK(self) {
        for (NSUInteger k=0;k<r.length;k++) _slots[@(i+k)]=snapshot[@(r.location+k)];
    }
    return [snapshot[@(r.location)] gpuResourceID];
}
@end
