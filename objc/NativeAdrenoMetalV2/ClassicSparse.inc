// Only direct, level-zero mappings at the start of a command buffer.
// Atomically publish page ownership after the backend accepts the batch.
static int32_t nm_map_classic(id<MTLTexture> tex,NMPageLease *lease,MTLRegion r,bool map) {
    NMV2Heap *h=lease->_owner;
    auto *b=(NMV2Buffer *)tex.buffer;
    auto *dev=b->_backendBox->_dev;
    uint64_t fence=0;
    if (nm_v2_device_fence_state(dev,&fence,nullptr)!=NM_V2_OK) return NM_V2_ERR_BACKEND;
    if (fence && nm_v2_wait_fence(dev,fence,nm_v2_fence_wait_timeout_ns())!=NM_V2_OK)
        return NM_V2_ERR_TIMEOUT;
    NMV2_LOCK(h) {
        NSMutableIndexSet *used=[h->_sparsePages mutableCopy] ?: [NSMutableIndexSet new];
        NSMutableDictionary *pages=[lease->_pages mutableCopy];
        std::vector<std::array<uint64_t,4>> ops;
        NSUInteger next=0;
        for (NSUInteger y=0;y<r.size.height;++y) for (NSUInteger x=0;x<r.size.width;++x) {
            NSUInteger tile=(y+r.origin.y)*(tex.width/256)+r.origin.x+x;
            NSNumber *old=pages[@(tile)];
            if (map==bool(old)) continue;
            if (map) {
                while ([used containsIndex:next]) ++next;
                if (next>=h->_desc.size/h->_placementBytes) return NM_V2_ERR_INVALID_ARG;
                pages[@(tile)]=@(next);
                [used addIndex:next];
                ops.push_back({tile,1,next++,1});
            } else {
                [used removeIndex:old.unsignedIntegerValue];
                [pages removeObjectForKey:@(tile)];
                ops.push_back({tile,1,0,0});
            }
        }
        if (ops.empty()) return NM_V2_OK;
        int rc=nm_v2_placement_update(dev,&b->_res,&h->_res,
            reinterpret_cast<const uint64_t (*)[4]>(ops.data()),ops.size(),nm_sparse_flags(b),b->_length/16384);
        if (rc) return rc;
        auto &info=b->_placementMap->_res;
        nm_v2_resource_mark_cpu_written(dev,info.token_id,info.token_generation,info.token_kind,info.token_flags);
        h->_sparsePages=used;
        lease->_pages=pages;
    }
    return NM_V2_OK;
}
@interface NMClassicState:NSObject<MTLResourceStateCommandEncoder>
@property(strong) NMV2CommandBuffer *cb;
@property(copy) NSString *label;
@end
@implementation NMClassicState
- (id<MTLDevice>)device { return _cb.device; }
- (void)pushDebugGroup:(NSString *)s {}
- (void)popDebugGroup {}
- (void)insertDebugSignpost:(NSString *)s {}
- (void)endEncoding { _cb=nil; }
- (void)updateTextureMapping:(id<MTLTexture>)t mode:(MTLSparseTextureMappingMode)mode region:(MTLRegion)r
                   mipLevel:(NSUInteger)level slice:(NSUInteger)slice {
    if (!_cb) return;
    NMPageLease *lease=objc_getAssociatedObject(t,&nmSparseLease);
    if (!lease || t.device!=_cb.device || _cb->_hasGpuCommands || _cb->_segments.count ||
        _cb->_hasEventWaits || level || slice || !nm_sparse_region(t,r) ||
        (mode!=MTLSparseTextureMappingModeMap && mode!=MTLSparseTextureMappingModeUnmap)) {
        nm_v2_mtl4_report_cb_error(_cb,NM_V2_ERR_INVALID_ARG,@"Invalid or out-of-order sparse mapping"); return;
    }
    if (!_cb->_mappingOps) _cb->_mappingOps=[NSMutableArray new];
    [_cb->_mappingOps addObject:[^int32_t{ return nm_map_classic(t,lease,r,mode==MTLSparseTextureMappingModeMap); } copy]];
}
- (void)updateTextureMappings:(id<MTLTexture>)t mode:(MTLSparseTextureMappingMode)mode regions:(const MTLRegion *)rs
                    mipLevels:(const NSUInteger *)levels slices:(const NSUInteger *)slices numRegions:(NSUInteger)n {
    for (NSUInteger i=0;i<n;i++) [self updateTextureMapping:t mode:mode region:rs[i] mipLevel:levels[i] slice:slices[i]];
}
@end
static id<MTLResourceStateCommandEncoder> nm_resource_encoder(NMV2CommandBuffer *cb) {
    NMClassicState *enc=[NMClassicState new]; enc.cb=cb; return enc;
}
