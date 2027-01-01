// Shared switch for rate maps and the supported indirect encoder paths.
static bool nm_partial_encoders_enabled() {
    const char *flag=getenv("NM_V2_TEST_ENCODERS");
    return !flag || strcmp(flag,"1")==0;
}
#include "RateClip.h"
@interface NMRateMap : NSObject <MTLRasterizationRateMap> {
    @public float _layers[2][2][515];
    NSUInteger _count;
}
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTLRasterizationRateMapDescriptor *)desc;
@end
@implementation NMRateMap
@synthesize label=_label, device=_device, screenSize=_screenSize;
- (instancetype)initWithDevice:(id<MTLDevice>)device descriptor:(MTLRasterizationRateMapDescriptor *)desc {
    if(!(self=[super init]) || !desc.layerCount || desc.layerCount>2) return nil;
    _device=device; _label=[desc.label copy]; _screenSize=desc.screenSize;
    _count=desc.layerCount;
    for (NSUInteger l=0; l<_count; ++l) {
    auto *layer=[desc layerAtIndex:l];
    if (!layer) return nil;
    for(int i=0;i<2;++i) {
        NSUInteger count=i?layer.sampleCount.height:layer.sampleCount.width;
        NSUInteger extent=i?_screenSize.height:_screenSize.width;
        float *rates=i?layer.verticalSampleStorage:layer.horizontalSampleStorage;
        if(!rates||!extent||extent>16384||!count||count>256) return nil;
        // Approximate the hardware's conservative 32-physical-pixel
        // grid. Samples describe the rate at screen-space control points.
        for(NSUInteger k=0;k<count;k++) if(!(rates[k]>0 && rates[k]<=1)) return nil;
        auto rate=[&](double x) {
            double f=fmin((double)count-1,fmax(0.,x*(count-1)/extent));
            NSUInteger a=(NSUInteger)f,b=a+1<count?a+1:a;
            return rates[a]+(rates[b]-rates[a])*(f-a);
        };
        float *axis=_layers[l][i];
        unsigned pos=0,tiles=0;
        while(pos<extent) {
            if(tiles>=512) return nil;
            unsigned step=32;
            while(step<128) {
                // Evaluate the two outermost pixel centers and any interior peak.
                double peak=fmax(rate(pos+.5),rate(pos+step+.5));
                for(NSUInteger j=1;j+1<count;j++) {
                    double knot=(double)extent*j/(count-1);
                    if(knot>=pos && knot<=pos+step+1) peak=fmax(peak,rates[j]);
                }
                if((step+1)*(peak+1./256)>32) break;
                ++step;
            }
            unsigned remaining=extent-pos;
            unsigned physical=32;
            if(remaining<=step) {
                // Preserve the exact logical edge in the last partial tile.
                // A partial tile still needs an integral logical span per
                // 32 physical pixels. Pick the least compression that fits.
                physical=std::min(remaining,32u);
                for(unsigned span=33;span<=step;span++) {
                    if((remaining*32)%span) continue;
                    unsigned width=remaining*32/span;
                    if(width>=32) continue;
                    physical=width;
                    break;
                }
                step=remaining;
            }
            axis[1]=tiles*32+physical;
            pos+=step;
            axis[3+tiles++]=(float)pos;
        }
        axis[0]=(float)tiles;
    }
    }
    return self;
}
- (NSUInteger)layerCount { return _count; }
- (MTLSize)physicalGranularity { return MTLSizeMake(32,32,1); }
- (MTLSizeAndAlign)parameterBufferSizeAndAlign { return MTLSizeAndAlign{16+sizeof(_layers[0])*_count,16}; }
- (void)copyParameterDataToBuffer:(id<MTLBuffer>)buf offset:(NSUInteger)offset {
    if(buf.device!=_device || !buf.contents || offset%16 || offset>buf.length ||
       16+sizeof(_layers[0])*_count>buf.length-offset) return;
    const float header[4] = {float(_count),0,0,0};
    memcpy((uint8_t *)buf.contents+offset,header,sizeof(header));
    memcpy((uint8_t *)buf.contents+offset+sizeof(header),_layers,sizeof(_layers[0])*_count);
}
- (MTLSize)physicalSizeForLayer:(NSUInteger)i {
    if(i>=_count) return MTLSizeMake(0,0,0);
    return MTLSizeMake((NSUInteger)_layers[i][0][1],(NSUInteger)_layers[i][1][1],1);
}
static float nm_map_axis(float *axis,float x,bool inverse) {
    unsigned count=(unsigned)axis[0];
    float *t=axis+2;
    if(!(x>0)) return 0;
    if(x>=(inverse?axis[1]:t[count])) return inverse?t[count]:axis[1];
    unsigned i=0;
    if(inverse) i=(unsigned)x/32;
    else while(i+1<count && x>=t[i+1]) ++i;
    float len=fminf(32,axis[1]-i*32);
    if(inverse) return t[i]+(x-i*32)*(t[i+1]-t[i])/len;
    return i*32+(x-t[i])*len/(t[i+1]-t[i]);
}
- (MTLCoordinate2D)mapScreenToPhysicalCoordinates:(MTLCoordinate2D)p forLayer:(NSUInteger)i {
    if(i>=_count) return {};
    return {nm_map_axis(_layers[i][0],p.x,false),nm_map_axis(_layers[i][1],p.y,false)};
}
- (MTLCoordinate2D)mapPhysicalToScreenCoordinates:(MTLCoordinate2D)p forLayer:(NSUInteger)i {
    if(i>=_count) return {};
    return {nm_map_axis(_layers[i][0],p.x,true),nm_map_axis(_layers[i][1],p.y,true)};
}
@end

static constexpr NSUInteger kNMIcbHeaderBytes = 64u;
static constexpr NSUInteger kNMIcbRecordBytes = 192u;
static constexpr NSUInteger kNMIcbMaxBufferSlots = 8u;
static constexpr NSUInteger kNMIcbOffPrimType = 20u;
static constexpr NSUInteger kNMIcbOffIndexVA = 24u;
static constexpr NSUInteger kNMIcbOffVertexVA = 32u;
static constexpr NSUInteger kNMIcbOffFragmentVA = 96u;
static constexpr NSUInteger kNMIcbOffCommandKind = 160u;
static constexpr NSUInteger kNMIcbOffIndexType = 164u;
static_assert(kNMIcbOffVertexVA + kNMIcbMaxBufferSlots * 8u == kNMIcbOffFragmentVA, "VS/FS VA layout");
static_assert(kNMIcbOffFragmentVA + kNMIcbMaxBufferSlots * 8u == kNMIcbOffCommandKind, "FS/Kind layout");
static_assert(kNMIcbOffIndexType + 4u <= kNMIcbRecordBytes, "record fits");

@interface NMDrawRecords : NSObject { std::mutex _arenaLock; }
@property(nonatomic) MTLIndirectCommandType inheritedTypes;
@property(atomic,strong) id<MTLBuffer> indexArena;
- (BOOL)nmv2BindIndexArena:(id<MTLBuffer>)arena;
- (NSUInteger)size;
- (void)resetWithRange:(NSRange)range;
@property(nonatomic,strong) id<MTLBuffer> storage;
@property(atomic) BOOL ready;
@property(atomic,weak) id<MTLCommandBuffer> producerCB;
@property(atomic) uint64_t producerGen;
@end
@implementation NMDrawRecords
// The CP packet needs a leased BO, never a shader-controlled packet address.
// Declare one immutable index arena before producing indexed commands.
- (BOOL)nmv2BindIndexArena:(id<MTLBuffer>)arena {
    if (!(_inheritedTypes & MTLIndirectCommandTypeDrawIndexed) ||
        !nm_v2_as_buffer(arena) || arena.device != _storage.device ||
        !arena.gpuAddress || arena.length < 4 || arena.length > UINT32_MAX) return NO;
    { std::lock_guard guard(_arenaLock);
        if (_indexArena) return _indexArena == arena;
        auto h = (uint64_t *)_storage.contents;
        h[1] = arena.gpuAddress;
        h[2] = arena.length;
        self.indexArena = arena;
        return YES;
    }
}
- (MTLResourceID)gpuResourceID { return MTLResourceID{_storage.gpuAddress}; }
- (NSUInteger)allocatedSize { return _storage.allocatedSize; }
- (id)nmv2RecordStorage { return _storage; }
- (id)forwardingTargetForSelector:(SEL)sel { return _storage; }
- (NSUInteger)size {
    return (_storage.length > kNMIcbHeaderBytes)
        ? (_storage.length - kNMIcbHeaderBytes) / kNMIcbRecordBytes
        : 0u;
}
- (void)resetWithRange:(NSRange)range {
    if(range.location<=self.size && range.length<=self.size-range.location)
        memset((uint8_t *)_storage.contents+kNMIcbHeaderBytes+kNMIcbRecordBytes*range.location,
               0, kNMIcbRecordBytes*range.length);
}
@end

static NMDrawRecords *nm_make_records(id<MTLDevice> device, NSUInteger count,
                                      MTLResourceOptions options, MTLIndirectCommandType types) {
    auto r = [NMDrawRecords new];
    r.storage = [device newBufferWithLength:kNMIcbHeaderBytes + count * kNMIcbRecordBytes options:options];
    auto h = (uint32_t *)r.storage.contents;
    if (!h || !r.storage.gpuAddress) return nil;
    memset(h, 0, kNMIcbHeaderBytes);
    h[0] = (uint32_t)count;
    h[1] = (uint32_t)types;
    r.inheritedTypes = types;
    [r resetWithRange:NSMakeRange(0,count)];
    return r;
}

// CPU-authored, inherited bindings only. Never interpret GPU memory as ObjC
// objects. Execute expands a snapshot into ordinary draws or dispatches.
struct NMCPUCommand {
    MTLIndirectCommandType kind;
    MTLSize grid, group;
    MTLPrimitiveType primitive;
    NSUInteger first, count, instances, base;
};
@interface NMKernelCommand : NSObject
@property(nonatomic,strong) id<MTLComputePipelineState> pipeline;
@property(nonatomic,strong) NSMutableDictionary<NSNumber *,NSArray *> *bindings;
@end
@implementation NMKernelCommand
@end
@interface NMCPUICB : NSObject { std::mutex _arenaLock; }
@property(nonatomic) NSUInteger kernelSlots;
@property(nonatomic,strong) NSMutableDictionary<NSNumber *,NMKernelCommand *> *kernels;
- (NMKernelCommand *)kernelAt:(NSUInteger)i;
@property(atomic,strong) NMDrawRecords *gpuRecords;
@property(atomic) BOOL cpuAuthored;
@property(nonatomic,strong) NSMutableDictionary<NSNumber *,id<MTLRenderPipelineState>> *pipelines;
- (NMDrawRecords *)exposeRecords;
@property(nonatomic,strong) id<MTLBuffer> storage;
@property(nonatomic) MTLIndirectCommandType type;
- (NSUInteger)size;
- (NMCPUCommand *)commands;
- (void)resetWithRange:(NSRange)range;
@end
@interface NMCPUCommandSlot : NSObject
@property(nonatomic,strong) NMCPUICB *owner;
@property(nonatomic) NSUInteger index;
@end
@implementation NMCPUCommandSlot
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (state.device==_owner.storage.device) [_owner kernelAt:_index].pipeline=state;
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    if (i>=_owner.kernelSlots || (buffer && (buffer.device!=_owner.storage.device || offset>=buffer.length))) return;
    [_owner kernelAt:_index].bindings[@(i)] = buffer ? @[buffer,@(offset)] : nil;
}
- (void)reset { [_owner resetWithRange:NSMakeRange(_index,1)]; }
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state {
    if (state.device!=_owner.storage.device) return;
    _owner.pipelines[@(_index)]=state;
}
- (void)drawPrimitives:(MTLPrimitiveType)p vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n
         instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
    _owner.cpuAuthored = YES;
    _owner.commands[_index] = {MTLIndirectCommandTypeDraw, {}, {}, p, s, n, i, b};
}
- (void)concurrentDispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    _owner.commands[_index] = {MTLIndirectCommandTypeConcurrentDispatch, grid, group, {}, 0,0,0,0};
}
- (void)concurrentDispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    _owner.commands[_index] = {MTLIndirectCommandTypeConcurrentDispatchThreads, grid, group, {}, 0,0,0,0};
}
@end
@implementation NMCPUICB
- (NMKernelCommand *)kernelAt:(NSUInteger)i {
    std::lock_guard guard(_arenaLock);
    if (!_kernels) return nil;
    NMKernelCommand *item=_kernels[@(i)];
    if (!item) {
        item=[NMKernelCommand new];
        item.bindings=[NSMutableDictionary new];
        _kernels[@(i)]=item;
    }
    return item;
}
// CPU-only ICBs keep their compact slots. Exposing an ICB to shaders
// establishes the separate pointer-free AIR ABI for GPU production.
- (NMDrawRecords *)exposeRecords {
    if (_type != MTLIndirectCommandTypeDraw) return nil;
    { std::lock_guard guard(_arenaLock);
        if (!_gpuRecords) {
            self.gpuRecords = nm_make_records(_storage.device, self.size, 0, _type);
            if (_gpuRecords) nmResidencyEpoch.fetch_add(1, std::memory_order_release);
        }
        return _gpuRecords;
    }
}
- (MTLResourceID)gpuResourceID {
    return MTLResourceID{_type == MTLIndirectCommandTypeDraw ? self.exposeRecords.storage.gpuAddress : _storage.gpuAddress};
}
- (id)nmv2RecordStorage { return self.gpuRecords.storage ?: _storage; }
- (NSUInteger)allocatedSize { return _storage.allocatedSize + self.gpuRecords.storage.allocatedSize; }
- (id)forwardingTargetForSelector:(SEL)sel { return _storage; }
- (NSUInteger)size { return _storage.length / sizeof(NMCPUCommand); }
- (NMCPUCommand *)commands { return (NMCPUCommand *)_storage.contents; }
- (void)resetWithRange:(NSRange)range {
    if (!range.location && range.length == self.size) self.cpuAuthored = NO;
    if (range.location>self.size || range.length>self.size-range.location) return;
    for (NSNumber *i in _kernels.allKeys)
        if (NSLocationInRange(i.unsignedIntegerValue,range)) [_kernels removeObjectForKey:i];
    if (_pipelines.count) {
        for (NSNumber *i in _pipelines.allKeys)
            if (NSLocationInRange(i.unsignedIntegerValue,range)) [_pipelines removeObjectForKey:i];
    }
    [self.gpuRecords resetWithRange:range];
    if (range.location <= self.size && range.length <= self.size - range.location)
        memset(self.commands + range.location, 0, range.length * sizeof(NMCPUCommand));
}
- (id)slot:(NSUInteger)i render:(BOOL)render {
    if (i >= self.size || render != (_type == MTLIndirectCommandTypeDraw)) return nil;
    auto slot = [NMCPUCommandSlot new];
    slot.owner = self;
    slot.index = i;
    return slot;
}
- (id)indirectRenderCommandAtIndex:(NSUInteger)i { return [self slot:i render:YES]; }
- (id)indirectComputeCommandAtIndex:(NSUInteger)i { return [self slot:i render:NO]; }
@end


static NMDrawRecords *nm_gpu_records(id obj, BOOL expose) {
    if ([obj isKindOfClass:[NMDrawRecords class]]) return obj;
    if (![obj isKindOfClass:[NMCPUICB class]]) return nil;
    NMCPUICB *cpu = obj;
    if (expose) {
        cpu.cpuAuthored = NO;
        return cpu.exposeRecords;
    }
    return cpu.cpuAuthored ? nil : cpu.gpuRecords;
}
